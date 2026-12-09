import asyncio
import inspect
import ipaddress
import os
import re
import shutil
import socket
import time
import zipfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import certifi
import httpx

from astrbot.core import logger
from astrbot.core.repository import GitHubRepository
from astrbot.core.utils.io import ensure_dir, on_error
from astrbot.core.utils.version_comparator import VersionComparator

__all__ = ["ReleaseInfo"]

# Only plain HTTP(S) downloads are allowed. Every other scheme (file://,
# gopher://, dict://, ...) is rejected before a request is issued.
ALLOWED_URL_SCHEMES = frozenset({"http", "https"})

# Syntax guard applied to every outbound URL before it is requested. It keeps
# the URL on a shape that can be reasoned about: an http(s) scheme, a plain
# host without userinfo (a domain name or a bracketed IPv6 literal), an
# optional port and an optional path, query or fragment.
SAFE_URL_PATTERN = re.compile(
    r"https?://"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*"
    r"|\[[0-9A-Fa-f:.]+\])"
    r"(?::[0-9]{1,5})?"
    r"(?:[/?#][^\s]*)?",
    re.IGNORECASE,
)

# Address ranges that an update download must never reach.
BLOCKED_NETWORKS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)

# HTTP status codes that carry a redirect to another location.
REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})

# Maximum number of redirects that are followed for a single request.
MAX_REDIRECTS = 5


class UnsafeUpdateURLError(Exception):
    """Raised when an update URL points at a scheme or address that is not allowed.

    The update is aborted instead of being skipped silently, so that the
    operator can see why the download was refused.
    """


def _resolve_host_addresses(host: str, port: int) -> list[str]:
    """Resolve a hostname into the IP addresses it points at.

    Args:
        host: Hostname to resolve.
        port: Port used for the lookup so the resolver returns addresses that
            are usable for the requested protocol.

    Returns:
        The textual IP addresses the host resolves to.

    Raises:
        OSError: If the host cannot be resolved.
    """
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


def _is_blocked_address(address: str) -> bool:
    """Check whether an IP address must not be contacted.

    Args:
        address: Textual IPv4 or IPv6 address.

    Returns:
        True when the address is private, loopback, link-local, reserved,
        unspecified or multicast.
    """
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        # An address that cannot be parsed cannot be reasoned about either,
        # so it is treated as blocked.
        return True
    if any(ip in network for network in BLOCKED_NETWORKS):
        return True
    return (
        ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_unspecified
        or ip.is_multicast
    )


async def _ensure_public_endpoint(url: str) -> None:
    """Ensure that a URL points at a public HTTP(S) endpoint.

    The scheme, the absence of userinfo and every address the host resolves
    to are checked, so that a hostile update source cannot reach services
    that are only reachable from the host running AstrBot.

    Args:
        url: Absolute URL that is about to be requested.

    Raises:
        UnsafeUpdateURLError: If the URL is malformed or targets a blocked
            address.
    """
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        logger.error(f"Refusing to request {url!r}: {exc}")
        raise UnsafeUpdateURLError(f"Malformed URL {url!r}.") from exc

    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_URL_SCHEMES:
        logger.error(
            f"Refusing to request {url!r}: unsupported URL scheme {scheme!r}.",
        )
        raise UnsafeUpdateURLError(f"Unsupported URL scheme {scheme!r} in {url!r}.")

    if parts.username or parts.password or "@" in parts.netloc:
        logger.error(
            f"Refusing to request {url!r}: URLs with userinfo are not allowed.",
        )
        raise UnsafeUpdateURLError(f"URL {url!r} must not contain userinfo.")

    host = parts.hostname
    if not host:
        logger.error(f"Refusing to request {url!r}: the URL has no host.")
        raise UnsafeUpdateURLError(f"URL {url!r} does not contain a host.")

    try:
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        logger.error(f"Refusing to request {url!r}: {exc}")
        raise UnsafeUpdateURLError(f"URL {url!r} has no valid port.") from exc

    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None

    if literal is not None:
        addresses = [str(literal)]
    else:
        try:
            addresses = await asyncio.to_thread(_resolve_host_addresses, host, port)
        except OSError as exc:
            logger.error(
                f"Refusing to request {url!r}: cannot resolve host {host!r}: {exc}",
            )
            raise UnsafeUpdateURLError(f"Cannot resolve host {host!r}.") from exc
        if not addresses:
            logger.error(
                f"Refusing to request {url!r}: host {host!r} resolved to no address.",
            )
            raise UnsafeUpdateURLError(f"Host {host!r} resolved to no address.")

    for address in addresses:
        if _is_blocked_address(address):
            logger.error(
                f"Refusing to request {url!r}: {address} is not a public address.",
            )
            raise UnsafeUpdateURLError(
                f"Refusing to connect to non-public address {address} of host "
                f"{host!r}.",
            )


class ReleaseInfo:
    """Describe a repository release exposed by an updater.

    Args:
        version: Release tag used as an update target.
        published_at: Publication timestamp supplied by the release source.
        body: Release notes supplied by the release source.
    """

    version: str
    published_at: str
    body: str

    def __init__(
        self,
        version: str = "",
        published_at: str = "",
        body: str = "",
    ) -> None:
        self.version = version
        self.published_at = published_at
        self.body = body

    def __str__(self) -> str:
        return (
            f"\n{self.body}\n\nVersion: {self.version} | "
            f"Published at: {self.published_at}"
        )


class _RepoZipUpdater:
    """Download and apply ZIP updates from repository hosting providers."""

    def __init__(
        self,
        verify: str | bool | None = None,
    ) -> None:
        """Initialize the shared repository update workflow.

        Args:
            verify: TLS certificate verification configuration for HTTPX.
        """
        self._httpx_verify = certifi.where() if verify is None else verify

    def _create_httpx_client(self, timeout: float = 30.0) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            follow_redirects=False,
            timeout=timeout,
            trust_env=True,
            verify=self._httpx_verify,
        )

    @asynccontextmanager
    async def _validated_response(
        self,
        client: httpx.AsyncClient,
        url: str,
    ) -> AsyncIterator[tuple[str, httpx.Response]]:
        """Yield the response of a validated HTTP(S) request.

        Redirects are followed manually so that every hop is validated before
        it is requested. The URL is checked twice: the pattern guard keeps the
        request on a sane syntax, and the resolved addresses are checked so
        that a host pointing at the local network is refused.

        Args:
            client: HTTPX client created without automatic redirect handling.
            url: Absolute HTTP(S) URL to request.

        Yields:
            The URL that produced the response and the open response itself.

        Raises:
            UnsafeUpdateURLError: If a URL of the redirect chain is not a
                public HTTP(S) endpoint, or the chain is too long.
        """
        current_url = url
        for redirect_count in range(MAX_REDIRECTS + 1):
            if not SAFE_URL_PATTERN.fullmatch(current_url):
                logger.error(
                    f"Refusing to request an unsupported URL: {current_url}",
                )
                raise UnsafeUpdateURLError(f"Unsupported update URL: {current_url}")
            await _ensure_public_endpoint(current_url)

            async with client.stream("GET", current_url) as response:
                if response.status_code not in REDIRECT_STATUS_CODES:
                    yield current_url, response
                    return

                location = response.headers.get("location", "")
                if not location:
                    raise UnsafeUpdateURLError(
                        f"Redirect from {current_url} does not provide a location.",
                    )
                if redirect_count >= MAX_REDIRECTS:
                    raise UnsafeUpdateURLError(
                        f"Too many redirects while requesting {url}.",
                    )
                current_url = urljoin(current_url, location)

        raise UnsafeUpdateURLError(f"Too many redirects while requesting {url}.")

    @staticmethod
    def _truncate_response_body(body: str, max_len: int = 1000) -> str:
        if len(body) <= max_len:
            return body
        return body[:max_len] + "...[truncated]"

    async def _download_file(
        self,
        url: str,
        path: str,
        timeout: float = 1800.0,
        progress_callback=None,
    ) -> None:
        """Download a remote archive into ``path``.

        The URL is validated before the request is issued, and every redirect
        hop is validated again, so that a hostile update source cannot make
        AstrBot talk to services that are only reachable from the host.

        Args:
            url: Absolute HTTP(S) URL of the archive.
            path: Destination path of the downloaded file.
            timeout: Per-request timeout in seconds.
            progress_callback: Optional observer that receives progress
                payloads.

        Raises:
            UnsafeUpdateURLError: If the URL is not a public HTTP(S) endpoint.
        """
        target_path = Path(path)
        ensure_dir(target_path.parent)

        async def _emit_progress(payload: dict) -> None:
            if not progress_callback:
                return
            result = progress_callback(payload)
            if inspect.isawaitable(result):
                await result

        try:
            async with self._create_httpx_client(timeout=timeout) as client:
                async with self._validated_response(client, url) as (
                    current_url,
                    response,
                ):
                    response.raise_for_status()
                    headers = getattr(response, "headers", {})
                    total_size = int(headers.get("content-length", 0))
                    downloaded_size = 0
                    start_time = time.time()
                    await _emit_progress(
                        {
                            "url": current_url,
                            "downloaded": 0,
                            "total": total_size,
                            "percent": 0,
                            "speed": 0,
                        },
                    )
                    with target_path.open("wb") as file:
                        async for chunk in response.aiter_bytes(8192):
                            file.write(chunk)
                            downloaded_size += len(chunk)
                            elapsed_time = max(time.time() - start_time, 1)
                            await _emit_progress(
                                {
                                    "url": current_url,
                                    "downloaded": downloaded_size,
                                    "total": total_size,
                                    "percent": downloaded_size / total_size
                                    if total_size > 0
                                    else 0,
                                    "speed": downloaded_size / 1024 / elapsed_time,
                                },
                            )
                    await _emit_progress(
                        {
                            "url": current_url,
                            "downloaded": downloaded_size,
                            "total": total_size,
                            "percent": 1,
                            "speed": 0,
                        },
                    )
        except (asyncio.CancelledError, Exception) as error:
            if not isinstance(error, asyncio.CancelledError):
                logger.error(
                    f"Failed to download file: {url} -> {target_path}: {error}"
                )
            try:
                target_path.unlink(missing_ok=True)
            except OSError as cleanup_error:
                logger.warning(
                    "Failed to remove partial download: "
                    f"{url} -> {target_path}: {cleanup_error}"
                )
            raise

    async def _fetch_release_info(self, url: str, latest: bool = True) -> list:
        """请求版本信息。
        返回一个列表，每个元素是一个字典，包含版本号、发布时间、更新内容、commit hash等信息。
        """
        try:
            async with self._create_httpx_client() as client:
                async with self._validated_response(client, url) as (_, response):
                    response.raise_for_status()
                    await response.aread()
                    result = response.json()
            if not result:
                return []
            ret = []
            for release in result:
                ret.append(
                    {
                        "version": release["name"],
                        "published_at": release["published_at"],
                        "body": release["body"],
                        "tag_name": release["tag_name"],
                        "zipball_url": release["zipball_url"],
                    },
                )
        except httpx.HTTPStatusError as e:
            response_body = ""
            if e.response is not None:
                response_body = self._truncate_response_body(e.response.text)
                logger.error(
                    f"Request to {url} failed with status "
                    f"{e.response.status_code}; response: {response_body}",
                )
            raise Exception("Failed to parse release information.") from e
        except UnsafeUpdateURLError:
            # The URL was refused, so report the reason instead of hiding it
            # behind a generic parsing failure.
            raise
        except Exception as e:
            logger.error(f"An error occurred while parsing release information: {e}")
            raise Exception("Failed to parse release information.") from e
        return ret

    def _compare_version(self, v1: str, v2: str) -> int:
        """Semver 版本比较"""
        return VersionComparator.compare_version(v1, v2)

    async def _check_update(
        self,
        url: str,
        current_version: str,
        consider_prerelease: bool = True,
    ) -> ReleaseInfo | None:
        update_data = await self._fetch_release_info(url)

        sel_release_data = None
        if consider_prerelease:
            tag_name = update_data[0]["tag_name"]
            sel_release_data = update_data[0]
        else:
            for data in update_data:
                # 跳过带有 alpha、beta 等预发布标签的版本
                if re.search(
                    r"[\-_.]?(alpha|beta|rc|dev)[\-_.]?\d*$",
                    data["tag_name"],
                    re.IGNORECASE,
                ):
                    continue
                tag_name = data["tag_name"]
                sel_release_data = data
                break

        if not sel_release_data or not tag_name:
            logger.error("No suitable release was found.")
            return None

        if self._compare_version(current_version, tag_name) >= 0:
            return None
        return ReleaseInfo(
            version=tag_name,
            published_at=sel_release_data["published_at"],
            body=sel_release_data["body"],
        )

    async def _download_repository(
        self, target_path: str, repo_url: str, proxy=""
    ) -> None:
        repository = GitHubRepository.parse(repo_url)

        logger.info(f"Downloading update for {repository.name} ...")
        logger.info(
            "Downloading %s/%s from github %s",
            repository.owner,
            repository.name,
            f"branch {repository.branch}"
            if repository.branch
            else "default reference HEAD",
        )
        release_url = repository.archive_url

        if proxy:
            proxy = proxy.rstrip("/")
            release_url = f"{proxy}/{release_url}"
            logger.info(
                f"A mirror is configured; downloading the {repository.owner}/"
                f"{repository.name} source "
                f"from the mirror: {release_url}",
            )

        await self._download_file(release_url, target_path + ".zip")

    def _extract_archive(self, zip_path: str, target_dir: str) -> None:
        """解压缩文件, 并将压缩包内**第一个**文件夹内的文件移动到 target_dir"""
        ensure_dir(target_dir)
        with zipfile.ZipFile(zip_path, "r") as z:
            update_dir = self._resolve_archive_root_dir(z.namelist())
            z.extractall(target_dir)
        logger.debug(f"Finished extracting archive: {zip_path}")

        self._finalize_extracted_archive(zip_path, target_dir, update_dir)

    @staticmethod
    def _resolve_archive_root_dir(entries: list[str]) -> str:
        normalized_entries = [os.path.normpath(entry) for entry in entries]
        portable_entries = [entry.replace("\\", "/") for entry in normalized_entries]
        root_candidates: list[str] = []

        for raw_entry, normalized_entry, portable_entry in zip(
            entries, normalized_entries, portable_entries
        ):
            if normalized_entry == ".":
                continue

            has_children = any(
                other_entry != portable_entry
                and other_entry.startswith(f"{portable_entry}/")
                for other_entry in portable_entries
            )
            if raw_entry.endswith(("/", "\\")) or has_children:
                root_candidates.append(normalized_entry)
                continue

            parent_portable, _, _ = portable_entry.rpartition("/")
            if not parent_portable:
                return ""
            root_candidates.append(parent_portable.replace("/", os.sep))

        if not root_candidates:
            return ""
        return os.path.commonpath(root_candidates)

    def _finalize_extracted_archive(
        self,
        zip_path: str,
        target_dir: str,
        update_dir: str,
    ) -> None:
        target_root_path = os.path.normpath(target_dir)

        def _join_under_root(root: str, *parts: str) -> str:
            path = os.path.normpath(os.path.join(root, *parts))
            try:
                if os.path.commonpath([root, path]) != root:
                    raise ValueError("path escapes root directory")
            except ValueError as exc:
                raise ValueError("path escapes root directory") from exc
            return path

        if not update_dir:
            try:
                os.remove(zip_path)
            except Exception:
                logger.warning(
                    f"Failed to delete the update file; delete it manually: {zip_path}"
                )
            return

        update_root_path = _join_under_root(target_root_path, update_dir)

        files = os.listdir(update_root_path)
        for f in files:
            update_item_path = _join_under_root(update_root_path, f)
            target_item_path = _join_under_root(target_root_path, f)
            if os.path.isdir(update_item_path):
                if os.path.exists(target_item_path):
                    shutil.rmtree(target_item_path, onerror=on_error)
            elif os.path.exists(target_item_path):
                os.remove(target_item_path)
            shutil.move(update_item_path, target_root_path)

        try:
            logger.debug(
                f"Deleting temporary update files: {zip_path} and {update_root_path}"
            )
            shutil.rmtree(update_root_path, onerror=on_error)
            os.remove(zip_path)
        except Exception:
            logger.warning(
                "Failed to delete the update files; delete them manually: "
                f"{zip_path} and {update_root_path}"
            )

    def _format_name(self, name: str) -> str:
        return name.replace("-", "_").lower()
