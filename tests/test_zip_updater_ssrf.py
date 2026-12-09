"""Regression tests for the SSRF guards in ``astrbot.core.zip_updater``.

Every test runs fully offline: DNS resolution is stubbed and httpx is replaced
by a recording fake, so no real request can ever leave the machine. The tests
assert both the refusal (exception type and message) and that no request was
issued for the rejected target.
"""

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import astrbot.core.zip_updater as zip_updater_module
from astrbot.core.zip_updater import UnsafeUpdateURLError, _RepoZipUpdater

# A public address the stubbed resolver hands out for ordinary hostnames.
PUBLIC_DNS_ANSWER = ["93.184.216.34"]

PUBLIC_ORIGIN = "http://public.example.com/downloads/a.zip"


@dataclass
class _FakeResponse:
    status_code: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    payload: bytes = b"zip-bytes"
    json_payload: object = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    async def aiter_bytes(self, chunk_size: int = 8192):
        for start in range(0, len(self.payload), chunk_size):
            yield self.payload[start : start + chunk_size]

    async def aread(self) -> bytes:
        return self.payload

    def json(self):
        return self.json_payload


def _redirect(status_code: int, location: str) -> _FakeResponse:
    return _FakeResponse(status_code=status_code, headers={"location": location})


@dataclass
class _ClientState:
    requested_urls: list[str] = field(default_factory=list)
    responses: list[_FakeResponse] = field(default_factory=list)
    init_kwargs: dict = field(default_factory=dict)


def _build_fake_httpx_module(state: _ClientState) -> SimpleNamespace:
    class _FakeAsyncClient:
        def __init__(self, **kwargs):
            state.init_kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        def stream(self, method: str, url: str):
            assert method == "GET"
            state.requested_urls.append(url)
            if not state.responses:
                raise AssertionError(
                    f"unexpected extra request to {url}: no canned response left",
                )
            return state.responses.pop(0)

    return SimpleNamespace(
        AsyncClient=_FakeAsyncClient,
        HTTPStatusError=httpx.HTTPStatusError,
    )


def _install_fake_httpx(monkeypatch: pytest.MonkeyPatch, state: _ClientState) -> None:
    monkeypatch.setattr(
        zip_updater_module,
        "httpx",
        _build_fake_httpx_module(state),
    )


@pytest.fixture(autouse=True)
def _offline_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve every hostname to a public address so tests stay offline."""
    monkeypatch.setattr(
        zip_updater_module,
        "_resolve_host_addresses",
        lambda host, port: PUBLIC_DNS_ANSWER,
    )


# ============================================================
# _download_file: scheme and syntax rejection
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "gopher://example.com/x.zip",
        "dict://example.com:80/info",
    ],
)
async def test_download_rejects_non_http_schemes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    url: str,
) -> None:
    state = _ClientState(responses=[_FakeResponse()])
    _install_fake_httpx(monkeypatch, state)

    with pytest.raises(UnsafeUpdateURLError, match="Unsupported"):
        await _RepoZipUpdater()._download_file(url, str(tmp_path / "update.zip"))

    assert state.requested_urls == []


@pytest.mark.asyncio
async def test_download_rejects_urls_with_userinfo(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state = _ClientState(responses=[_FakeResponse()])
    _install_fake_httpx(monkeypatch, state)

    with pytest.raises(UnsafeUpdateURLError, match="Unsupported"):
        await _RepoZipUpdater()._download_file(
            "http://user@example.com/x.zip",
            str(tmp_path / "update.zip"),
        )

    assert state.requested_urls == []


# ============================================================
# _download_file: internal / private address rejection
# ============================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/x.zip",
        "http://10.1.2.3/x.zip",
        "http://172.16.5.4/x.zip",
        "http://192.168.0.20/x.zip",
        "http://169.254.169.254/latest/meta-data/",
        "http://0.0.0.0/x.zip",
        "http://224.0.0.1/x.zip",
        "http://[::1]/x.zip",
        "http://[fc00::1]/x.zip",
        "http://[fe80::1]/x.zip",
    ],
)
async def test_download_rejects_internal_ip_targets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    url: str,
) -> None:
    state = _ClientState(responses=[_FakeResponse()])
    _install_fake_httpx(monkeypatch, state)

    with pytest.raises(UnsafeUpdateURLError, match="non-public address"):
        await _RepoZipUpdater()._download_file(url, str(tmp_path / "update.zip"))

    assert state.requested_urls == []


@pytest.mark.asyncio
async def test_download_rejects_hostname_resolving_to_internal_ip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        zip_updater_module,
        "_resolve_host_addresses",
        lambda host, port: ["127.0.0.1"],
    )
    state = _ClientState(responses=[_FakeResponse()])
    _install_fake_httpx(monkeypatch, state)

    with pytest.raises(UnsafeUpdateURLError, match="non-public address"):
        await _RepoZipUpdater()._download_file(
            "http://evil.example.com/x.zip",
            str(tmp_path / "update.zip"),
        )

    assert state.requested_urls == []


@pytest.mark.asyncio
async def test_download_rejects_when_any_resolved_address_is_internal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # A multi-A-record answer that mixes a public address with an internal one
    # must still be refused.
    monkeypatch.setattr(
        zip_updater_module,
        "_resolve_host_addresses",
        lambda host, port: ["93.184.216.34", "10.0.0.9"],
    )
    state = _ClientState(responses=[_FakeResponse()])
    _install_fake_httpx(monkeypatch, state)

    with pytest.raises(UnsafeUpdateURLError, match="non-public address"):
        await _RepoZipUpdater()._download_file(
            "http://mixed.example.com/x.zip",
            str(tmp_path / "update.zip"),
        )

    assert state.requested_urls == []


@pytest.mark.asyncio
async def test_download_fails_closed_when_resolution_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def broken_resolver(host: str, port: int):
        raise OSError("dns unavailable")

    monkeypatch.setattr(zip_updater_module, "_resolve_host_addresses", broken_resolver)
    state = _ClientState(responses=[_FakeResponse()])
    _install_fake_httpx(monkeypatch, state)

    with pytest.raises(UnsafeUpdateURLError, match="Cannot resolve"):
        await _RepoZipUpdater()._download_file(
            "http://unresolvable.example.com/x.zip",
            str(tmp_path / "update.zip"),
        )

    assert state.requested_urls == []


# ============================================================
# _download_file: redirect handling
# ============================================================


@pytest.mark.asyncio
async def test_download_rejects_redirect_to_internal_address(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state = _ClientState(
        responses=[
            _redirect(302, "http://127.0.0.1/evil.zip"),
            _FakeResponse(),
        ],
    )
    _install_fake_httpx(monkeypatch, state)

    with pytest.raises(UnsafeUpdateURLError, match="non-public address"):
        await _RepoZipUpdater()._download_file(
            PUBLIC_ORIGIN,
            str(tmp_path / "update.zip"),
        )

    assert state.requested_urls == [PUBLIC_ORIGIN]


@pytest.mark.asyncio
async def test_download_rejects_redirect_to_non_http_scheme(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state = _ClientState(
        responses=[
            _redirect(302, "file:///etc/passwd"),
            _FakeResponse(),
        ],
    )
    _install_fake_httpx(monkeypatch, state)

    with pytest.raises(UnsafeUpdateURLError, match="Unsupported"):
        await _RepoZipUpdater()._download_file(
            PUBLIC_ORIGIN,
            str(tmp_path / "update.zip"),
        )

    assert state.requested_urls == [PUBLIC_ORIGIN]


@pytest.mark.asyncio
async def test_download_rejects_redirect_without_location(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state = _ClientState(responses=[_FakeResponse(status_code=302, headers={})])
    _install_fake_httpx(monkeypatch, state)

    with pytest.raises(UnsafeUpdateURLError, match="does not provide a location"):
        await _RepoZipUpdater()._download_file(
            PUBLIC_ORIGIN,
            str(tmp_path / "update.zip"),
        )

    assert state.requested_urls == [PUBLIC_ORIGIN]


@pytest.mark.asyncio
async def test_download_rejects_too_many_redirects(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    hop_count = zip_updater_module.MAX_REDIRECTS + 1
    state = _ClientState(
        responses=[
            _redirect(302, f"http://hop{i}.example.com/downloads/a.zip")
            for i in range(1, hop_count + 1)
        ],
    )
    _install_fake_httpx(monkeypatch, state)

    with pytest.raises(UnsafeUpdateURLError, match="Too many redirects"):
        await _RepoZipUpdater()._download_file(
            PUBLIC_ORIGIN,
            str(tmp_path / "update.zip"),
        )

    assert len(state.requested_urls) == hop_count


# ============================================================
# _download_file: allowed public flows still work
# ============================================================


@pytest.mark.asyncio
async def test_download_allows_public_url_and_reports_progress(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    payload = b"zip-bytes"
    state = _ClientState(
        responses=[
            _FakeResponse(
                payload=payload,
                headers={"content-length": str(len(payload))},
            ),
        ],
    )
    _install_fake_httpx(monkeypatch, state)

    progress: list[dict] = []
    target = tmp_path / "update.zip"
    await _RepoZipUpdater()._download_file(
        PUBLIC_ORIGIN,
        str(target),
        progress_callback=progress.append,
    )

    assert target.read_bytes() == payload
    assert state.requested_urls == [PUBLIC_ORIGIN]
    assert state.init_kwargs["follow_redirects"] is False
    assert progress
    assert all(item["url"] == PUBLIC_ORIGIN for item in progress)
    assert progress[-1]["percent"] == 1


@pytest.mark.asyncio
async def test_download_follows_validated_public_redirects(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    payload = b"zip-bytes"
    state = _ClientState(
        responses=[
            _redirect(302, "/mirrors/a.zip"),
            _FakeResponse(
                payload=payload,
                headers={"content-length": str(len(payload))},
            ),
        ],
    )
    _install_fake_httpx(monkeypatch, state)

    target = tmp_path / "update.zip"
    await _RepoZipUpdater()._download_file(PUBLIC_ORIGIN, str(target))

    assert target.read_bytes() == payload
    assert state.requested_urls == [
        PUBLIC_ORIGIN,
        "http://public.example.com/mirrors/a.zip",
    ]


# ============================================================
# _fetch_release_info: same guards on the release API sink
# ============================================================


_RELEASES_JSON = [
    {
        "name": "v4.6.0",
        "published_at": "2026-01-01T00:00:00Z",
        "body": "release notes",
        "tag_name": "v4.6.0",
        "zipball_url": "https://github.com/example/repo/zipball/v4.6.0",
    }
]


@pytest.mark.asyncio
async def test_fetch_release_info_rejects_non_http_scheme(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _ClientState(responses=[_FakeResponse(json_payload=_RELEASES_JSON)])
    _install_fake_httpx(monkeypatch, state)

    with pytest.raises(UnsafeUpdateURLError, match="Unsupported"):
        await _RepoZipUpdater()._fetch_release_info("file:///etc/releases.json")

    assert state.requested_urls == []


@pytest.mark.asyncio
async def test_fetch_release_info_rejects_internal_ip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _ClientState(responses=[_FakeResponse(json_payload=_RELEASES_JSON)])
    _install_fake_httpx(monkeypatch, state)

    with pytest.raises(UnsafeUpdateURLError, match="non-public address"):
        await _RepoZipUpdater()._fetch_release_info("http://169.254.169.254/releases")

    assert state.requested_urls == []


@pytest.mark.asyncio
async def test_fetch_release_info_rejects_internal_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _ClientState(
        responses=[
            _redirect(302, "http://169.254.169.254/latest/meta-data/"),
            _FakeResponse(json_payload=_RELEASES_JSON),
        ],
    )
    _install_fake_httpx(monkeypatch, state)

    with pytest.raises(UnsafeUpdateURLError, match="non-public address"):
        await _RepoZipUpdater()._fetch_release_info(PUBLIC_ORIGIN)

    assert state.requested_urls == [PUBLIC_ORIGIN]


@pytest.mark.asyncio
async def test_fetch_release_info_allows_public_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _ClientState(responses=[_FakeResponse(json_payload=_RELEASES_JSON)])
    _install_fake_httpx(monkeypatch, state)

    releases = await _RepoZipUpdater()._fetch_release_info(
        "http://public.example.com/releases.json",
    )

    assert state.requested_urls == ["http://public.example.com/releases.json"]
    assert releases[0]["version"] == "v4.6.0"
    assert releases[0]["tag_name"] == "v4.6.0"
