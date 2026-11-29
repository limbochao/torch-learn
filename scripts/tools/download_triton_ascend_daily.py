#!/usr/bin/env python3
"""查询并下载 Triton-Ascend 每日 wheel，复用同目录 torch_npu 下载脚本的 OBS 和下载实现。

* ``--source``：``daily``（默认，OBS 时间戳目录）或 ``nightly``（华为云公开 nightly 索引）。
  两者是不同的发布来源，不会自动切换。
* ``--build``：``latest``（默认）、日期 ``YYYYMMDD`` 或精确时间戳 ``YYYYMMDDhhmmss``。
  优先探测脚本内置的构建时间窗口（中心前后各 60 秒），再查 22 点和其他时段。
  ``latest`` 查北京时间最近 7 天；找到目标 wheel 后停止，不保证选择当天最后一次构建。
* ``--python-version``：支持 ``3.11``、``311``、``python311``，默认当前 Python 主次版本。
* ``--arch``：``x86_64`` 或 ``aarch64``，默认当前架构，也支持 ``amd64``、``x64``、``arm64``。
* ``--output-dir``：下载目录，默认当前工作目录。
* ``--list-builds N``：列出最多 N 个发现的构建，默认关闭；daily 支持用 ``--build`` 限定日期。
* ``--resolve-only``：只显示选中的对象和下载地址，默认关闭。
* ``--wheel-url``：已有完整 wheel URL 时直接使用，并从 URL 提取构建时间、Python 版本和架构，
  无需列目录；仍会校验 ``--build``、``--python-version`` 和 ``--arch``。
* ``--package-version``：daily wheel 文件名中的基础版本号，默认 ``3.6.0``。
* ``--timeout``：单次请求超时秒数，默认 30，这是隐藏的调试配置。

daily 以 16 个线程 HEAD 探测公开目录占位对象，复用各线程的 HTTPS 连接，完成一个立即补充一个。
探测和下载共享本次运行中的 DNS 解析结果，避免服务端关闭连接后反复并发解析同一域名。
时间窗口只是启发式顺序，未命中仍会完整遍历。仅探测可读对象，不需要列目录权限。
兼容 manylinux_2_27 + manylinux_2_34/2_28，以及带或不带 +dev 时间戳的版本名。
公开 nightly 索引是独立来源。HTTPS 与 torch_npu 脚本一致，不校验证书。仅下载，不安装。
"""

from __future__ import annotations

import argparse
import http.client
import platform
import re
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from itertools import islice
from pathlib import Path
from threading import Event, Lock, local
from time import monotonic, sleep
from typing import Iterable, Iterator

from download_torch_npu_daily import BuildError, ObjectInfo, ObsClient, normalize_arch, normalize_python_version


OBS_ENDPOINT = "https://ascend-triton-open.obs.cn-north-4.myhuaweicloud.com"
OBS_PREFIX = "triton-ascend/"
NIGHTLY_INDEX = "https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/triton-ascend/"
BUILD_RE = re.compile(r"\d{8}(?:\d{6})?")
BEIJING = timezone(timedelta(hours=8))
PROBE_WORKERS = 16
LOOKBACK_DAYS = 7
# Repeated batches in the supplied 2026-10-29..2026-11-09 history:
# 22:04:01 (7 observations), 22:33:37 (3), 18:21:03 (11, including 18:20).
# Keep evening batches first; these are time-of-day windows, not exact-date hits.
BUILD_TIME_WINDOWS = (("22:04:01", 60), ("22:33:37", 60), ("18:21:03", 60))


class CachedConnector:
    """Resolve each connection target once, including proxies, across all workers."""

    def __init__(self) -> None:
        self._addresses: dict[tuple[str, int], list[tuple]] = {}
        self._lock = Lock()

    def connect(self, address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None):
        with self._lock:
            addresses = self._addresses.get(address)
            if addresses is None:
                addresses = socket.getaddrinfo(*address, type=socket.SOCK_STREAM)
                self._addresses[address] = addresses
        last_error = None
        for family, socktype, proto, _, sockaddr in addresses:
            sock = None
            try:
                sock = socket.socket(family, socktype, proto)
                if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                    sock.settimeout(timeout)
                if source_address:
                    sock.bind(source_address)
                sock.connect(sockaddr)
                return sock
            except OSError as error:
                if sock is not None:
                    sock.close()
                last_error = error
        # Let the next attempt refresh stale addresses, without evicting a newer lookup.
        with self._lock:
            if self._addresses.get(address) is addresses:
                del self._addresses[address]
        if last_error is not None:
            raise last_error
        raise OSError("getaddrinfo returns an empty list")


class ProbeHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, *args, connector: CachedConnector, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._create_connection = connector.connect

    def connect(self) -> None:
        http.client.HTTPConnection.connect(self)
        hostname = self._tunnel_host or self.host
        # Expose the TLS socket before the handshake so cancellation can interrupt it.
        self.sock = self._context.wrap_socket(self.sock, server_hostname=hostname, do_handshake_on_connect=False)
        self.sock.do_handshake()


class CachedHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, context, connector: CachedConnector) -> None:
        super().__init__(context=context)
        self.connector = connector

    def https_open(self, req):
        return self.do_open(ProbeHTTPSConnection, req, context=self._context, connector=self.connector)


class KeepAliveHTTPSHandler(CachedHTTPSHandler):
    """HEAD-only handler; urllib's proxy, authentication and redirect handlers remain in use."""

    def __init__(self, context, connector: CachedConnector) -> None:
        super().__init__(context, connector)
        self.connections: dict[tuple[str, str | None], http.client.HTTPSConnection] = {}

    def do_open(self, http_class, req, **http_conn_args):
        key = (req.host, req._tunnel_host)
        connection = self.connections.get(key)
        headers = dict(req.unredirected_hdrs)
        headers.update({name: value for name, value in req.headers.items() if name not in headers})
        headers = {name.title(): value for name, value in headers.items()}
        headers["Connection"] = "keep-alive"
        proxy_auth = headers.pop("Proxy-Authorization", None) if req._tunnel_host else None
        if connection is None:
            connection = http_class(req.host, timeout=req.timeout, **http_conn_args)
            if req._tunnel_host:
                tunnel_headers = {"Proxy-Authorization": proxy_auth} if proxy_auth else {}
                connection.set_tunnel(req._tunnel_host, headers=tunnel_headers)
            self.connections[key] = connection
        try:
            connection.request(req.get_method(), req.selector, req.data, headers)
            response = connection.getresponse()
        except (OSError, http.client.HTTPException) as error:
            connection.close()
            raise urllib.error.URLError(error) from error
        response.url = req.get_full_url()
        response.msg = response.reason
        return response

    def interrupt(self) -> None:
        for connection in list(self.connections.values()):
            sock = connection.sock
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def close(self) -> None:
        for connection in list(self.connections.values()):
            connection.close()
        self.connections.clear()


class DailyClient(ObsClient):
    def __init__(self, timeout: float = 30.0) -> None:
        super().__init__(timeout)
        self.endpoint = OBS_ENDPOINT
        self._connector = CachedConnector()
        self._opener = urllib.request.build_opener(CachedHTTPSHandler(self.ssl_context, self._connector))
        self._head_local = local()
        self._head_handlers: list[KeepAliveHTTPSHandler] = []
        self._head_lock = Lock()

    def close_head_connections(self) -> None:
        with self._head_lock:
            handlers = list(self._head_handlers)
        for handler in handlers:
            handler.close()

    def interrupt_head_connections(self) -> None:
        with self._head_lock:
            handlers = list(self._head_handlers)
        for handler in handlers:
            handler.interrupt()

    def close(self) -> None:
        self.close_head_connections()
        self._head_handlers.clear()

    def _open(self, url: str, method: str = "GET"):
        request = urllib.request.Request(
            url, method=method, headers={"User-Agent": "triton-ascend-build-downloader/1.0"}
        )
        try:
            if method == "HEAD":
                if not hasattr(self._head_local, "opener"):
                    handler = KeepAliveHTTPSHandler(self.ssl_context, self._connector)
                    self._head_local.opener = urllib.request.build_opener(handler)
                    with self._head_lock:
                        self._head_handlers.append(handler)
                return self._head_local.opener.open(request, timeout=self.timeout)
            return self._opener.open(request, timeout=self.timeout)
        except urllib.error.HTTPError as error:
            raise BuildError(f"request failed with HTTP {error.code}: {url}") from error
        except urllib.error.URLError as error:
            raise BuildError(f"request failed: {error.reason}") from error

    def object_url(self, key: str) -> str:
        if key.startswith(("https://", "http://")):
            parts = urllib.parse.urlsplit(key)
            path = urllib.parse.quote(urllib.parse.unquote(parts.path), safe="/")
            return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))
        return super().object_url(key)

    def head_object(self, obj: ObjectInfo) -> ObjectInfo:
        with self._open(self.object_url(obj.key), method="HEAD") as response:
            size = response.headers.get("Content-Length")
            if size is None or int(size) <= 0:
                raise BuildError(f"wheel has no positive Content-Length: {obj.key}")
            return ObjectInfo(obj.key, int(size), response.headers.get("Last-Modified", ""))

    def probe_object(self, key: str, stop: Event | None = None) -> ObjectInfo | None:
        for attempt in range(3):
            if stop is not None and stop.is_set():
                return None
            try:
                with self._open(self.object_url(key), method="HEAD") as response:
                    size = int(response.headers.get("Content-Length", "0"))
                    return ObjectInfo(key, size, response.headers.get("Last-Modified", ""))
            except (BuildError, OSError) as error:
                cause = error.__cause__ if isinstance(error, BuildError) else error
                if isinstance(cause, urllib.error.HTTPError):
                    cause.close()
                if stop is not None and stop.is_set():
                    return None
                if isinstance(cause, urllib.error.HTTPError):
                    if cause.code in (403, 404):
                        return None
                    retryable = cause.code == 429 or 500 <= cause.code < 600
                else:
                    retryable = isinstance(cause, (urllib.error.URLError, OSError))
                if not retryable:
                    raise
                if attempt == 2:
                    raise BuildError(f"HEAD probe failed after 3 attempts: {key}: {error}") from error
                print(f"Retrying HEAD {key}: {error}", file=sys.stderr, flush=True)
                sleep(0.25 * (2 ** attempt))
        return None


class WheelLinks(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__()
        self.base_url = base_url
        self.objects: list[ObjectInfo] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        href = dict(attrs).get("href")
        if href:
            url = urllib.parse.urljoin(self.base_url, href)
            if urllib.parse.urlsplit(url).scheme in ("https", "http") and wheel_info(url) is not None:
                self.objects.append(ObjectInfo(url, 0, ""))


def wheel_info(key: str) -> tuple[str, str, str] | None:
    path = urllib.parse.unquote(urllib.parse.urlsplit(key).path)
    filename = path.rsplit("/", 1)[-1]
    if not filename.startswith("triton_ascend-") or not filename.endswith(".whl"):
        return None
    parts = filename[:-4].rsplit("-", 3)
    if len(parts) != 4:
        return None
    version, python_tag, abi_tag, platforms = parts
    if python_tag != abi_tag or not re.fullmatch(r"cp3\d{1,2}", python_tag):
        return None
    parent = path.rsplit("/", 2)
    if len(parent) == 3 and re.fullmatch(r"\d{14}", parent[1]):
        build = parent[1]
    else:
        match = re.search(r"[.+]dev(\d{8}(?:\d{6})?)$", version)
        if match is None:
            return None
        build = match.group(1)
    return build, python_tag[2:], platforms


def candidate_timestamps(build: str) -> Iterator[str]:
    if len(build) == 14:
        yield build
        return
    now = datetime.now(BEIJING)
    if build == "latest":
        dates = [(now - timedelta(days=offset)).strftime("%Y%m%d") for offset in range(LOOKBACK_DAYS)]
    else:
        dates = [build]
    cutoff = now.strftime("%Y%m%d%H%M%S")
    preferred: list[int] = []
    seen: set[int] = set()
    for center, radius in BUILD_TIME_WINDOWS:
        hour, minute, second = map(int, center.split(":"))
        center_second = hour * 3600 + minute * 60 + second
        for distance in range(radius + 1):
            for offset in ((0,) if distance == 0 else (-distance, distance)):
                value = center_second + offset
                if 0 <= value < 86400 and value not in seen:
                    seen.add(value)
                    preferred.append(value)
    for date in dates:
        for second in preferred:
            candidate = f"{date}{second // 3600:02d}{second // 60 % 60:02d}{second % 60:02d}"
            if candidate <= cutoff:
                yield candidate
    hour_groups = [[22], [hour for hour in range(23, -1, -1) if hour != 22]]
    for hours in hour_groups:
        for date in dates:
            for hour in hours:
                for second in range(3599, -1, -1):
                    if hour * 3600 + second in seen:
                        continue
                    candidate = f"{date}{hour:02d}{second // 60:02d}{second % 60:02d}"
                    if candidate <= cutoff:
                        yield candidate


def iter_obs_builds(client: DailyClient, build: str) -> Iterator[str]:
    candidates = candidate_timestamps(build)
    probed = 0
    last_progress = 0.0
    stop = Event()

    def probe(candidate: str) -> bool:
        return client.probe_object(f"{OBS_PREFIX}{candidate}/", stop) is not None

    pool = ThreadPoolExecutor(max_workers=PROBE_WORKERS)
    pending = {}

    def submit_one() -> None:
        candidate = next(candidates, None)
        if candidate is not None:
            pending[pool.submit(probe, candidate)] = candidate

    try:
        for _ in range(PROBE_WORKERS):
            submit_one()
        while pending:
            if monotonic() - last_progress >= 5:
                candidate = next(iter(pending.values()))
                print(f"Probing OBS {candidate} (HEAD, {probed} timestamps checked)", file=sys.stderr, flush=True)
                last_progress = monotonic()
            done, _ = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
            for future in done:
                candidate = pending.pop(future)
                found = future.result()
                probed += 1
                if found:
                    print(f"Found OBS build: {candidate} ({probed} HEAD checks)", file=sys.stderr, flush=True)
                    yield candidate
                submit_one()
    finally:
        stop.set()
        for future in pending:
            future.cancel()
        # Interrupt pending HEAD reads so an unrelated slow probe cannot delay a hit.
        client.interrupt_head_connections()
        pool.shutdown(wait=True, cancel_futures=True)
        client.close_head_connections()


def list_obs_builds(client: DailyClient, build: str, count: int) -> list[str]:
    with closing(iter_obs_builds(client, build)) as builds:
        return sorted(islice(builds, count), reverse=True)


def list_nightly_objects(client: DailyClient) -> list[ObjectInfo]:
    with client._open(NIGHTLY_INDEX) as response:
        parser = WheelLinks(response.geturl())
        parser.feed(response.read().decode("utf-8"))
    return list(dict.fromkeys(parser.objects))


def matching_build(candidate: str, build: str) -> bool:
    return build == "latest" or candidate == build or (len(build) == 8 and candidate.startswith(build))


def choose_wheel(
    objects: Iterable[ObjectInfo], build: str, python_tag: str, arch: str
) -> tuple[ObjectInfo, str] | None:
    matches: list[tuple[str, ObjectInfo]] = []
    for obj in objects:
        info = wheel_info(obj.key)
        if info is None:
            continue
        candidate, wheel_python, platforms = info
        if matching_build(candidate, build) and wheel_python == python_tag and all(
            tag.startswith("manylinux_") and tag.endswith(f"_{arch}") for tag in platforms.split(".")
        ):
            matches.append((candidate, obj))
    if not matches:
        return None
    newest = max(candidate for candidate, _ in matches)
    packages = [obj for candidate, obj in matches if candidate == newest]
    if len(packages) != 1:
        names = ", ".join(obj.key for obj in packages)
        raise BuildError(f"multiple matching wheels found for build {newest}: {names}")
    return packages[0], newest


def resolve_obs_build(
    client: DailyClient, build: str, python_tag: str, arch: str, package_version: str
) -> ObjectInfo | None:
    for version in (f"{package_version}+dev{build}", package_version):
        for minor in (34, 28):
            filename = (
                f"triton_ascend-{version}-cp{python_tag}-cp{python_tag}-"
                f"manylinux_2_27_{arch}.manylinux_2_{minor}_{arch}.whl"
            )
            package = client.probe_object(f"{OBS_PREFIX}{build}/{filename}")
            if package is not None and package.size > 0:
                return package
    return None


def resolve_obs(
    client: DailyClient, build: str, python_tag: str, arch: str, package_version: str
) -> tuple[ObjectInfo, str] | None:
    if len(build) == 14:
        package = resolve_obs_build(client, build, python_tag, arch, package_version)
        return (package, build) if package is not None else None
    with closing(iter_obs_builds(client, build)) as builds:
        for candidate in builds:
            package = resolve_obs_build(client, candidate, python_tag, arch, package_version)
            if package is not None:
                return package, candidate
    return None


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Discover and download Triton-Ascend daily wheels.")
    parser.add_argument("--source", choices=("daily", "nightly"), default="daily")
    parser.add_argument(
        "--build",
        default="latest",
        help="daily date (YYYYMMDD, auto-select timestamp) or build ID (YYYYMMDDhhmmss), default: latest",
    )
    parser.add_argument(
        "--python-version",
        type=normalize_python_version,
        default=normalize_python_version(f"{sys.version_info.major}.{sys.version_info.minor}"),
        metavar="VERSION",
    )
    parser.add_argument("--arch", type=normalize_arch, default=normalize_arch(platform.machine()))
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    parser.add_argument("--list-builds", type=int, metavar="N", help="list up to N discovered daily build IDs and exit")
    parser.add_argument("--resolve-only", action="store_true", help="print the selected URL without downloading")
    parser.add_argument("--wheel-url", help="use a known wheel URL without listing directories")
    parser.add_argument("--package-version", default="3.6.0", help="daily wheel base version, default: 3.6.0")
    parser.add_argument("--timeout", type=float, default=30.0, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)
    if args.build != "latest":
        if not BUILD_RE.fullmatch(args.build):
            parser.error("--build must be 'latest', YYYYMMDD, or YYYYMMDDhhmmss")
        date_format = "%Y%m%d" if len(args.build) == 8 else "%Y%m%d%H%M%S"
        try:
            datetime.strptime(args.build, date_format)
        except ValueError:
            parser.error("--build contains an invalid date or time")
        if args.source == "daily" and args.build[:8] > datetime.now(BEIJING).strftime("%Y%m%d"):
            parser.error("--build is in the future (Asia/Shanghai)")
    if args.list_builds is not None and args.list_builds < 1:
        parser.error("--list-builds must be positive")
    if args.wheel_url and (args.list_builds is not None or args.source != "daily"):
        parser.error("--wheel-url cannot be combined with --list-builds or --source nightly")
    if args.arch not in ("x86_64", "aarch64"):
        parser.error("--arch must be x86_64 or aarch64 (aliases: amd64, x64, arm64)")
    if not re.fullmatch(r"[0-9][0-9A-Za-z._]*", args.package_version):
        parser.error("--package-version must be a base version such as 3.6.0")
    client = DailyClient(args.timeout)
    try:
        if args.wheel_url:
            parts = urllib.parse.urlsplit(args.wheel_url)
            if parts.scheme not in ("https", "http") or not parts.netloc:
                parser.error("--wheel-url must be an HTTP or HTTPS URL")
            selection = choose_wheel(
                [ObjectInfo(args.wheel_url, 0, "")], args.build, args.python_version, args.arch
            )
        elif args.source == "nightly":
            objects = list_nightly_objects(client)
            if args.list_builds is not None:
                builds = sorted({info[0] for obj in objects if (info := wheel_info(obj.key)) is not None}, reverse=True)
                print("\n".join(builds[:args.list_builds]))
                return 0
            selection = choose_wheel(objects, args.build, args.python_version, args.arch)
        else:
            if args.list_builds is not None:
                print("\n".join(list_obs_builds(client, args.build, args.list_builds)))
                return 0
            selection = resolve_obs(client, args.build, args.python_version, args.arch, args.package_version)
        if selection is None:
            version = f"{args.python_version[0]}.{args.python_version[1:]}"
            raise BuildError(f"no Python {version} {args.arch} wheel found for build {args.build!r}")
        package, build = selection
        if package.size == 0:
            package = client.head_object(package)
        print(f"Source: {'wheel URL' if args.wheel_url else args.source}")
        print(f"Build: {build}")
        print(f"Object: {package.key}")
        print(f"Size: {package.size}")
        print(f"Last modified: {package.last_modified}")
        print(f"URL: {client.object_url(package.key)}")
        if not args.resolve_only:
            filename = urllib.parse.unquote(urllib.parse.urlsplit(package.key).path).rsplit("/", 1)[-1]
            destination = args.output_dir / filename
            client.download(package, destination)
            print(f"Saved to: {destination.resolve()}")
        return 0
    except (BuildError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
