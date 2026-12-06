"""Resolve administrator-configured custom endpoints and pin the connection address.

The browser can select a provider, but cannot submit URLs, credentials or headers.
"""

import ipaddress
import socket
from urllib.parse import urlsplit

from .errors import StudioError


def custom_target(url: str, allowed_host: str, allow_loopback: bool) -> tuple[str, dict[str, str], dict]:
    bad = StudioError(503, "invalid_endpoint", "The custom endpoint is not approved.")
    try:
        raw = urlsplit(url)
        host = raw.hostname
        port = raw.port
        if (
            not host
            or host.lower() != allowed_host.lower()
            or raw.username is not None
            or raw.password is not None
            or raw.query
            or raw.fragment
            or raw.scheme not in ("https", "http")
            or "\\" in url
            or any(ord(c) < 33 for c in url)
        ):
            raise bad
        path = raw.path.rstrip("/")
        if path in ("", "/v1"):
            path = (path or "/v1") + "/chat/completions"
        elif not path.endswith("/chat/completions") or "%" in path or ".." in path.split("/"):
            raise bad
        loop = allow_loopback and host in ("localhost", "127.0.0.1")
        if loop:
            ip = "127.0.0.1"
        else:
            if raw.scheme != "https":
                raise bad
            matches = socket.getaddrinfo(host, port or 443, type=socket.SOCK_STREAM)
            addresses = [ipaddress.ip_address(info[4][0]) for info in matches]
            if not addresses or any(not a.is_global or a.is_multicast for a in addresses):
                raise bad
            ip = str(addresses[0])
        netloc = f"[{ip}]" if ":" in ip else ip
        if port is not None:
            netloc += f":{port}"
        authority = host + (f":{port}" if port is not None else "")
        return f"{raw.scheme}://{netloc}{path}", {"Host": authority}, {"sni_hostname": host}
    except (OSError, ValueError) as exc:
        raise bad from exc
