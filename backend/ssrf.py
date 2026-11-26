import ipaddress
import socket
import time
from urllib.parse import urljoin, urlparse

import requests
import urllib3.util.connection as urllib3_connection

# ---------- config (module-level globals) ----------
ALLOWED_PORTS = (80, 443)
MAX_REDIRECTS = 3
NAT64_PREFIX = ipaddress.ip_network("64:ff9b::/96")

guard_on = False        # only connections opened inside safe_get() are checked
blocked_hit = False     # set when the guard refuses a connection


def ip_allowed(ip):
    # Only publicly routable unicast addresses. is_global already excludes private, loopback,
    # link-local (incl. 169.254.169.254), reserved, CGNAT (100.64/10) and 0.0.0.0/8.
    if ip.version == 6:
        # IPv6 forms that smuggle an IPv4 address: judge the embedded address instead.
        if ip.ipv4_mapped:
            return ip_allowed(ip.ipv4_mapped)
        if ip.sixtofour:
            return ip_allowed(ip.sixtofour)
        if ip.teredo:
            return False
        if ip in NAT64_PREFIX:
            return ip_allowed(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    return ip.is_global and not ip.is_multicast


def resolve_ips(host, port):
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [info[4][0].split("%")[0] for info in infos]


def is_safe_url(url):
    # Early, friendly rejection. The real enforcement is the connect-time guard below,
    # because DNS can answer differently between this check and the actual connection.
    try:
        p = urlparse(url)
        port = p.port or (443 if p.scheme == "https" else 80)
    except ValueError:
        return False
    if p.scheme not in ("http", "https") or not p.hostname or p.username or p.password:
        return False
    if port not in ALLOWED_PORTS:
        return False
    try:
        ips = resolve_ips(p.hostname, port)
    except (OSError, UnicodeError):
        return False
    # Every address the name resolves to must be allowed, not just the first.
    return bool(ips) and all(ip_allowed(ipaddress.ip_address(ip)) for ip in ips)


# ---------- connect-time guard ----------
real_create_connection = urllib3_connection.create_connection


def guarded_create_connection(address, *args, **kwargs):
    # Resolve once, validate every address, then connect to that literal IP. There is no
    # second lookup, so DNS rebinding cannot swap in an internal address after the check.
    # TLS still verifies the certificate against the original hostname.
    global blocked_hit
    if not guard_on:
        return real_create_connection(address, *args, **kwargs)
    host, port = address[0].strip("[]"), address[1]
    if port not in ALLOWED_PORTS:
        blocked_hit = True
        raise OSError("port not allowed")
    try:
        ips = resolve_ips(host, port)
    except UnicodeError:
        blocked_hit = True
        raise OSError("bad hostname")
    if not ips or not all(ip_allowed(ipaddress.ip_address(ip)) for ip in ips):
        blocked_hit = True
        raise OSError("address not allowed")
    last_error = None
    for ip in ips:
        try:
            return real_create_connection((ip, port), *args, **kwargs)
        except OSError as e:
            last_error = e
    raise last_error


guarded_create_connection.is_ssrf_guard = True
if not getattr(urllib3_connection.create_connection, "is_ssrf_guard", False):
    urllib3_connection.create_connection = guarded_create_connection


# ---------- fetching ----------
def safe_get(url, headers, connect_timeout, total_timeout, max_bytes, allowed_types, blocked=None):
    # Returns (raw_bytes, content_type, final_url, error). error is "" on success.
    # Redirects are followed by hand so every hop is checked BEFORE it is requested.
    # `blocked` is an optional url -> bool check (e.g. a domain blocklist) applied on every hop.
    global guard_on, blocked_hit
    deadline = time.monotonic() + total_timeout
    session = requests.Session()
    session.trust_env = False        # ignore proxy env vars and .netrc: a proxy would resolve names for us
    guard_on, blocked_hit = True, False
    try:
        for _ in range(MAX_REDIRECTS + 1):
            if time.monotonic() > deadline:
                return b"", "", url, "fetch timed out."
            if (blocked and blocked(url)) or not is_safe_url(url):
                return b"", "", url, "URL not allowed."
            r = session.get(url, headers=headers, timeout=connect_timeout,
                            stream=True, allow_redirects=False)
            if r.is_redirect:
                url = urljoin(url, r.headers.get("Location", ""))
                r.close()
                continue
            r.raise_for_status()
            ctype = r.headers.get("Content-Type", "").lower()
            if not any(t in ctype for t in allowed_types):
                r.close()
                return b"", ctype, url, f"unsupported content type ({ctype or 'unknown'})."
            chunks, size = [], 0
            while size < max_bytes and time.monotonic() < deadline:
                # read1 returns whatever has arrived instead of waiting for a full chunk, so the
                # deadline is checked often. decode_content means a gzip bomb is capped too.
                chunk = r.raw.read1(16384, decode_content=True)
                if not chunk:
                    break
                chunks.append(chunk)
                size += len(chunk)
            r.close()
            return b"".join(chunks)[:max_bytes], ctype, url, ""
        return b"", "", url, "too many redirects."
    except requests.RequestException as e:
        if blocked_hit:
            return b"", "", url, "URL not allowed."
        return b"", "", url, f"fetch failed ({type(e).__name__})."
    finally:
        guard_on = False
        session.close()