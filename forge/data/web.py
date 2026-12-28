"""Read-only public HTTPS. No auth, cookies, proxies or automatic redirects."""
import http.client
import ipaddress
import json
import re
import socket
import ssl
from contextlib import contextmanager
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit, urlunsplit

import psutil

from forge import __version__

AGENT = f"ForgeAIStudio/{__version__} (desktop; interactive public data search)"
SECRET = re.compile(r"(?i)(?:password|passwd|secret|token|api[-_]?key|access[-_]?key|signature|credential|"
                    r"^(?:sig|auth|authorization|bearer|jwt|key|pat)$)")
_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_NUMERIC = re.compile(r"(?:0x[0-9a-f]+|\d+)(?:\.(?:0x[0-9a-f]+|\d+))*")
_SPECIAL = tuple(map(ipaddress.ip_network, (
    "192.0.0.0/24", "192.88.99.0/24", "2001::/23", "2002::/16", "3fff::/20",
)))
_IPV6_UNICAST = ipaddress.ip_network("2000::/3")


def public_url(value, *, transient=False):
    if (not isinstance(value, str) or len(value) > (16384 if transient else 2048)
            or re.search(r"[\x00-\x1f\x7f\\]", value) or value != value.strip()):
        raise ValueError("Укажите корректный адрес HTTPS")
    try:
        parsed = urlsplit(value)
        host = (parsed.hostname or "").encode("idna").decode("ascii").removesuffix(".").lower()
        port = parsed.port
    except (ValueError, UnicodeError):
        raise ValueError("Некорректное имя сервера или порт") from None
    if (parsed.scheme != "https" or port not in (443, None) or not host or parsed.username is not None
            or "%" in host or host.endswith((".localhost", ".local", ".internal", ".home.arpa", ".onion"))
            or host == "localhost" or ("." not in host and ":" not in host)):
        raise ValueError("Разрешены только общедоступные HTTPS-адреса без авторизации")
    if not transient and (parsed.fragment or any(SECRET.search(k.strip()) for k, _ in
                                                 parse_qsl(parsed.query.replace(";", "&"), keep_blank_values=True))):
        raise ValueError("Используйте общедоступную ссылку без токенов и подписей")
    domain = f"[{host}]" if ":" in host else host
    if len(host) > 253 or not re.fullmatch(r"[a-z0-9.:\-]+", host):
        raise ValueError("Некорректное имя сервера")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        if _NUMERIC.fullmatch(host) or not all(_LABEL.fullmatch(label) for label in host.split(".")):
            raise ValueError("Некорректное имя сервера")
    else:
        _check_ip(literal)
    return urlunsplit(("https", domain, quote(parsed.path or "/", safe="/%:@+-._~!$&'()*;=,"),
                       quote(parsed.query, safe="=&%:@+-._~!$'()*;,/"), ""))


def _check_ip(address):
    # Keep a consistent policy across Python versions and exclude transition mechanisms.
    if (not address.is_global or address.is_multicast or address.is_reserved or address.is_loopback
            or address.is_link_local or any(address in net for net in _SPECIAL)
            or address.version == 6 and (address not in _IPV6_UNICAST or address.scope_id)):
        raise ValueError("Локальные, частные и служебные адреса недоступны для загрузки")


def _check_interfaces(addresses):
    """An adapter may use a globally assigned address, including a VPN endpoint."""
    try:
        for interface in psutil.net_if_addrs().values():
            for nic in interface:
                if nic.family not in (socket.AF_INET, socket.AF_INET6) or not nic.address:
                    continue
                own = ipaddress.ip_address(nic.address.split("%")[0])
                mask = int(ipaddress.ip_address(nic.netmask)) if nic.netmask else 0
                peer = ipaddress.ip_address(nic.ptp.split("%")[0]) if nic.ptp else None
                for ip in addresses:
                    if ip.version == own.version and (ip in (own, peer) or
                            mask and int(ip) & mask == int(own) & mask):
                        raise ValueError("Загрузка из непосредственно подключённой сети запрещена")
    except (OSError, psutil.Error):
        raise ValueError("Не удалось проверить сетевые интерфейсы устройства") from None


def _connect(host, timeout):
    # Validate every DNS answer and connect to that numeric IP while verifying TLS against the hostname.
    addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    resolved = [ipaddress.ip_address(addr[0]) for _, _, _, _, addr in addresses]
    for ip in resolved:
        _check_ip(ip)
    _check_interfaces(resolved)
    context = ssl.create_default_context()
    for family, kind, protocol, _, address in addresses[:3]:
        raw = socket.socket(family, kind, protocol)
        try:
            raw.settimeout(timeout)
            raw.connect(address)
            conn = http.client.HTTPSConnection(host, timeout=timeout, context=context)
            conn.sock = context.wrap_socket(raw, server_hostname=host)
            return conn
        except ssl.SSLError:
            raw.close()
            raise
        except OSError:
            raw.close()
    raise OSError("Соединение не установлено")


class WebError(ValueError):
    def __init__(self, status):
        self.status = status
        if status in (401, 403, 451):
            msg = "Источник ограничивает доступ. Выберите открытую версию"
        elif status == 429:
            msg = "Сервис ограничил частоту запросов. Повторите позже"
        elif status == 404:
            msg = "Публичный источник не найден"
        else:
            msg = "Не удалось загрузить данные с сервера"
        super().__init__(f"{msg} (HTTP {status})")


@contextmanager
def request(url, headers=None, *, timeout=10, method="GET"):
    url = public_url(url)
    if method not in ("GET", "HEAD") or any(
            key not in ("Range", "If-Range") or not isinstance(value, str)
            or len(value) > 512 or not re.fullmatch(r"[\x20-\x7e]+", value)
            for key, value in (headers or {}).items()):
        raise ValueError("Для загрузки разрешены только запросы без авторизации")
    for hop in range(6):
        target = urlsplit(url)
        conn = None
        response = None
        try:
            conn = _connect(target.hostname, timeout)
            route = target.path + ("?" + target.query if target.query else "")
            conn.request(method, route, headers={"User-Agent": AGENT, "Accept-Encoding": "identity",
                                                  "Connection": "close", **(headers or {})})
            response = conn.getresponse()
            if response.status in (301, 302, 303, 307, 308):
                location = response.getheader("Location")
                if not location or re.search(r"[\x00-\x1f\x7f\\]", location):
                    raise ValueError("Источник вернул пустое перенаправление")
                url = public_url(urljoin(url, location), transient=True)
                continue
            if response.status not in (200, 206):
                raise WebError(response.status)
            if response.getheader("Content-Encoding", "identity").lower() != "identity":
                raise ValueError("Сервер не поддерживает загрузку без дополнительного сжатия")
            yield response
            return
        except ssl.SSLError:
            raise ValueError("Сервер не прошёл проверку сертификата TLS") from None
        except (OSError, http.client.HTTPException) as exc:
            if response is not None and isinstance(exc, OSError) and not isinstance(exc, (ConnectionError, TimeoutError)):
                raise
            raise ValueError("Обрыв соединения. Проверьте доступ в Интернет и повторите попытку") from None
        finally:
            if response is not None:
                response.close()
            if conn:
                conn.close()
    raise ValueError("Слишком много перенаправлений при скачивании")


def read_bytes(url, limit, *, timeout=10):
    with request(url, timeout=timeout) as response:
        data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError("Слишком большой ответ сервера. Уточните запрос")
        return data


def api(url, params=None, *, limit=8 << 20, timeout=10):
    if params:
        url += "?" + urlencode(params, doseq=True)
    try:
        return json.loads(read_bytes(url, limit, timeout=timeout))
    except (json.JSONDecodeError, UnicodeError):
        raise ValueError("Вместо описания источник вернул неизвестный формат") from None
