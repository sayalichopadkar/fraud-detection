"""Time-based one-time passwords (RFC 6238), compatible with Google Authenticator,
Microsoft Authenticator, Authy and similar apps. Standard library only."""
import base64
import hashlib
import hmac
import secrets
import struct
import time
from urllib.parse import quote


def new_secret() -> str:
    return base64.b32encode(secrets.token_bytes(20)).decode().rstrip("=")


def _code(secret: str, counter: int) -> str:
    key = base64.b32decode(secret + "=" * (-len(secret) % 8), casefold=True)
    digest = hmac.new(key, struct.pack(">Q", counter), hashlib.sha1).digest()
    o = digest[-1] & 0x0F
    n = (struct.unpack(">I", digest[o:o + 4])[0] & 0x7FFFFFFF) % 1_000_000
    return f"{n:06d}"


def now_code(secret: str, at: float | None = None) -> str:
    return _code(secret, int((at or time.time()) // 30))


def verify(secret: str, code: str, window: int = 1) -> bool:
    code = (code or "").replace(" ", "")
    if not (secret and code.isdigit() and len(code) == 6):
        return False
    step = int(time.time() // 30)
    return any(hmac.compare_digest(_code(secret, step + d), code) for d in range(-window, window + 1))


def uri(secret: str, username: str) -> str:
    label = quote(f"Fraud Sentinel:{username}")
    return f"otpauth://totp/{label}?secret={secret}&issuer=Fraud%20Sentinel&digits=6&period=30"


def pretty(secret: str) -> str:
    return " ".join(secret[i:i + 4] for i in range(0, len(secret), 4))
