"""Sign-in with a one-time code sent by email.

Codes are sent and checked by Neon Auth (managed Better Auth) in the same Neon project as the
database, so no mail server or mail API key is needed. With no NEON_AUTH_URL on a developer's
machine, the code is written to the server log instead; a hosted copy never does that.
"""
import hmac
import logging
import secrets
import time

import httpx

from . import config, models

log = logging.getLogger("auth")

_dev_codes: dict[str, tuple[str, float]] = {}


async def _neon(path: str, body: dict) -> httpx.Response:
    try:
        async with httpx.AsyncClient(timeout=30) as http:
            return await http.post(f"{config.NEON_AUTH_URL}{path}", json=body)
    except httpx.HTTPError as exc:
        raise models.ServiceError("The sign-in service is not reachable. Try again.") from exc


async def send_code(email: str) -> None:
    if config.NEON_AUTH_URL:
        response = await _neon("/email-otp/send-verification-otp", {"email": email, "type": "sign-in"})
        if response.status_code == 429:
            raise models.ServiceError("Too many codes were requested. Wait a few minutes.")
        if response.status_code != 200:
            log.warning("Neon Auth send failed: %s %s", response.status_code, response.text[:200])
            raise models.ServiceError("The code could not be sent. Check the address and try again.")
    elif config.DEV_LOGIN:
        code = f"{secrets.randbelow(1_000_000):06d}"
        _dev_codes[email] = (code, time.monotonic() + 300)
        log.warning("DEVELOPMENT SIGN-IN: the code for %s is %s", email, code)
    else:
        raise models.ServiceError("Sign-in is not set up on this server (NEON_AUTH_URL).")


async def check_code(email: str, code: str) -> bool:
    if config.NEON_AUTH_URL:
        response = await _neon("/sign-in/email-otp", {"email": email, "otp": code})
        if response.status_code == 200:
            return True
        if response.status_code >= 500:
            raise models.ServiceError("The sign-in service is having trouble. Try again.")
        return False
    saved = _dev_codes.get(email)
    if config.DEV_LOGIN and saved and time.monotonic() < saved[1] and hmac.compare_digest(saved[0], code):
        del _dev_codes[email]
        return True
    return False
