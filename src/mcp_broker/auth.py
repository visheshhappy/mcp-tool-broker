"""
Who is asking: verifies the Factigent login token on chat requests.

The Factigent auth service issues RS256-signed JWTs (iss http://factigent.com,
sub = username, roles = [{"authority": "ROLE_..."}], permissions = [...]) and
compresses the payload with DEFLATE (header "zip": "DEF"). The API gateway
verifies them with the service's public key; this module does the same, so
the broker accepts exactly the tokens the rest of Factigent accepts.

The token arrives as "Authorization: Bearer <jwt>" or, as at the gateway,
"Fact-Auth-Token: Bearer <jwt>".

Settings (environment):
  FACTIGENT_JWT_PUBLIC_KEY_PATH  public key, PEM or DER (required)
  FACTIGENT_JWT_ISSUER           expected iss; default http://factigent.com;
                                 empty to skip the check
  CHAT_ALLOWED_ROLES             roles that may use the chat, comma-separated;
                                 default the four Factigent user roles
  AUTH_DISABLED                  true only for local testing: no token, the
                                 X-User-Id header names the user
"""

from __future__ import annotations

import json
import os
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jwt
from cryptography.hazmat.primitives.serialization import (
    load_der_public_key,
    load_pem_public_key,
)
from dotenv import load_dotenv

# The settings below may be in the repo's .env rather than the environment.
load_dotenv()

DEFAULT_ISSUER = "http://factigent.com"
DEFAULT_ALLOWED_ROLES = (
    "ROLE_USER,ROLE_ADMIN,ROLE_SERVICE_ADMIN,ROLE_SUPER_ADMIN"
)
LEEWAY_SECONDS = 30


class AuthError(Exception):
    """The request is not authenticated (HTTP 401)."""


class ForbiddenError(Exception):
    """The user is authenticated but may not use the chat (HTTP 403)."""


@dataclass(frozen=True)
class Identity:
    user_id: str
    name: str | None = None
    email: str | None = None
    roles: frozenset[str] = field(default_factory=frozenset)
    permissions: frozenset[str] = field(default_factory=frozenset)
    # The token's "locationaccess" claim, when the auth service sends it:
    # [{"location": ..., "area": ..., "product": ...}]. None means the token
    # carries no site restriction.
    location_access: tuple[dict[str, Any], ...] | None = None
    # The raw token, passed on to the APIs the tools call.
    token: str | None = None


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().casefold() in {"1", "true", "yes", "on"}


def extract_token(
    authorization: str | None,
    fact_auth_token: str | None,
) -> str | None:
    for header in (authorization, fact_auth_token):
        value = str(header or "").strip()
        if not value:
            continue
        scheme, _, token = value.partition(" ")
        if scheme.casefold() == "bearer" and token.strip():
            return token.strip()
        raise AuthError("Use 'Bearer <token>' in the Authorization header.")
    return None


def _load_public_key(path: str) -> Any:
    data = Path(path).expanduser().read_bytes()
    if b"-----BEGIN" in data:
        return load_pem_public_key(data)
    return load_der_public_key(data)


def _inflate(payload: bytes) -> bytes:
    # jjwt's DEFLATE codec writes zlib-wrapped data; accept raw DEFLATE too.
    try:
        return zlib.decompress(payload)
    except zlib.error:
        return zlib.decompress(payload, -zlib.MAX_WBITS)


class TokenVerifier:
    def __init__(
        self,
        public_key: Any,
        *,
        issuer: str | None = DEFAULT_ISSUER,
        allowed_roles: set[str] | None = None,
    ) -> None:
        self.public_key = public_key
        self.issuer = issuer or None
        self.allowed_roles = (
            allowed_roles
            if allowed_roles is not None
            else set(DEFAULT_ALLOWED_ROLES.split(","))
        )
        self._jws = jwt.PyJWS()

    @classmethod
    def from_environment(cls) -> "TokenVerifier":
        path = os.getenv("FACTIGENT_JWT_PUBLIC_KEY_PATH", "").strip()
        if not path:
            raise RuntimeError(
                "FACTIGENT_JWT_PUBLIC_KEY_PATH is not set. Point it at the "
                "Factigent auth service's public key, or set "
                "AUTH_DISABLED=true for local testing only."
            )
        roles = os.getenv("CHAT_ALLOWED_ROLES", DEFAULT_ALLOWED_ROLES)
        return cls(
            _load_public_key(path),
            issuer=os.getenv("FACTIGENT_JWT_ISSUER", DEFAULT_ISSUER).strip(),
            allowed_roles={r.strip() for r in roles.split(",") if r.strip()},
        )

    def _check_claims(self, claims: dict[str, Any]) -> None:
        now = time.time()

        exp = claims.get("exp")
        if not isinstance(exp, (int, float)):
            raise AuthError("The token has no expiry.")
        if now > exp + LEEWAY_SECONDS:
            raise AuthError("The token has expired.")

        nbf = claims.get("nbf")
        if isinstance(nbf, (int, float)) and now < nbf - LEEWAY_SECONDS:
            raise AuthError("The token is not valid yet.")

        if not str(claims.get("sub") or "").strip():
            raise AuthError("The token names no user.")

        if self.issuer is not None and claims.get("iss") != self.issuer:
            raise AuthError("The token was not issued by Factigent.")

    def verify(self, token: str) -> Identity:
        try:
            decoded = self._jws.decode_complete(
                token,
                key=self.public_key,
                algorithms=["RS256"],
            )
        except jwt.InvalidSignatureError:
            raise AuthError("The token signature is not valid.")
        except jwt.PyJWTError:
            raise AuthError("The token is malformed.")

        payload = decoded["payload"]
        if str(decoded["header"].get("zip", "")).upper() == "DEF":
            try:
                payload = _inflate(payload)
            except zlib.error:
                raise AuthError("The token payload could not be read.")

        try:
            claims = json.loads(payload)
        except ValueError:
            raise AuthError("The token payload could not be read.")

        if not isinstance(claims, dict):
            raise AuthError("The token payload could not be read.")

        self._check_claims(claims)

        roles = frozenset(
            str(item.get("authority") if isinstance(item, dict) else item)
            for item in claims.get("roles") or []
        )

        if self.allowed_roles and not roles & self.allowed_roles:
            raise ForbiddenError("Your role does not allow using the chat.")

        location_access = claims.get("locationaccess")

        return Identity(
            user_id=str(claims["sub"]),
            name=claims.get("name"),
            email=claims.get("email"),
            roles=roles,
            permissions=frozenset(str(p) for p in claims.get("permissions") or []),
            location_access=(
                tuple(location_access) if isinstance(location_access, list) else None
            ),
            token=token,
        )


def auth_disabled() -> bool:
    return _truthy(os.getenv("AUTH_DISABLED"))
