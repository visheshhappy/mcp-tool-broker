"""Sign test tokens the way the Factigent auth service does (jjwt, RS256,
DEFLATE-compressed payload), with a key pair made for the tests."""

import json
import time
import zlib

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

PRIVATE_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PUBLIC_KEY = PRIVATE_KEY.public_key()
OTHER_PRIVATE_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def make_token(
    sub="plant.manager",
    roles=("ROLE_USER",),
    expires_in=3600,
    issuer="http://factigent.com",
    compress=True,
    key=PRIVATE_KEY,
    **extra,
):
    now = int(time.time())
    claims = {
        "iss": issuer,
        "sub": sub,
        "roles": [{"authority": role} for role in roles],
        "permissions": ["view_limits"],
        "name": "Plant Manager",
        "email": "manager@example.com",
        "iat": now,
        "exp": now + expires_in,
        **extra,
    }
    payload = json.dumps(claims).encode()
    headers = {"typ": "JWT"}
    if compress:
        payload = zlib.compress(payload)
        headers["zip"] = "DEF"
    return jwt.PyJWS().encode(payload, key, algorithm="RS256", headers=headers)
