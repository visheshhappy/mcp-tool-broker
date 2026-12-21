import pytest

from mcp_broker.auth import AuthError, ForbiddenError, TokenVerifier, extract_token
from jwt_helpers import OTHER_PRIVATE_KEY, PUBLIC_KEY, make_token

verifier = TokenVerifier(PUBLIC_KEY)


def test_compressed_factigent_token_is_accepted():
    identity = verifier.verify(make_token(locationaccess=[{"location": "SITE01"}]))
    assert identity.user_id == "plant.manager"
    assert identity.roles == {"ROLE_USER"}
    assert identity.permissions == {"view_limits"}
    assert identity.location_access == ({"location": "SITE01"},)


def test_uncompressed_token_is_accepted_and_no_location_claim_means_none():
    identity = verifier.verify(make_token(compress=False))
    assert identity.user_id == "plant.manager"
    assert identity.location_access is None


@pytest.mark.parametrize(
    "token, message",
    [
        (make_token(expires_in=-120), "expired"),
        (make_token(key=OTHER_PRIVATE_KEY), "signature"),
        (make_token(issuer="http://evil.example"), "not issued by Factigent"),
        (make_token(sub=""), "names no user"),
        ("not.a.token", "malformed"),
    ],
)
def test_bad_tokens_are_rejected(token, message):
    with pytest.raises(AuthError, match=message):
        verifier.verify(token)


def test_role_outside_the_allowed_list_is_forbidden():
    with pytest.raises(ForbiddenError):
        verifier.verify(make_token(roles=("ROLE_GUEST",)))


def test_token_headers():
    assert extract_token("Bearer abc", None) == "abc"
    assert extract_token(None, "Bearer xyz") == "xyz"
    assert extract_token(None, None) is None
    with pytest.raises(AuthError):
        extract_token("Basic abc", None)
