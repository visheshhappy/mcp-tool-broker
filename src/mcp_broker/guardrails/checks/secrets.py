"""
Passwords, API keys and tokens. The key formats come from Yelp's
detect-secrets, which works offline; the patterns below cover what people type
in a chat.
"""

import importlib
import inspect
import pkgutil
import re

from detect_secrets import plugins
from detect_secrets.plugins.base import RegexBasedDetector

from mcp_broker.guardrails.base import Check, Finding, Stage, register
from mcp_broker.settings import Settings

MASK = "[secret removed]"

# Not secrets, or so loose that ordinary words and ids match.
IGNORED_DETECTORS = {"IPPublicDetector", "ArtifactoryDetector"}

PATTERNS = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)", re.DOTALL),
    # Login tokens (JWT).
    re.compile(r"\beyJ[\w-]{8,}\.[\w-]{8,}(?:\.[\w-]*)?"),
    # OpenAI, Anthropic and similar keys.
    re.compile(r"\b[sr]k-[\w-]{16,}"),
    re.compile(r"\bbearer\s+[\w.~+/-]{16,}=*", re.IGNORECASE),
    # password=..., "api key: ..."
    re.compile(
        r"\b(?:password|passwd|pwd|passcode|secret|token|(?:api|access|secret|private)[ _-]?key)"
        r"[\"']?\s*[:=]\s*[\"']?[^\s\"',;]{4,}",
        re.IGNORECASE,
    ),
    # "my password is hunter2": needs a digit or symbol, so that "the
    # password is wrong" passes.
    re.compile(
        r"\b(?:password|passcode|(?:api|access|secret)[ _-]?key)\s+is\s+"
        r"(?=\S*[\d!@#$%^&*])[^\s,;]{4,}",
        re.IGNORECASE,
    ),
)


def _detectors() -> list[RegexBasedDetector]:
    found = []
    for module_info in pkgutil.iter_modules(plugins.__path__):
        module = importlib.import_module(f"{plugins.__name__}.{module_info.name}")
        for name, item in vars(module).items():
            if (
                inspect.isclass(item)
                and issubclass(item, RegexBasedDetector)
                and item.__module__ == module.__name__
                and not inspect.isabstract(item)
                and name not in IGNORED_DETECTORS
            ):
                found.append(item())
    return found


@register
class Secrets(Check):
    name = "secrets"
    stages = frozenset({"input", "tool_result", "output"})

    def __init__(self, settings: Settings) -> None:
        self.detectors = _detectors()

    def run(self, text: str, stage: Stage) -> Finding | None:
        clean = text
        for pattern in PATTERNS:
            clean = pattern.sub(MASK, clean)
        for detector in self.detectors:
            for secret in set(detector.analyze_string(clean)):
                if secret:
                    clean = clean.replace(secret, MASK)
        if clean == text:
            return None
        if stage == "input":
            return Finding(
                message=(
                    "Your question seems to contain a password, key or token. "
                    "Please remove it and ask again."
                )
            )
        return Finding(clean_text=clean)
