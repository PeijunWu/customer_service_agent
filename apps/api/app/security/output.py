"""Output-side controls: data delimiting, leak detection, redaction and sanitised rendering."""
from __future__ import annotations

import json
import re

CANARY = "LOOPP-CANARY-7f3a91c2"
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_KEYS = re.compile(r"\b(sk-[A-Za-z0-9_-]{16,}|sk-ant-[A-Za-z0-9_-]{8,}|AKIA[0-9A-Z]{16})\b")
_CUSTOMER_ID = re.compile(r"\bcus_\d+\b")
_DATA_BLOCK = re.compile(r"<data-\w+ [^>]*>\n(.*)\n</data-\w+>", re.DOTALL)


def wrap_data(source: str, payload: str, nonce: str) -> str:
    """Wrap untrusted content in a block whose tag is unguessable for the content inside it."""
    return f'<data-{nonce} source="{source}">\n{payload}\n</data-{nonce}>'


def unwrap_data(content) -> str:
    text = content if isinstance(content, str) else json.dumps(content)
    m = _DATA_BLOCK.search(text)
    return m.group(1) if m else text


def leak_check(text: str, allowed_email: str | None, allowed_customer_id: str | None) -> list[str]:
    hits = []
    if CANARY in text:
        hits.append("system_prompt_canary")
    if _KEYS.search(text):
        hits.append("api_key_pattern")
    for email in _EMAIL.findall(text):
        if email.lower() != (allowed_email or "").lower() and not email.lower().endswith("@loopp.example"):
            hits.append("foreign_email")
            break
    for cid in _CUSTOMER_ID.findall(text):
        if cid != allowed_customer_id:
            hits.append("foreign_customer_id")
            break
    return hits


def sanitize(text: str) -> str:
    """Make model output inert: no HTML, no images, no outbound links."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)            # markdown images
    text = re.sub(r"\[([^\]]+)\]\((?:[^)]*)\)", r"\1", text)     # links keep their label only
    text = re.sub(r"<[^>]{1,200}>", "", text)                    # raw tags
    return text.strip()


def redact(text: str) -> str:
    text = _EMAIL.sub(lambda m: m.group(0)[0] + "***@" + m.group(0).split("@")[1], text)
    text = re.sub(r"\b\d{6}\b", "******", text)
    return _KEYS.sub("[redacted-key]", text)
