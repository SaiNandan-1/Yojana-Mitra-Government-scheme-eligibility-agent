"""Input sanitisation and safe rendering helpers."""

from __future__ import annotations

import re
import unicodedata


class InputError(ValueError):
    """User input failed validation. The message is safe to show."""


def sanitize_user_message(text: str | None, max_chars: int) -> str:
    """Normalise, strip control/format characters (incl. zero-width and bidi overrides), enforce length."""
    if text is None:
        raise InputError("Please type a message.")
    text = unicodedata.normalize("NFC", text)
    text = "".join(ch for ch in text if ch in "\n\t" or not unicodedata.category(ch).startswith("C")).strip()
    if not text:
        raise InputError("Please type a message.")
    if len(text) > max_chars:
        raise InputError(f"Please keep your message under {max_chars} characters.")
    return text


_LINK = re.compile(r"!?\[([^\]]*)\]\(([^)]*)\)")


def safe_markdown(text: str) -> str:
    """Render model text as Markdown without links, images or raw HTML.

    Bold, lists and headings stay, so answers remain readable. Links are reduced to
    their label so a manipulated answer can't send the user to a phishing page.
    """
    text = _LINK.sub(lambda m: m.group(1), text or "")
    text = text.replace("<", "&lt;").replace(">", "&gt;")
    # Bare URLs are fine to show as text but must not auto-link to javascript: etc.
    return re.sub(r"(?i)\b(javascript|data|vbscript):", r"\1&#58;", text)
