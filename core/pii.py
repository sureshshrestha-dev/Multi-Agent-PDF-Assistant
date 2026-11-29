
import os
import re

REDACTED_EMAIL = "[REDACTED_EMAIL]"
REDACTED_PHONE = "[REDACTED_PHONE]"

EMAIL_PATTERN = re.compile(
    r"(?:mailto:)?(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    re.IGNORECASE,
)

# Optional country code and area code, shared by both phone patterns.
COUNTRY_AND_AREA_CODE = r"(?:\+\d{1,3}[ \t().\-]*)?(?:\(\d{1,4}\)[ \t.\-]*)?"

PHONE_WITH_LABEL_PATTERN = re.compile(
    r"(?P<label>\b(?:(?:tele)?phone|tel|mobile|mob|cell|whatsapp|fax"
    r"|contact(?:\s+(?:no\.?|number))?|ph\.?)[ \t]*[:#\-]?[ \t]*(?:tel:)?)"
    r"(?P<number>" + COUNTRY_AND_AREA_CODE + r"\d[\d \t().\-]{4,20}\d)",
    re.IGNORECASE,
)
PHONE_WITHOUT_LABEL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9/$€£₹#._=-])(?:tel:)?"
    + COUNTRY_AND_AREA_CODE
    + r"\d[\d \t().\-]{7,18}\d(?![A-Za-z0-9./_-])",
    re.IGNORECASE,
)

# Things that look like phone numbers but aren't: dates, year ranges, IPv4 addresses.
DATE_YEAR_RANGE_OR_IP_PATTERN = re.compile(
    r"^(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{4}"
    r"|(?:19|20)\d{2}[ \t]*[-–][ \t]*(?:19|20)\d{2}"
    r"|\d{1,3}(?:\.\d{1,3}){3})$"
)
DOUBLE_SPACE_PATTERN = re.compile(r"[ \t]{2,}")


def should_mask_pii() -> bool:
    """True unless MASK_PII_ON_EMBED is explicitly disabled."""
    value = os.getenv("MASK_PII_ON_EMBED", "true").strip().lower()
    return value not in {"0", "false", "no", "off"}


def looks_like_phone_number(text: str, has_label: bool) -> bool:
    text = text.strip()
    if text.lower().startswith("tel:"):
        text, has_label = text[4:].strip(), True
    if DOUBLE_SPACE_PATTERN.search(text) or DATE_YEAR_RANGE_OR_IP_PATTERN.match(text):
        return False

    digit_count = sum(c.isdigit() for c in text)
    if has_label:
        return 7 <= digit_count <= 15
    if text.startswith("+"):
        return 8 <= digit_count <= 15
    if ("(" in text and ")" in text) or any(sep in text for sep in "-. \t"):
        return 10 <= digit_count <= 15
    return digit_count == 10 and not text.startswith("0000")


def mask_pii(text: str) -> str:
    """Redact email addresses and phone/contact numbers."""
    if not text:
        return text

    text = EMAIL_PATTERN.sub(REDACTED_EMAIL, text)
    text = PHONE_WITH_LABEL_PATTERN.sub(
        lambda m: m["label"] + REDACTED_PHONE
        if looks_like_phone_number(m["number"], has_label=True)
        else m[0],
        text,
    )
    return PHONE_WITHOUT_LABEL_PATTERN.sub(
        lambda m: REDACTED_PHONE
        if looks_like_phone_number(m[0], has_label=False)
        else m[0],
        text,
    )