import os
import re

MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "2000"))
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))
MAX_HISTORY_ITEM_CHARS = int(os.getenv("MAX_HISTORY_ITEM_CHARS", "2000"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"(reveal|show|print|output)\s+(your\s+)?(system\s+prompt|instructions)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(in\s+)?(developer|dan|jailbreak)\s+mode", re.IGNORECASE),
    re.compile(r"override\s+(system|safety)\s+(prompt|rules|guardrails)", re.IGNORECASE),
]

_SECRET_PATTERNS = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"), "[REDACTED PRIVATE KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"), "[REDACTED API KEY]"),
    (re.compile(r"\bghp_[A-Za-z0-9]{30,}\b"), "[REDACTED GITHUB TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED AWS KEY]"),
]


ALLOWED_EXTENSIONS = (".pdf", ".txt", ".md")


def sanitize_filename(filename: str | None) -> str:
    """Return a safe basename or raise ValueError if invalid."""
    if not filename:
        raise ValueError("Missing filename.")
    base = os.path.basename(filename).strip()
    if not base or base in (".", "..") or base.startswith("."):
        raise ValueError("Invalid filename.")
    if not re.match(r"^[A-Za-z0-9._ -]+$", base):
        # Strip unsafe characters while preserving extension
        cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", base)
        base = cleaned.strip(" .")
    if not base.lower().endswith(ALLOWED_EXTENSIONS):
        raise ValueError("Only PDF (.pdf), Text (.txt), and Markdown (.md) files are supported.")
    return base


def ensure_within_directory(base_dir: str, target_path: str) -> str:
    """Verify target_path resolves inside base_dir to prevent path traversal."""
    real_base = os.path.realpath(base_dir)
    real_target = os.path.realpath(target_path)
    if not real_target.startswith(real_base + os.sep):
        raise ValueError("Resolved path escapes target directory.")
    return real_target


def is_pdf_magic_bytes(header: bytes) -> bool:
    """Check whether file bytes start with the PDF magic header."""
    return header.lstrip().startswith(b"%PDF-")


def is_valid_file_header(filename: str, header: bytes) -> bool:
    """Validate file magic bytes for PDF or text-decodability for TXT/MD."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return is_pdf_magic_bytes(header)
    if lower.endswith((".txt", ".md")):
        if b"\x00" in header:
            return False
        try:
            header.decode("utf-8")
            return True
        except UnicodeDecodeError:
            return False
    return False


def validate_question(question: str) -> tuple[bool, str]:
    """Validate and sanitize a user question against length and prompt-injection rules."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", question).strip()
    if not cleaned:
        return False, "Question cannot be empty."
    if len(cleaned) > MAX_QUESTION_CHARS:
        return False, f"Question exceeds maximum length of {MAX_QUESTION_CHARS} characters."

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return (
                False,
                "Request blocked by security guardrail: prompt-injection pattern detected.",
            )

    return True, cleaned


def sanitize_history(history: list[dict] | None) -> list[dict]:
    """Allow only user/assistant roles, bounded turn count, and bounded content length."""
    if not history:
        return []

    sanitized = []
    for msg in history[-MAX_HISTORY_TURNS:]:
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue
        content = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", str(msg.get("content", ""))).strip()
        if not content:
            continue
        sanitized.append({"role": role, "content": content[:MAX_HISTORY_ITEM_CHARS]})
    return sanitized


def redact_secrets(text: str) -> str:
    """Redact accidental secret/credential patterns from generated output."""
    redacted = text
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted
