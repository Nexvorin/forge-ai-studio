"""Sanitize diagnostic text. Never use this for saved prompts, weights or training data."""
import re

# Once a sensitive field starts, discard its complete tail. Quoted and multiline
# secrets may contain whitespace, commas, escaped delimiters or extra headers.
_PRIVATE = re.compile(
    r"(?i)(?:"
    r"""["']?\b(?:authorization|proxy-authorization|set-cookie|cookie|x-forge-token|x-api-key|"""
    r"(?:api|access|private|secret)[-_ ]?key|(?:auth|refresh|access|id|session)[-_ ]?token|"
    r"pass(?:word|wd|phrase)|secret|token|credential|пароль|токен|секрет|ключ +api)"
    r"""["']?\s{0,16}[:=]"""
    r"|\b(?:basic|bearer)\s+\S+"
    r"|-----BEGIN [A-Z0-9 ]{0,35}PRIVATE KEY-----"
    r"|\b(?:gh[pousr]_|github_pat_|hf_|sk-|xox[a-z]-|AKIA|ASIA)[\w-]{4,}"
    r"|\beyJ[\w-]{5,}\.[\w-]+\.[\w-]+"
    r"|(?:[a-z][a-z0-9+.-]{0,20}://|[a-z]:[\\/]|\\\\|/(?:home|users|mnt|var|tmp)/)"
    r"|[^\s<>@]{1,128}@[^\s<>@]{1,255}\.[^\s<>@]{2,64}"
    r"|[\x00-\x1f\x7f\u2028\u2029\u202a-\u202e\u2066-\u2069]"
    r")"
)


def diagnostic_text(text: str) -> str:
    """Bound regex work independently of the size of an external error message."""
    if not isinstance(text, str):
        return "[…]"
    if not text:
        return text
    match = _PRIVATE.search(text[:1280])
    if match:
        text = text[:match.start()] + "[…]"
    return text if len(text) <= 900 else text[:897] + "[…]"
