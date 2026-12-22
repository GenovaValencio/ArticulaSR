import re
import unicodedata

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_text(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = t.replace("'", "").replace("\u2019", "")   # apostrof dihapus tanpa spasi
    t = t.replace("-", " ").replace("_", " ")      # "anak-anak" -> "anak anak"
    t = _PUNCT.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()
