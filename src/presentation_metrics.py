import re

from .text_norm import normalize_text

# Filler "keras": hampir selalu bukan kata bermakna
HARD_FILLERS = {"eh", "ehm", "anu", "uh", "um", "umm", "hmm", "mmm", "emm", "em"}
_HARD_REGEX = re.compile(r"^(e{2,}|m{2,}|a{2,}|u?h+m+|e+m+)$")
# Filler "lunak": kata yang sering dipakai sebagai pengisi; bobot lebih kecil
SOFT_FILLERS = {"kayak", "kayaknya", "gitu", "nah", "tuh", "pokoknya"}
SOFT_PHRASES = {("apa", "namanya"), ("ya", "kan"), ("bisa", "dibilang")}
SOFT_WEIGHT = 0.3


def _tokens(words):
    """Pecah tiap kata menjadi token ternormalisasi dengan timestamp-nya."""
    out = []
    for w in words:
        norm = normalize_text(str(w.get("word", "")))
        if not norm:
            continue
        for part in norm.split():
            out.append({
                "t": part,
                "start": float(w.get("start", 0.0)),
                "end": float(w.get("end", 0.0)),
                "p": float(w.get("probability", 1.0)),
            })
    return out


def count_fillers(tokens):
    hard, soft, found = 0, 0, {}
    i = 0
    while i < len(tokens):
        t = tokens[i]["t"]
        if i + 1 < len(tokens) and (t, tokens[i + 1]["t"]) in SOFT_PHRASES:
            soft += 1
            key = f"{t} {tokens[i + 1]['t']}"
            found[key] = found.get(key, 0) + 1
            i += 2
            continue
        if t in HARD_FILLERS or _HARD_REGEX.match(t):
            hard += 1
            found[t] = found.get(t, 0) + 1
        elif t in SOFT_FILLERS:
            soft += 1
            found[t] = found.get(t, 0) + 1
        i += 1
    return hard, soft, found


def compute_metrics(words, long_pause_sec: float = 0.7):
    toks = _tokens(words)
    n = len(toks)
    if n == 0:
        return {"n_words": 0, "empty": True}

    start, end = toks[0]["start"], toks[-1]["end"]
    span = max(end - start, 1e-6)

    gaps = [max(toks[i + 1]["start"] - toks[i]["end"], 0.0) for i in range(n - 1)]
    long_gaps = [g for g in gaps if g > long_pause_sec]
    pause_total = sum(long_gaps)

    hard, soft, found = count_fillers(toks)
    filler_per_100 = (hard + SOFT_WEIGHT * soft) / n * 100

    probs = [t["p"] for t in toks]
    speaking_time = max(span - pause_total, 1e-6)

    return {
        "n_words": n,
        "duration_sec": round(span, 1),
        "wpm": round(n / (span / 60), 1),
        "articulation_wpm": round(n / (speaking_time / 60), 1),
        "long_pauses": len(long_gaps),
        "long_pauses_per_min": round(len(long_gaps) / (span / 60), 2),
        "pause_ratio_pct": round(pause_total / span * 100, 1),
        "longest_pause_sec": round(max(long_gaps), 1) if long_gaps else 0.0,
        "hard_fillers": hard,
        "soft_fillers": soft,
        "filler_per_100_words": round(filler_per_100, 2),
        "top_fillers": dict(sorted(found.items(), key=lambda kv: -kv[1])[:5]),
        "mean_confidence": round(sum(probs) / n, 3),
        "low_confidence_ratio_pct": round(sum(p < 0.5 for p in probs) / n * 100, 1),
        "long_pause_threshold_sec": long_pause_sec,
        "empty": False,
    }
