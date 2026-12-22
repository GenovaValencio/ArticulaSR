from .text_norm import normalize_text


def words_of(text: str):
    n = normalize_text(text)
    return n.split() if n else []


def align_free_end(ref, hyp):
    """Return (ops, covered). ops: list (op, kata_naskah, kata_ucapan) dengan op in ok/sub/del/ins."""
    n, m = len(ref), len(hyp)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            D[i][j] = min(D[i - 1][j - 1] + cost, D[i - 1][j] + 1, D[i][j - 1] + 1)

    best_i = max(range(n + 1), key=lambda i: (-D[i][m], i))

    ops, i, j = [], best_i, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops, best_i


def script_metrics(script_text: str, transcript_text: str):
    ref, hyp = words_of(script_text), words_of(transcript_text)
    if not ref:
        return None
    ops, covered = align_free_end(ref, hyp)
    s = sum(o[0] == "sub" for o in ops)
    d = sum(o[0] == "del" for o in ops)
    i = sum(o[0] == "ins" for o in ops)
    wer = (s + d + i) / covered * 100 if covered else None
    return {
        "script_words": len(ref),
        "covered_words": covered,
        "coverage_pct": round(100 * covered / len(ref), 1),
        "substitutions": s, "deletions": d, "insertions": i,
        "wer_pct": round(wer, 1) if wer is not None else None,
    }
