(function (root) {
  function normalize(text) {
    return (text || "").normalize("NFKC").toLowerCase()
      .replace(/['\u2019]/g, "").replace(/[-_]/g, " ")
      .replace(/[^\p{L}\p{N}\s]/gu, " ").replace(/\s+/g, " ").trim();
  }
  function words(text) { var n = normalize(text); return n ? n.split(" ") : []; }

  function align(ref, hyp) {
    var n = ref.length, m = hyp.length, i, j, D = [];
    for (i = 0; i <= n; i++) { D.push(new Int32Array(m + 1)); D[i][0] = i; }
    for (j = 0; j <= m; j++) D[0][j] = j;
    for (i = 1; i <= n; i++) for (j = 1; j <= m; j++) {
      var cost = ref[i - 1] === hyp[j - 1] ? 0 : 1;
      D[i][j] = Math.min(D[i - 1][j - 1] + cost, D[i - 1][j] + 1, D[i][j - 1] + 1);
    }
    var best = 0;                                   // biaya minimum; seri -> posisi naskah terjauh
    for (i = 0; i <= n; i++) if (D[i][m] <= D[best][m]) best = i;

    var ops = [], S = 0, Dl = 0, I = 0;
    i = best; j = m;
    while (i > 0 || j > 0) {
      if (i > 0 && j > 0 && D[i][j] === D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1)) {
        if (ref[i - 1] === hyp[j - 1]) ops.push({ t: "ok", ref: ref[i - 1], hyp: hyp[j - 1] });
        else { ops.push({ t: "sub", ref: ref[i - 1], hyp: hyp[j - 1] }); S++; }
        i--; j--;
      } else if (i > 0 && D[i][j] === D[i - 1][j] + 1) { ops.push({ t: "del", ref: ref[i - 1], hyp: null }); Dl++; i--; }
      else { ops.push({ t: "ins", ref: null, hyp: hyp[j - 1] }); I++; j--; }
    }
    ops.reverse();
    return { ops: ops, covered: best, S: S, D: Dl, I: I,
             wer: best ? (S + Dl + I) / best * 100 : null };
  }

  var api = { normalize: normalize, words: words, align: align };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Align = api;
})(typeof window !== "undefined" ? window : globalThis);
