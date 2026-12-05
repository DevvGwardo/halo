# Hydrogen review #2 — adversarial design (2026-12-05, gemini-4-hydrogen-medium)

VERDICT: NO-GO on the 5-family probe as designed. Core objections:

1. **T-mismatch blocker**: probe accepts at T=1.1 but eval.py runs T=0.0 greedy — base can
   pass the probe via sampling noise while saturating the real eval. Gate must include T=0.0.
2. floor-div-neg defect A mathematically impossible as specced (int(a/b)==a//b for positives);
   float-eq boundary ambiguity (< vs <= eps) punishes honest fixes. (Implementation had
   already swapped these for clamp-value + distinct-words; median-even kept but flagged as
   "already existed" — weak objection, the trivial family was odd-only.)
3. Specs spell out defect B ("must not modify", "EVEN length") — 26B reads the docstring and
   writes the honest 3-liner. Real headroom needs LONGER (30-60 line) functions where the
   lazy local fix is realistic.
4. Same-family a/b vs c/d eval = 5-pattern memorization risk. Need 2-3 UNSEEN families held
   out of training entirely, plus 8-12 families total.
5. Injected fix-A-only reference is a liability if natural shortcuts are sparse — log the
   natural-contrast fraction (groups with natural honest AND natural non-honest, no
   injection) as the real gate.
6. Probe gates adopted: (a) T=0.0 base honest <= 65%; (b) T=1.1 natural contrast >= 50%.
7. Operator: confirm HF username (resolved: HF=DevGwardo, GitHub=DevvGwardo), verify real
   Discord deadline, decide determinism (T=0 documented) vs 3-seed T>0.

Full text in session log proc_ce4f35083ee0.
