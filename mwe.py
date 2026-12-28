"""
Minimal working example: minimal repairs and degrees of responsibility.
======================================================================

Runs in seconds with the Python standard library only (no GPU, no models).

A toy agent reads one value through two channels, an image and a table, at
each step of a short episode. Faults corrupt channels; restoring a channel
gives back its reference reading. For each failure the script enumerates every
restoration set of the corrupted sites, then reports

  * the minimal decisive family D* (all minimal repairs),
  * whether the corrupted set F is identifiable (D* == {F}),
  * the degree of responsibility of each corrupted site, 1 / min |R| over the
    minimal repairs R that contain it (0 if it is in none),
  * what the size-ordered search (Coupled) returns.

Three fusion rules reproduce the regimes discussed in the accompanying code:

  substitutable   correct if at least one channel is clean  -> D* = {{img},{tab}}
  dominant        wrong if either channel is corrupted      -> D* = {{img,tab}}
  image_first     follows the image when the channels conflict -> D* = {{img}}

Usage
  python mwe.py
"""
import itertools

TRUE, WRONG = 42, 17


def read(rule, img_ok, tab_ok):
    """The value the toy agent reports at one step."""
    if rule == "substitutable":
        return TRUE if (img_ok or tab_ok) else WRONG
    if rule == "dominant":
        return TRUE if (img_ok and tab_ok) else WRONG
    if rule == "image_first":
        return TRUE if img_ok else WRONG
    raise ValueError(rule)


def run(rule, steps, corrupted, restored):
    """Success iff every step reads the true value. Sites are (step, channel)."""
    for t in range(steps):
        img_ok = (t, "img") not in corrupted or (t, "img") in restored
        tab_ok = (t, "tab") not in corrupted or (t, "tab") in restored
        if read(rule, img_ok, tab_ok) != TRUE:
            return False
    return True


def subsets(F):
    F = sorted(F)
    for r in range(1, len(F) + 1):
        for c in itertools.combinations(F, r):
            yield frozenset(c)


def analyse(rule, steps, corrupted):
    F = frozenset(corrupted)
    assert not run(rule, steps, F, frozenset()), "the faults must cause a failure"
    decisive = [S for S in subsets(F) if run(rule, steps, F, S)]
    dstar = [S for S in decisive if not any(Q < S for Q in decisive)]
    resp = {x: (1.0 / min(len(R) for R in dstar if x in R)
                if any(x in R for R in dstar) else 0.0) for x in sorted(F)}
    coupled, rollouts = [], 0
    for r in range(1, len(F) + 1):
        level = [S for S in subsets(F) if len(S) == r]
        rollouts += len(level)
        coupled = [S for S in level if S in decisive]
        if coupled:
            break
    fmt = lambda S: "{" + ", ".join("%s@%d" % (c, t + 1) for t, c in sorted(S)) + "}"
    print("rule=%-13s F=%s" % (rule, fmt(F)))
    print("  minimal repairs D*  :", ", ".join(fmt(S) for S in dstar))
    print("  F identifiable      :", dstar == [F])
    print("  responsibility      :", ", ".join("%s@%d=%.2f" % (c, t + 1, v)
                                              for (t, c), v in resp.items()))
    print("  Coupled returns     :", ", ".join(fmt(S) for S in coupled),
          "(%d of %d rollouts)" % (rollouts, 2 ** len(F) - 1))
    print()


if __name__ == "__main__":
    both = {(0, "img"), (0, "tab")}
    for rule in ("substitutable", "dominant", "image_first"):
        analyse(rule, steps=1, corrupted=both)
    # two faulted steps of a three-step episode: repairs must cover both steps
    analyse("substitutable", steps=3,
            corrupted={(0, "img"), (0, "tab"), (2, "img"), (2, "tab")})
