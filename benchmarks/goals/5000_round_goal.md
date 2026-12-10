# ClustKIT precision and recall discovery goal

Improve the current best validated ClustKIT configuration, including adaptive clustering and opt-in borderline refinement, through reproducible iterative experiments. Compare every experiment with CD-HIT, Linclust, and MMseqs2.

## Baseline and validation

- Freeze the current implementation and the best validated configuration as the new baseline.
- Treat every previously scored dataset, including A-F, as development data.
- Prepare at least two new biologically diverse, disjoint empirical protein-family datasets as untouched final validation data. Record sources, parameters, and checksums; do not inspect their clustering scores until final validation.
- Benchmark thresholds 0.3, 0.5, 0.7, and 0.9.

## Experiment loop

- State a hypothesis and target error mechanism for each round.
- Make the smallest reasonable change and run relevant correctness tests before benchmarking.
- Record ClustKIT and competitor TP, FP, FN, TN, precision, recall, F1, ARI, homogeneity, completeness, cluster count, singleton count, false merges, and false splits.
- Reuse competitor scores only when the dataset and relevant parameters are unchanged. Include coverage-matched comparisons when needed.
- Append each round to a machine-readable ledger with its hypothesis, parameters, changed files, scores, and retain/revert decision.
- Retain only changes that improve their intended mechanism without unacceptable regressions. Revert failed or benchmark-specific changes.
- Explore diverse mechanisms rather than repeatedly sweeping one parameter without a new hypothesis.

## Success criteria

- On untouched final data, increase macro-average pairwise F1 across all thresholds by at least 0.02 absolute over the frozen best baseline.
- Increase aggregate pairwise recall by at least 0.01 absolute and do not reduce aggregate pairwise precision by more than 0.005 absolute.
- Provide a family- or dataset-level bootstrap confidence interval supporting the improvement.
- Do not reduce mean F1 or ARI at any threshold by more than 0.01 absolute.
- Match or exceed every competitor's mean pairwise F1 at thresholds 0.3, 0.5, and 0.7, and report all rankings without unsupported superiority claims.
- Pass all existing and new tests and account for every input sequence.
- Keep peak memory within 2x baseline. Keep runtime within 2x baseline unless a larger cost is explicitly justified by final accuracy gains.

## Boundaries and stopping

- Modify only ClustKIT source, tests, benchmark tooling, and directly affected documentation.
- Do not commit, push, make unrelated fixes, or tune on final validation scores.
- Stop successfully only after every criterion passes on untouched data and the finalist is reproducible.
- If the budget expires first, report the best verified candidate, competitor comparisons, rejected hypotheses, and remaining validation gap without claiming success.
- Preserve completed work and report exact external blockers rather than manufacturing a pass.
