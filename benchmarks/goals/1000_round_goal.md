# ClustKIT iterative improvement goal

Iteratively improve ClustKIT beyond the current adaptive-clustering implementation, using reproducible experiments and explicit score comparisons against CD-HIT, Linclust, and MMseqs2.

## Baseline and datasets

- Freeze the current implementation as the new baseline. Preserve its source, configuration, benchmark outputs, and competitor results.
- Treat all previously used datasets, including the former held-out Pfam set, as development data because they have already influenced algorithm choices.
- Acquire at least two additional biologically diverse empirical protein-family datasets and designate them as untouched final validation datasets. Record source metadata and checksums and do not inspect their clustering scores until final validation.
- Evaluate identity thresholds 0.3, 0.5, 0.7, and 0.9. Keep dataset preparation deterministic and do not alter labels to improve scores.

## Experiment loop

- For each experiment, state a concrete hypothesis, identify the expected error mechanism, make the smallest reasonable implementation change, and run the relevant correctness tests before benchmarking.
- Benchmark the candidate and current baseline on development data. Compare both against CD-HIT, Linclust, and MMseqs2 under equivalent parameters and identity definitions. Cached competitor results are valid when the dataset and relevant parameters are unchanged; otherwise rerun the affected competitor.
- For every experiment, record ClustKIT and competitor pairwise TP, FP, FN, precision, recall, F1, ARI, homogeneity, completeness, cluster count, singleton count, false-merge pairs, and false-split pairs.
- Include default-workflow and coverage-matched competitor comparisons where applicable. Record unsupported configurations explicitly rather than omitting or substituting them.
- Maintain a machine-readable experiment ledger containing the round identifier, hypothesis, changed files, parameters, metrics, competitor scores, and the decision to retain, revert, or revise the candidate.
- Retain a change only when it improves the intended mechanism without causing unacceptable regressions. Revert benchmark-specific overfitting and unrelated changes immediately.
- Explore diverse algorithm families: candidate generation, sketching, alignment scoring and normalization, coverage modeling, graph construction and pruning, community detection, representative selection, and ensembles. Do not repeatedly sweep the same parameter without a new hypothesis.

## Success criteria

- On the untouched final datasets, improve macro-average pairwise F1 across all four thresholds by at least 0.02 absolute over the frozen current ClustKIT, with a family- or dataset-level bootstrap confidence interval supporting a positive improvement.
- Do not reduce aggregate pairwise precision by more than 0.005 absolute.
- Do not reduce mean pairwise F1 or ARI at any individual threshold by more than 0.01 absolute.
- At thresholds 0.3, 0.5, and 0.7, final ClustKIT pairwise F1 must match or exceed each of CD-HIT, Linclust, and MMseqs2 on the final datasets. Report all metrics and rankings without claiming superiority in metrics it does not win.
- All existing and new correctness tests must pass. Every output must contain exactly one assignment for every input sequence.
- Peak memory must remain within 2× baseline. Runtime must remain within 2× baseline unless a larger cost is explicitly justified by a held-out accuracy improvement and reported as a tradeoff.

## Boundaries

- Limit modifications to ClustKIT source, tests, benchmark tooling, and directly affected documentation.
- Do not commit, push, make unrelated fixes, or use final validation scores for parameter selection.
- Preserve the best verified implementation and reproducible commands, configurations, dataset sources, tool versions, and results.

## Completion and stopping

- Finish successfully only after the final candidate satisfies every success criterion on the untouched datasets and the complete competitor comparison is reported.
- If experiments expose a correctness problem, stop optimization and fix or revert that problem before continuing.
- If external data or tools become unavailable, preserve completed work and report the exact blocker rather than manufacturing a pass.
- If the turn budget is exhausted before success, stop with the best verified candidate, complete development and competitor scores, rejected hypotheses, and the remaining validation gap. Do not describe it as meeting the goal.
