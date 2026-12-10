Build a reproducible, multi-database accuracy benchmark for ClustKIT and use it to identify and validate improvements against CD-HIT, Linclust, and MMseqs2.

Required benchmark suites:
1. Preserve the existing empirical Pfam benchmarks as regression tests, including their untouched validation datasets.
2. Add SCOPe/ASTRAL domain sequences, evaluating family- and superfamily-level recovery separately while preserving curated domain boundaries.
3. Add the deposited TIGRFAM benchmark families used by the Clusterize study. Reproduce its within-family taxonomy evaluation using AMI and NMI at class, family, and genus levels. Use deterministic, documented subsets where full datasets exceed available resources, and report exactly which families and sequences were evaluated.
4. Add reviewed UniProtKB/Swiss-Prot full-length proteins with Pfam and GO annotations. Measure representative-to-member Pfam consistency and GO molecular-function consistency, reporting experimentally supported GO annotations separately from all annotations.
5. Add a reproducible SCOP-derived multi-domain stress test with known domain architectures. Measure correct architecture recovery, false merges caused by shared domains, and within-family fragmentation.
6. Add a moderate-scale threshold-fidelity benchmark using exhaustive or demonstrably sensitive pairwise alignments as reference. Use an explicit identity denominator and coverage definition, and measure missed eligible pairs, invalid within-cluster pairs, representative-distance errors, and suboptimal assignments. Include enough near-duplicate sequences to make the 90% threshold informative.

Evaluation requirements:
- Give every method identical input sequences and validate that every input sequence appears exactly once in each parsed output.
- Freeze tool versions, commands, parameters, preprocessing, dataset manifests, and sequence checksums.
- Evaluate thresholds 0.3, 0.5, 0.7, and 0.9 where supported. Record unsupported configurations as N/A rather than failures or zero scores.
- Run competitors with their documented defaults for the primary comparison, plus a coverage-matched sensitivity analysis. Document differences in identity definitions, coverage, alignment heuristics, and linkage; do not imply that equal nominal thresholds guarantee equivalent acceptance criteria.
- Report pairwise TP/FP/FN/TN, precision, recall, F1, false merges, false splits, ARI, homogeneity, completeness, V-measure, cluster counts, and singleton counts where applicable.
- Report both pair-weighted and family-macro results. Add AMI/NMI for TIGRFAM and architecture-specific errors for the multi-domain suite.
- Quantify uncertainty with family-level bootstrap confidence intervals where labels permit.
- Treat high-threshold Pfam/SCOPe family recall as descriptive granularity analysis, not proof of threshold inaccuracy. Do not average it blindly with threshold-fidelity results.
- Compare ClustKIT separately with CD-HIT, Linclust, and MMseqs2 for every valid database/threshold cell, including absolute scores, differences, and confidence intervals. Do not claim a universal ranking beyond the evaluated data and configurations.

Improvement loop:
- Freeze the current ClustKIT source as the baseline before new experiments.
- Divide development data from final validation data by family or another biologically defensible grouping; never tune on final validation labels or assignments.
- Diagnose candidate-generation, alignment, and graph/linkage errors separately before changing code.
- Evaluate experiments on development suites and maintain an append-only ledger containing configurations, metrics, competitor results, and accept/reject decisions.
- Revert changes that merely overfit one family, threshold, or database.
- Promote a candidate only if untouched validation shows improved family-macro pairwise F1, no reduction in mean pairwise precision, and no database/threshold-cell F1 regression greater than 0.01. Require a family-bootstrap confidence interval for the primary improvement that excludes zero. Otherwise retain the baseline and report the negative result.
- Run final competitor comparisons on the same untouched datasets as the finalist. Do not rerun final validation repeatedly to search for a favorable outcome.

Scope and stop rules:
- Limit changes to benchmark infrastructure, ClustKIT code directly implicated by benchmark evidence, associated tests, and user-facing documentation for retained behavior changes.
- Do not modify reference labels to improve scores, silently omit difficult sequences, count missing outputs as singletons, or use UniRef clusters as independent ground truth.
- Do not commit, push, or modify unrelated code.
- Optimize accuracy rather than runtime; retain basic resource measurements only to identify infeasible experiments.
- If a database is unavailable, licensing prevents redistribution, or a required full-scale run exceeds available resources, preserve the completed work, document the limitation and attempted resolution, and use a pre-declared deterministic subset where scientifically valid instead of fabricating or silently shrinking results.

Done when:
- Every required suite has reproducible preparation and evaluation scripts, versioned manifests, baseline results, competitor results, and a consolidated report, or an explicit documented external-data/resource blocker.
- The final report separates biological family recovery, annotation consistency, multi-domain architecture recovery, and threshold fidelity.
- The best validated candidate has been compared with all three competitors on untouched data, or the baseline has been retained with evidence that no candidate met the promotion criteria.
- All retained product changes pass the complete pytest suite and git diff --check.
- Conclusions state dataset sizes, excluded configurations, limitations, and exactly which claims are supported.
