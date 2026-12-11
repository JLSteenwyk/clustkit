| Dataset | Validation size | Selection and caveat |
|---|---:|---|
| Pfam G | 2,429 sequences | Existing held-out seed-family set; high thresholds are near-singleton regimes |
| Pfam H | 1,776 sequences | Existing held-out seed-family set; 76% of members are shorter than 150 residues |
| SCOPe/ASTRAL | 13,265 domains | Stable 2.08 ASTRAL <95% SEQRES subset; disjoint superfamilies; at most 200 per family |
| TIGRFAM | 80,000 sequences | 40 hash-selected families, 2,000 per family; taxonomy is a proxy within homologous families |
| Multi-domain | 1,800 constructs | 90 architectures and 20 replicates; controlled two-domain concatenations |
| Swiss-Prot | 4,811 proteins | 757 complete Pfam architectures; at most 20 per architecture |
| Threshold fidelity | 180 sequences | 60 empirical backbones plus controlled 92%/85% substitution variants; 16,110 exhaustive pairs |

**Round-3 baseline and candidate.** The baseline is the round-2 candidate (commit b184041, frozen in `benchmarks/multidb/baseline_round3`); its validation outputs are reused unchanged (`*_baseline` directories link to `final_validation_round2/*_candidate`). Competitor outputs (CD-HIT 4.8.1, MMseqs2 6e3c640) are reused from round 1 because inputs, tool versions, and parameters are unchanged. CD-HIT 0.3 is N/A.

**What changed in the candidate.** Pairs whose shorter sequence is under 60 residues must now also score at least 20 bits (BLOSUM62 11/1 Karlin-Altschul statistics); on exhaustive SCOPe development alignments this removes 145 of 364 remaining cross-superfamily edges at 0.3 while costing 57 same-superfamily edges, and it changes Pfam dev2 macro F1 by -0.001. Identity over alignment columns (BLAST/MMseqs2 convention) is offered as `--identity-mode alignment`. Candidate generation, coverage defaults (0.8 below 0.5, 0.7 at and above) and clustering are unchanged from round 2.

**A rejected candidate.** Alignment-column identity as the default (with 0.8 coverage at 0.9 and above) was chosen on development data, where it raised Pfam dev2 macro F1 at 0.5 from 0.220 to 0.277 and improved SCOPe at 0.3-0.7, but the first round-3 validation pass showed macro-F1 losses of 0.019 and 0.028 on Pfam G at 0.3 and 0.5 and 0.022 on Pfam H at 0.5 (while Pfam H pairwise F1 rose at 0.5 and 0.7): gapped within-family alignments have lower column identity than shorter-length identity, and Pfam dev2 under-represents them. Those outputs are preserved in `*_candidate_colid` directories and are not used in the tables; the default reverted to the shorter-length denominator before the remaining suites were run.

**Validation reuse.** The validation splits have now been scored in rounds 1, 2 and 3, the round-3 column-identity pass was a fourth look at six suites, and the rejected Leiden-refinement pass was a fifth look at Pfam G, Pfam H, multi-domain and threshold fidelity; they were never used for parameter selection, but they are no longer untouched, and the decision to revert that default was triggered by validation evidence.

**Semantics.** Identity remains identical residues over the shorter sequence (CD-HIT convention); the coverage rule and the bit floor make acceptance closer to MMseqs2's default than CD-HIT's. Equal nominal thresholds still do not guarantee identical identity or linkage semantics across tools: ClustKIT links components transitively, CD-HIT and MMseqs2 build star clusters around representatives. Family labels at high identity describe biological granularity, not threshold correctness; the threshold-fidelity suite (substitution-only variants, for which both denominators coincide) is reported separately.

**TIGRFAM.** Round-3 ClustKIT outputs on all 40 validation families are byte-identical to round 2 at every threshold (the bit floor removed no edge that altered any TIGRFAM clustering), so the round-2 pattern persists unchanged: ClustKIT exceeds all competitors at 0.9 on every rank and at 0.7 on class, but at 0.5 (all ranks) and 0.7 (genus) its connected components form fewer, larger clusters per family than CD-HIT and MMseqs2 star clusters, which lowers agreement with fine taxonomic ranks. Leiden refinement inside components larger than 100 members (`--cluster-method refined`) raised development TIGRFAM family-rank AMI at 0.5 by 0.24 but cost 0.10-0.15 macro F1 on the held-out Pfam G and H sets at 0.5, whose seed families legitimately form components that large; it is kept as an option and is not the default.

Results support claims only for these empirical and controlled datasets and configurations, not a universal accuracy ranking.
