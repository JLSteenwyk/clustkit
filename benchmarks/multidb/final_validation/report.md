# ClustKIT multi-database accuracy report

All comparisons use identical input sequences and complete-assignment validation.
Scores are limited to the documented datasets and configurations; they are not a universal ranking.

## Biological family recovery

### Pfam G

| Threshold | Method | Precision | Recall | F1 | Macro F1 | ARI | Δ macro F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.3 | clustkit | 0.9883 | 0.8874 | 0.9352 | 0.9174 | 0.9288 | 0.0000 |
| 0.3 | linclust | 1.0000 | 0.0474 | 0.0905 | 0.1603 | 0.0827 | — |
| 0.3 | mmseqs2 | 1.0000 | 0.4889 | 0.6568 | 0.6987 | 0.6342 | — |
| 0.5 | clustkit | 1.0000 | 0.3687 | 0.5387 | 0.4714 | 0.5142 | 0.0000 |
| 0.5 | cd-hit | 1.0000 | 0.0659 | 0.1236 | 0.2119 | 0.1133 | — |
| 0.5 | linclust | 1.0000 | 0.0345 | 0.0666 | 0.1369 | 0.0607 | — |
| 0.5 | mmseqs2 | 1.0000 | 0.1280 | 0.2270 | 0.2755 | 0.2101 | — |
| 0.7 | clustkit | 1.0000 | 0.0365 | 0.0704 | 0.1223 | 0.0642 | 0.0000 |
| 0.7 | cd-hit | 1.0000 | 0.0052 | 0.0103 | 0.0540 | 0.0093 | — |
| 0.7 | linclust | 1.0000 | 0.0053 | 0.0105 | 0.0469 | 0.0095 | — |
| 0.7 | mmseqs2 | 1.0000 | 0.0091 | 0.0180 | 0.0948 | 0.0163 | — |
| 0.9 | clustkit | 1.0000 | 2.17e-05 | 4.33e-05 | 3.67e-05 | 3.93e-05 | 2.94e-05 |
| 0.9 | cd-hit | 1.0000 | 2.17e-05 | 4.33e-05 | 3.67e-05 | 3.93e-05 | — |
| 0.9 | linclust | 1.0000 | 7.22e-05 | 0.0001 | 0.0002 | 0.0001 | — |
| 0.9 | mmseqs2 | 1.0000 | 1.81e-05 | 3.61e-05 | 2.94e-05 | 3.27e-05 | — |

### Pfam H

| Threshold | Method | Precision | Recall | F1 | Macro F1 | ARI | Δ macro F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.3 | clustkit | 1.0000 | 0.7333 | 0.8461 | 0.8012 | 0.8294 | 0.0000 |
| 0.3 | linclust | 1.0000 | 0.0734 | 0.1368 | 0.1569 | 0.1229 | — |
| 0.3 | mmseqs2 | 1.0000 | 0.4923 | 0.6598 | 0.5507 | 0.6316 | — |
| 0.5 | clustkit | 1.0000 | 0.4936 | 0.6610 | 0.4274 | 0.6329 | 0.0000 |
| 0.5 | cd-hit | 1.0000 | 0.1038 | 0.1881 | 0.1663 | 0.1700 | — |
| 0.5 | linclust | 1.0000 | 0.0433 | 0.0831 | 0.1055 | 0.0742 | — |
| 0.5 | mmseqs2 | 1.0000 | 0.1976 | 0.3300 | 0.2422 | 0.3034 | — |
| 0.7 | clustkit | 1.0000 | 0.1041 | 0.1886 | 0.0960 | 0.1705 | 0.0000 |
| 0.7 | cd-hit | 1.0000 | 0.0076 | 0.0152 | 0.0326 | 0.0134 | — |
| 0.7 | linclust | 1.0000 | 0.0093 | 0.0185 | 0.0220 | 0.0164 | — |
| 0.7 | mmseqs2 | 1.0000 | 0.0178 | 0.0350 | 0.0369 | 0.0311 | — |
| 0.9 | clustkit | 1.0000 | 1.65e-05 | 3.29e-05 | 0.0011 | 2.91e-05 | 0.0011 |
| 0.9 | cd-hit | 1.0000 | 1.10e-05 | 2.19e-05 | 2.68e-05 | 1.94e-05 | — |
| 0.9 | linclust | 1.0000 | 6.03e-05 | 0.0001 | 5.28e-05 | 0.0001 | — |
| 0.9 | mmseqs2 | 1.0000 | 1.10e-05 | 2.19e-05 | 2.68e-05 | 1.94e-05 | — |

### SCOPe family

| Threshold | Method | Precision | Recall | F1 | Macro F1 | ARI | Δ macro F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.3 | clustkit | 0.1400 | 0.3607 | 0.2017 | 0.1698 | 0.1984 | -0.0016 |
| 0.3 | linclust | 0.7358 | 0.0372 | 0.0708 | 0.1518 | 0.0706 | — |
| 0.3 | mmseqs2 | 0.6105 | 0.1534 | 0.2452 | 0.2403 | 0.2443 | — |
| 0.5 | clustkit | 0.6669 | 0.0675 | 0.1226 | 0.1444 | 0.1221 | 0.0000 |
| 0.5 | cd-hit | 0.7643 | 0.0523 | 0.0980 | 0.1860 | 0.0976 | — |
| 0.5 | linclust | 0.7616 | 0.0337 | 0.0646 | 0.1480 | 0.0644 | — |
| 0.5 | mmseqs2 | 0.7346 | 0.0580 | 0.1075 | 0.1798 | 0.1072 | — |
| 0.7 | clustkit | 0.8759 | 0.0256 | 0.0498 | 0.1125 | 0.0496 | 0.0000 |
| 0.7 | cd-hit | 0.8700 | 0.0230 | 0.0447 | 0.1215 | 0.0446 | — |
| 0.7 | linclust | 0.8513 | 0.0212 | 0.0415 | 0.1166 | 0.0413 | — |
| 0.7 | mmseqs2 | 0.8725 | 0.0239 | 0.0465 | 0.1145 | 0.0464 | — |
| 0.9 | clustkit | 0.9289 | 0.0091 | 0.0181 | 0.0613 | 0.0181 | 0.0409 |
| 0.9 | cd-hit | 0.9296 | 0.0073 | 0.0145 | 0.0692 | 0.0144 | — |
| 0.9 | linclust | 0.9274 | 0.0077 | 0.0153 | 0.0641 | 0.0153 | — |
| 0.9 | mmseqs2 | 0.9267 | 0.0077 | 0.0152 | 0.0629 | 0.0152 | — |

### SCOPe superfamily

| Threshold | Method | Precision | Recall | F1 | Macro F1 | ARI | Δ macro F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.3 | clustkit | 0.2701 | 0.2133 | 0.2384 | 0.2249 | 0.2322 | -0.0018 |
| 0.3 | linclust | 0.9998 | 0.0155 | 0.0305 | 0.1663 | 0.0302 | — |
| 0.3 | mmseqs2 | 0.9900 | 0.0762 | 0.1415 | 0.3472 | 0.1404 | — |
| 0.5 | clustkit | 0.9527 | 0.0295 | 0.0573 | 0.1768 | 0.0568 | 0.0000 |
| 0.5 | cd-hit | 0.9991 | 0.0210 | 0.0411 | 0.2197 | 0.0407 | — |
| 0.5 | linclust | 0.9998 | 0.0136 | 0.0268 | 0.1573 | 0.0265 | — |
| 0.5 | mmseqs2 | 1.0000 | 0.0242 | 0.0473 | 0.2073 | 0.0468 | — |
| 0.7 | clustkit | 1.0000 | 0.0090 | 0.0178 | 0.1159 | 0.0176 | 0.0000 |
| 0.7 | cd-hit | 1.0000 | 0.0081 | 0.0160 | 0.1257 | 0.0159 | — |
| 0.7 | linclust | 1.0000 | 0.0076 | 0.0152 | 0.1107 | 0.0150 | — |
| 0.7 | mmseqs2 | 1.0000 | 0.0084 | 0.0167 | 0.1104 | 0.0165 | — |
| 0.9 | clustkit | 1.0000 | 0.0030 | 0.0060 | 0.0617 | 0.0060 | 0.0324 |
| 0.9 | cd-hit | 1.0000 | 0.0024 | 0.0048 | 0.0709 | 0.0047 | — |
| 0.9 | linclust | 1.0000 | 0.0025 | 0.0051 | 0.0625 | 0.0050 | — |
| 0.9 | mmseqs2 | 1.0000 | 0.0025 | 0.0051 | 0.0595 | 0.0050 | — |

### TIGRFAM

| Threshold | Method | Rank | AMI | NMI | Macro F1 |
|---:|---|---|---:|---:|---:|
| 0.3 | clustkit | tax_class | 0.3635 | 0.3765 | 0.0739 |
| 0.3 | clustkit | tax_family | 0.2811 | 0.3247 | 0.0192 |
| 0.3 | clustkit | tax_genus | 0.2126 | 0.3129 | 0.0067 |
| 0.5 | clustkit | tax_class | 0.3687 | 0.4190 | 0.1536 |
| 0.5 | clustkit | tax_family | 0.3318 | 0.4284 | 0.0674 |
| 0.5 | clustkit | tax_genus | 0.2660 | 0.4164 | 0.0298 |
| 0.7 | clustkit | tax_class | 0.4660 | 0.5767 | 0.1983 |
| 0.7 | clustkit | tax_family | 0.6338 | 0.7777 | 0.2019 |
| 0.7 | clustkit | tax_genus | 0.6017 | 0.8010 | 0.1182 |
| 0.9 | clustkit | tax_class | 0.2151 | 0.4640 | 0.0672 |
| 0.9 | clustkit | tax_family | 0.4289 | 0.7571 | 0.1096 |
| 0.9 | clustkit | tax_genus | 0.5496 | 0.8623 | 0.1151 |
| 0.5 | cd-hit | tax_class | 0.4809 | 0.5424 | 0.2121 |
| 0.5 | cd-hit | tax_family | 0.5388 | 0.6610 | 0.1349 |
| 0.5 | cd-hit | tax_genus | 0.4614 | 0.6706 | 0.0597 |
| 0.7 | cd-hit | tax_class | 0.3960 | 0.5333 | 0.1755 |
| 0.7 | cd-hit | tax_family | 0.6247 | 0.7944 | 0.2192 |
| 0.7 | cd-hit | tax_genus | 0.6331 | 0.8436 | 0.1372 |
| 0.9 | cd-hit | tax_class | 0.1987 | 0.4573 | 0.0643 |
| 0.9 | cd-hit | tax_family | 0.3957 | 0.7494 | 0.1031 |
| 0.9 | cd-hit | tax_genus | 0.5180 | 0.8580 | 0.1160 |
| 0.3 | linclust | tax_class | 0.4293 | 0.5150 | 0.1565 |
| 0.3 | linclust | tax_family | 0.5392 | 0.6902 | 0.1254 |
| 0.3 | linclust | tax_genus | 0.4852 | 0.7171 | 0.0678 |
| 0.5 | linclust | tax_class | 0.4428 | 0.5411 | 0.1895 |
| 0.5 | linclust | tax_family | 0.5803 | 0.7346 | 0.1677 |
| 0.5 | linclust | tax_genus | 0.5335 | 0.7630 | 0.0918 |
| 0.7 | linclust | tax_class | 0.3662 | 0.5189 | 0.1681 |
| 0.7 | linclust | tax_family | 0.5897 | 0.7840 | 0.2079 |
| 0.7 | linclust | tax_genus | 0.6075 | 0.8407 | 0.1383 |
| 0.9 | linclust | tax_class | 0.1804 | 0.4509 | 0.0603 |
| 0.9 | linclust | tax_family | 0.3581 | 0.7395 | 0.0982 |
| 0.9 | linclust | tax_genus | 0.4725 | 0.8482 | 0.1094 |
| 0.3 | mmseqs2 | tax_class | 0.2742 | 0.3010 | 0.0855 |
| 0.3 | mmseqs2 | tax_family | 0.2347 | 0.3012 | 0.0307 |
| 0.3 | mmseqs2 | tax_genus | 0.1786 | 0.2958 | 0.0122 |
| 0.5 | mmseqs2 | tax_class | 0.4854 | 0.5402 | 0.2179 |
| 0.5 | mmseqs2 | tax_family | 0.5190 | 0.6260 | 0.1304 |
| 0.5 | mmseqs2 | tax_genus | 0.4270 | 0.6152 | 0.0546 |
| 0.7 | mmseqs2 | tax_class | 0.4124 | 0.5425 | 0.1821 |
| 0.7 | mmseqs2 | tax_family | 0.6344 | 0.7951 | 0.2246 |
| 0.7 | mmseqs2 | tax_genus | 0.6254 | 0.8343 | 0.1345 |
| 0.9 | mmseqs2 | tax_class | 0.2001 | 0.4575 | 0.0646 |
| 0.9 | mmseqs2 | tax_family | 0.3974 | 0.7487 | 0.1055 |
| 0.9 | mmseqs2 | tax_genus | 0.5197 | 0.8566 | 0.1161 |

## Multi-domain architecture recovery

### SCOP multi-domain

| Threshold | Method | Precision | Recall | F1 | Macro F1 | ARI | Δ macro F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.3 | clustkit | 0.2992 | 0.9509 | 0.4552 | 0.3246 | 0.4463 | 0.0000 |
| 0.3 | linclust | 0.6406 | 0.1295 | 0.2154 | 0.1893 | 0.2126 | — |
| 0.3 | mmseqs2 | 0.7391 | 0.3610 | 0.4851 | 0.4161 | 0.4815 | — |
| 0.5 | clustkit | 0.3847 | 0.6754 | 0.4902 | 0.3455 | 0.4833 | 0.0000 |
| 0.5 | cd-hit | 0.4006 | 0.1485 | 0.2167 | 0.1784 | 0.2122 | — |
| 0.5 | linclust | 0.6333 | 0.1125 | 0.1911 | 0.1688 | 0.1885 | — |
| 0.5 | mmseqs2 | 0.7264 | 0.2068 | 0.3220 | 0.2835 | 0.3188 | — |
| 0.7 | clustkit | 0.6650 | 0.1587 | 0.2563 | 0.1981 | 0.2532 | 0.0000 |
| 0.7 | cd-hit | 0.6115 | 0.0657 | 0.1187 | 0.1075 | 0.1169 | — |
| 0.7 | linclust | 0.7922 | 0.0428 | 0.0812 | 0.0770 | 0.0802 | — |
| 0.7 | mmseqs2 | 0.8515 | 0.0808 | 0.1476 | 0.1385 | 0.1461 | — |
| 0.9 | clustkit | 1.0000 | 0.0113 | 0.0224 | 0.0218 | 0.0222 | 0.0197 |
| 0.9 | cd-hit | 1.0000 | 0.0109 | 0.0215 | 0.0210 | 0.0213 | — |
| 0.9 | linclust | 1.0000 | 0.0042 | 0.0084 | 0.0083 | 0.0083 | — |
| 0.9 | mmseqs2 | 1.0000 | 0.0111 | 0.0220 | 0.0215 | 0.0218 | — |

## Full-length architecture recovery

### Swiss-Prot Pfam architecture

| Threshold | Method | Precision | Recall | F1 | Macro F1 | ARI | Δ macro F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.3 | clustkit | 0.9049 | 0.7055 | 0.7929 | 0.5238 | 0.7924 | 0.0000 |
| 0.3 | linclust | 0.9895 | 0.2792 | 0.4355 | 0.3506 | 0.4349 | — |
| 0.3 | mmseqs2 | 0.9810 | 0.5888 | 0.7359 | 0.5060 | 0.7354 | — |
| 0.5 | clustkit | 0.9862 | 0.3606 | 0.5281 | 0.3432 | 0.5275 | 0.0000 |
| 0.5 | cd-hit | 0.9875 | 0.3080 | 0.4695 | 0.3660 | 0.4689 | — |
| 0.5 | linclust | 0.9917 | 0.2382 | 0.3842 | 0.3211 | 0.3836 | — |
| 0.5 | mmseqs2 | 0.9930 | 0.3509 | 0.5186 | 0.3917 | 0.5179 | — |
| 0.7 | clustkit | 0.9931 | 0.1897 | 0.3185 | 0.2713 | 0.3179 | 0.0000 |
| 0.7 | cd-hit | 0.9955 | 0.1576 | 0.2721 | 0.2530 | 0.2716 | — |
| 0.7 | linclust | 0.9982 | 0.1476 | 0.2572 | 0.2385 | 0.2567 | — |
| 0.7 | mmseqs2 | 0.9977 | 0.1728 | 0.2946 | 0.2597 | 0.2941 | — |
| 0.9 | clustkit | 0.9979 | 0.0797 | 0.1476 | 0.1393 | 0.1473 | 0.0796 |
| 0.9 | cd-hit | 0.9963 | 0.0726 | 0.1354 | 0.1348 | 0.1351 | — |
| 0.9 | linclust | 0.9979 | 0.0634 | 0.1192 | 0.1173 | 0.1189 | — |
| 0.9 | mmseqs2 | 0.9977 | 0.0726 | 0.1353 | 0.1349 | 0.1350 | — |

## Threshold fidelity

### Exhaustive alignment reference

| Threshold | Method | Precision | Recall | F1 | Macro F1 | ARI | Δ macro F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.3 | clustkit | 1.0000 | 0.9778 | 0.9888 | — | — | — |
| 0.3 | linclust | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| 0.3 | mmseqs2 | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| 0.5 | clustkit | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| 0.5 | cd-hit | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| 0.5 | linclust | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| 0.5 | mmseqs2 | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| 0.7 | clustkit | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| 0.7 | cd-hit | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| 0.7 | linclust | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| 0.7 | mmseqs2 | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| 0.9 | clustkit | 1.0000 | 0.9667 | 0.9831 | — | — | — |
| 0.9 | cd-hit | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| 0.9 | linclust | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| 0.9 | mmseqs2 | 1.0000 | 1.0000 | 1.0000 | — | — | — |

## Annotation consistency

Scores are means of per-cluster representative-to-member means. Experimental GO excludes empty-empty comparisons.

| Threshold | Method | Pfam exact | Pfam Jaccard | GO all | GO experimental | Experimental pairs |
|---:|---|---:|---:|---:|---:|---:|
| 0.3 | clustkit | 0.9740 | 0.9837 | 0.7819 | 0.0894 | 1253 |
| 0.3 | linclust | 0.9938 | 0.9972 | 0.8605 | 0.0971 | 785 |
| 0.3 | mmseqs2 | 0.9855 | 0.9927 | 0.8083 | 0.0921 | 999 |
| 0.5 | clustkit | 0.9953 | 0.9975 | 0.8522 | 0.0940 | 741 |
| 0.5 | cd-hit | 0.9920 | 0.9963 | 0.8524 | 0.1095 | 797 |
| 0.5 | linclust | 0.9954 | 0.9982 | 0.8673 | 0.1035 | 726 |
| 0.5 | mmseqs2 | 0.9937 | 0.9972 | 0.8508 | 0.0981 | 823 |
| 0.7 | clustkit | 0.9968 | 0.9988 | 0.8672 | 0.1166 | 663 |
| 0.7 | cd-hit | 0.9961 | 0.9984 | 0.8689 | 0.1164 | 637 |
| 0.7 | linclust | 0.9953 | 0.9982 | 0.8770 | 0.1162 | 617 |
| 0.7 | mmseqs2 | 0.9962 | 0.9984 | 0.8787 | 0.1145 | 638 |
| 0.9 | clustkit | 0.9958 | 0.9985 | 0.8912 | 0.1228 | 386 |
| 0.9 | cd-hit | 0.9933 | 0.9975 | 0.8924 | 0.1229 | 373 |
| 0.9 | linclust | 0.9975 | 0.9989 | 0.8950 | 0.1183 | 318 |
| 0.9 | mmseqs2 | 0.9959 | 0.9986 | 0.8970 | 0.1172 | 379 |

## High-identity competitor summary

Mean macro F1 across six heterogeneous cells is descriptive; per-cell tables and paired intervals govern interpretation.

| Method | Mean macro F1 across six cells |
|---|---:|
| clustkit | 0.0476 |
| cd-hit | 0.0493 |
| linclust | 0.0421 |
| mmseqs2 | 0.0465 |

Differences with paired 95% intervals excluding zero:

- scope_family: ClustKIT lower than cd-hit.
- scope_superfamily: ClustKIT lower than cd-hit.
- multidomain: ClustKIT higher than linclust.
- swissprot: ClustKIT higher than cd-hit.
- swissprot: ClustKIT higher than linclust.
- swissprot: ClustKIT higher than mmseqs2.

### TIGRFAM 40-family 0.9 AMI

| Rank | Baseline | ClustKIT | Comparison | Delta | Paired 95% CI |
|---|---:|---:|---|---:|---|
| tax_class | 0.0938 | 0.2151 | ClustKIT − baseline | 0.1213 | [0.1051, 0.1383] |
| tax_class | 0.0938 | 0.2151 | ClustKIT − cd-hit | 0.0165 | [0.0117, 0.0217] |
| tax_class | 0.0938 | 0.2151 | ClustKIT − linclust | 0.0348 | [0.0261, 0.0443] |
| tax_class | 0.0938 | 0.2151 | ClustKIT − mmseqs2 | 0.0151 | [0.0117, 0.0188] |
| tax_family | 0.2039 | 0.4289 | ClustKIT − baseline | 0.2250 | [0.1995, 0.2497] |
| tax_family | 0.2039 | 0.4289 | ClustKIT − cd-hit | 0.0332 | [0.0250, 0.0417] |
| tax_family | 0.2039 | 0.4289 | ClustKIT − linclust | 0.0708 | [0.0556, 0.0877] |
| tax_family | 0.2039 | 0.4289 | ClustKIT − mmseqs2 | 0.0316 | [0.0260, 0.0374] |
| tax_genus | 0.2862 | 0.5496 | ClustKIT − baseline | 0.2635 | [0.2383, 0.2872] |
| tax_genus | 0.2862 | 0.5496 | ClustKIT − cd-hit | 0.0316 | [0.0226, 0.0405] |
| tax_genus | 0.2862 | 0.5496 | ClustKIT − linclust | 0.0772 | [0.0593, 0.0977] |
| tax_genus | 0.2862 | 0.5496 | ClustKIT − mmseqs2 | 0.0299 | [0.0230, 0.0379] |

## Candidate promotion audit

- Mean family-F1 delta: 0.011127
- Family-bootstrap 95% CI: [0.009870, 0.012438]
- Mean pairwise-precision delta: 0.041333
- Worst cell macro-F1 delta: -0.001783
- Promotion guardrails passed: True

## Dataset scope and limitations

| Dataset | Validation size | Selection and caveat |
|---|---:|---|
| Pfam G | 2,429 sequences | Existing held-out seed-family set; high thresholds are near-singleton regimes |
| Pfam H | 1,776 sequences | Existing held-out seed-family set; high thresholds are near-singleton regimes |
| SCOPe/ASTRAL | 13,265 domains | Stable 2.08 ASTRAL <95% SEQRES subset; disjoint superfamilies; at most 200 per family |
| TIGRFAM | 80,000 sequences | 40 hash-selected families, 2,000 per family; taxonomy is a proxy within homologous families |
| Multi-domain | 1,800 constructs | 90 architectures and 20 replicates; controlled two-domain concatenations |
| Swiss-Prot | 4,811 proteins | 757 complete Pfam architectures; at most 20 per architecture |
| Threshold fidelity | 180 sequences | 60 empirical backbones plus controlled 92%/85% substitution variants; 16,110 exhaustive pairs |

CD-HIT 0.3 is N/A. Equal nominal thresholds do not guarantee identical identity or linkage semantics. Coverage sensitivity uses 80% symmetric coverage for CD-HIT and MMseqs2/Linclust; ClustKIT retains its native local-SW acceptance rule. Family labels at high identity describe biological granularity, not threshold correctness; threshold-fidelity results are reported separately. At SCOPe 0.3, baseline and candidate generated identical 21,964,716 candidates and 64,952 graph edges; stochastic Leiden partitions changed macro F1 by only -0.00160 (family) and -0.00178 (superfamily), within the 0.01 regression guardrail.

The frozen baseline and candidate source manifests, exact commands, assignment checksums, and tool versions are preserved in the run directories. Results support claims only for these empirical and controlled datasets, not a universal accuracy ranking.

## Completion

All configured cells are complete or explicitly N/A.
