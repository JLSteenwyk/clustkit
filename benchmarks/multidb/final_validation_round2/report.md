# ClustKIT multi-database accuracy report

All comparisons use identical input sequences and complete-assignment validation.
Scores are limited to the documented datasets and configurations; they are not a universal ranking.

## Biological family recovery

### Pfam G

| Threshold | Method | Precision | Recall | F1 | Macro F1 | ARI | Δ macro F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.3 | clustkit | 0.9994 | 0.9447 | 0.9713 | 0.9553 | 0.9684 | 0.0380 |
| 0.3 | linclust | 1.0000 | 0.0474 | 0.0905 | 0.1603 | 0.0827 | — |
| 0.3 | mmseqs2 | 1.0000 | 0.4889 | 0.6568 | 0.6987 | 0.6342 | — |
| 0.5 | clustkit | 1.0000 | 0.3716 | 0.5419 | 0.4752 | 0.5173 | 0.0037 |
| 0.5 | cd-hit | 1.0000 | 0.0659 | 0.1236 | 0.2119 | 0.1133 | — |
| 0.5 | linclust | 1.0000 | 0.0345 | 0.0666 | 0.1369 | 0.0607 | — |
| 0.5 | mmseqs2 | 1.0000 | 0.1280 | 0.2270 | 0.2755 | 0.2101 | — |
| 0.7 | clustkit | 1.0000 | 0.0365 | 0.0704 | 0.1223 | 0.0642 | 1.18e-05 |
| 0.7 | cd-hit | 1.0000 | 0.0052 | 0.0103 | 0.0540 | 0.0093 | — |
| 0.7 | linclust | 1.0000 | 0.0053 | 0.0105 | 0.0469 | 0.0095 | — |
| 0.7 | mmseqs2 | 1.0000 | 0.0091 | 0.0180 | 0.0948 | 0.0163 | — |
| 0.9 | clustkit | 1.0000 | 2.17e-05 | 4.33e-05 | 3.67e-05 | 3.93e-05 | 0.0000 |
| 0.9 | cd-hit | 1.0000 | 2.17e-05 | 4.33e-05 | 3.67e-05 | 3.93e-05 | — |
| 0.9 | linclust | 1.0000 | 7.22e-05 | 0.0001 | 0.0002 | 0.0001 | — |
| 0.9 | mmseqs2 | 1.0000 | 1.81e-05 | 3.61e-05 | 2.94e-05 | 3.27e-05 | — |

### Pfam H

| Threshold | Method | Precision | Recall | F1 | Macro F1 | ARI | Δ macro F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.3 | clustkit | 1.0000 | 0.7149 | 0.8337 | 0.7986 | 0.8160 | -0.0026 |
| 0.3 | linclust | 1.0000 | 0.0734 | 0.1368 | 0.1569 | 0.1229 | — |
| 0.3 | mmseqs2 | 1.0000 | 0.4923 | 0.6598 | 0.5507 | 0.6316 | — |
| 0.5 | clustkit | 1.0000 | 0.4921 | 0.6596 | 0.4266 | 0.6314 | -0.0009 |
| 0.5 | cd-hit | 1.0000 | 0.1038 | 0.1881 | 0.1663 | 0.1700 | — |
| 0.5 | linclust | 1.0000 | 0.0433 | 0.0831 | 0.1055 | 0.0742 | — |
| 0.5 | mmseqs2 | 1.0000 | 0.1976 | 0.3300 | 0.2422 | 0.3034 | — |
| 0.7 | clustkit | 1.0000 | 0.1109 | 0.1997 | 0.0983 | 0.1807 | 0.0023 |
| 0.7 | cd-hit | 1.0000 | 0.0076 | 0.0152 | 0.0326 | 0.0134 | — |
| 0.7 | linclust | 1.0000 | 0.0093 | 0.0185 | 0.0220 | 0.0164 | — |
| 0.7 | mmseqs2 | 1.0000 | 0.0178 | 0.0350 | 0.0369 | 0.0311 | — |
| 0.9 | clustkit | 1.0000 | 1.65e-05 | 3.29e-05 | 0.0011 | 2.91e-05 | 0.0000 |
| 0.9 | cd-hit | 1.0000 | 1.10e-05 | 2.19e-05 | 2.68e-05 | 1.94e-05 | — |
| 0.9 | linclust | 1.0000 | 6.03e-05 | 0.0001 | 5.28e-05 | 0.0001 | — |
| 0.9 | mmseqs2 | 1.0000 | 1.10e-05 | 2.19e-05 | 2.68e-05 | 1.94e-05 | — |

### SCOPe family

| Threshold | Method | Precision | Recall | F1 | Macro F1 | ARI | Δ macro F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.3 | clustkit | 0.4707 | 0.3478 | 0.4000 | 0.2542 | 0.3986 | 0.0845 |
| 0.3 | linclust | 0.7358 | 0.0372 | 0.0708 | 0.1518 | 0.0706 | — |
| 0.3 | mmseqs2 | 0.6105 | 0.1534 | 0.2452 | 0.2403 | 0.2443 | — |
| 0.5 | clustkit | 0.6668 | 0.0775 | 0.1388 | 0.1915 | 0.1383 | 0.0471 |
| 0.5 | cd-hit | 0.7643 | 0.0523 | 0.0980 | 0.1860 | 0.0976 | — |
| 0.5 | linclust | 0.7616 | 0.0337 | 0.0646 | 0.1480 | 0.0644 | — |
| 0.5 | mmseqs2 | 0.7346 | 0.0580 | 0.1075 | 0.1798 | 0.1072 | — |
| 0.7 | clustkit | 0.8662 | 0.0292 | 0.0566 | 0.1217 | 0.0564 | 0.0092 |
| 0.7 | cd-hit | 0.8700 | 0.0230 | 0.0447 | 0.1215 | 0.0446 | — |
| 0.7 | linclust | 0.8513 | 0.0212 | 0.0415 | 0.1166 | 0.0413 | — |
| 0.7 | mmseqs2 | 0.8725 | 0.0239 | 0.0465 | 0.1145 | 0.0464 | — |
| 0.9 | clustkit | 0.9285 | 0.0096 | 0.0190 | 0.0689 | 0.0190 | 0.0075 |
| 0.9 | cd-hit | 0.9296 | 0.0073 | 0.0145 | 0.0692 | 0.0144 | — |
| 0.9 | linclust | 0.9274 | 0.0077 | 0.0153 | 0.0641 | 0.0153 | — |
| 0.9 | mmseqs2 | 0.9267 | 0.0077 | 0.0152 | 0.0629 | 0.0152 | — |

### SCOPe superfamily

| Threshold | Method | Precision | Recall | F1 | Macro F1 | ARI | Δ macro F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.3 | clustkit | 0.8401 | 0.1902 | 0.3102 | 0.3858 | 0.3078 | 0.1609 |
| 0.3 | linclust | 0.9998 | 0.0155 | 0.0305 | 0.1663 | 0.0302 | — |
| 0.3 | mmseqs2 | 0.9900 | 0.0762 | 0.1415 | 0.3472 | 0.1404 | — |
| 0.5 | clustkit | 0.9685 | 0.0345 | 0.0666 | 0.2324 | 0.0660 | 0.0557 |
| 0.5 | cd-hit | 0.9991 | 0.0210 | 0.0411 | 0.2197 | 0.0407 | — |
| 0.5 | linclust | 0.9998 | 0.0136 | 0.0268 | 0.1573 | 0.0265 | — |
| 0.5 | mmseqs2 | 1.0000 | 0.0242 | 0.0473 | 0.2073 | 0.0468 | — |
| 0.7 | clustkit | 1.0000 | 0.0103 | 0.0205 | 0.1236 | 0.0203 | 0.0077 |
| 0.7 | cd-hit | 1.0000 | 0.0081 | 0.0160 | 0.1257 | 0.0159 | — |
| 0.7 | linclust | 1.0000 | 0.0076 | 0.0152 | 0.1107 | 0.0150 | — |
| 0.7 | mmseqs2 | 1.0000 | 0.0084 | 0.0167 | 0.1104 | 0.0165 | — |
| 0.9 | clustkit | 1.0000 | 0.0032 | 0.0063 | 0.0699 | 0.0063 | 0.0081 |
| 0.9 | cd-hit | 1.0000 | 0.0024 | 0.0048 | 0.0709 | 0.0047 | — |
| 0.9 | linclust | 1.0000 | 0.0025 | 0.0051 | 0.0625 | 0.0050 | — |
| 0.9 | mmseqs2 | 1.0000 | 0.0025 | 0.0051 | 0.0595 | 0.0050 | — |

### TIGRFAM

| Threshold | Method | Rank | AMI | NMI | Macro F1 |
|---:|---|---|---:|---:|---:|
| 0.3 | clustkit | tax_class | 0.5247 | 0.5407 | 0.1014 |
| 0.3 | clustkit | tax_family | 0.3986 | 0.4543 | 0.0265 |
| 0.3 | clustkit | tax_genus | 0.2939 | 0.4194 | 0.0088 |
| 0.5 | clustkit | tax_class | 0.3930 | 0.4382 | 0.1805 |
| 0.5 | clustkit | tax_family | 0.3518 | 0.4441 | 0.0812 |
| 0.5 | clustkit | tax_genus | 0.2798 | 0.4293 | 0.0357 |
| 0.7 | clustkit | tax_class | 0.4597 | 0.5733 | 0.1971 |
| 0.7 | clustkit | tax_family | 0.6313 | 0.7791 | 0.2028 |
| 0.7 | clustkit | tax_genus | 0.5995 | 0.8032 | 0.1182 |
| 0.9 | clustkit | tax_class | 0.2159 | 0.4641 | 0.0678 |
| 0.9 | clustkit | tax_family | 0.4305 | 0.7574 | 0.1109 |
| 0.9 | clustkit | tax_genus | 0.5515 | 0.8626 | 0.1166 |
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
| 0.3 | clustkit | 0.7868 | 0.6613 | 0.7186 | 0.6575 | 0.7159 | 0.3328 |
| 0.3 | linclust | 0.6406 | 0.1295 | 0.2154 | 0.1893 | 0.2126 | — |
| 0.3 | mmseqs2 | 0.7391 | 0.3610 | 0.4851 | 0.4161 | 0.4815 | — |
| 0.5 | clustkit | 0.6723 | 0.5163 | 0.5841 | 0.4978 | 0.5802 | 0.1523 |
| 0.5 | cd-hit | 0.4006 | 0.1485 | 0.2167 | 0.1784 | 0.2122 | — |
| 0.5 | linclust | 0.6333 | 0.1125 | 0.1911 | 0.1688 | 0.1885 | — |
| 0.5 | mmseqs2 | 0.7264 | 0.2068 | 0.3220 | 0.2835 | 0.3188 | — |
| 0.7 | clustkit | 0.8111 | 0.1447 | 0.2456 | 0.2033 | 0.2431 | 0.0052 |
| 0.7 | cd-hit | 0.6115 | 0.0657 | 0.1187 | 0.1075 | 0.1169 | — |
| 0.7 | linclust | 0.7922 | 0.0428 | 0.0812 | 0.0770 | 0.0802 | — |
| 0.7 | mmseqs2 | 0.8515 | 0.0808 | 0.1476 | 0.1385 | 0.1461 | — |
| 0.9 | clustkit | 1.0000 | 0.0125 | 0.0247 | 0.0240 | 0.0245 | 0.0022 |
| 0.9 | cd-hit | 1.0000 | 0.0109 | 0.0215 | 0.0210 | 0.0213 | — |
| 0.9 | linclust | 1.0000 | 0.0042 | 0.0084 | 0.0083 | 0.0083 | — |
| 0.9 | mmseqs2 | 1.0000 | 0.0111 | 0.0220 | 0.0215 | 0.0218 | — |

## Full-length architecture recovery

### Swiss-Prot Pfam architecture

| Threshold | Method | Precision | Recall | F1 | Macro F1 | ARI | Δ macro F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.3 | clustkit | 0.9585 | 0.6770 | 0.7935 | 0.5253 | 0.7931 | 0.0014 |
| 0.3 | linclust | 0.9895 | 0.2792 | 0.4355 | 0.3506 | 0.4349 | — |
| 0.3 | mmseqs2 | 0.9810 | 0.5888 | 0.7359 | 0.5060 | 0.7354 | — |
| 0.5 | clustkit | 0.9920 | 0.3919 | 0.5618 | 0.3971 | 0.5612 | 0.0540 |
| 0.5 | cd-hit | 0.9875 | 0.3080 | 0.4695 | 0.3660 | 0.4689 | — |
| 0.5 | linclust | 0.9917 | 0.2382 | 0.3842 | 0.3211 | 0.3836 | — |
| 0.5 | mmseqs2 | 0.9930 | 0.3509 | 0.5186 | 0.3917 | 0.5179 | — |
| 0.7 | clustkit | 0.9970 | 0.1871 | 0.3150 | 0.2701 | 0.3145 | -0.0013 |
| 0.7 | cd-hit | 0.9955 | 0.1576 | 0.2721 | 0.2530 | 0.2716 | — |
| 0.7 | linclust | 0.9982 | 0.1476 | 0.2572 | 0.2385 | 0.2567 | — |
| 0.7 | mmseqs2 | 0.9977 | 0.1728 | 0.2946 | 0.2597 | 0.2941 | — |
| 0.9 | clustkit | 0.9979 | 0.0791 | 0.1466 | 0.1393 | 0.1463 | -6.19e-05 |
| 0.9 | cd-hit | 0.9963 | 0.0726 | 0.1354 | 0.1348 | 0.1351 | — |
| 0.9 | linclust | 0.9979 | 0.0634 | 0.1192 | 0.1173 | 0.1189 | — |
| 0.9 | mmseqs2 | 0.9977 | 0.0726 | 0.1353 | 0.1349 | 0.1350 | — |

## Threshold fidelity

### Exhaustive alignment reference

| Threshold | Method | Precision | Recall | F1 | Macro F1 | ARI | Δ macro F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.3 | clustkit | 1.0000 | 1.0000 | 1.0000 | — | — | — |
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
| 0.9 | clustkit | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| 0.9 | cd-hit | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| 0.9 | linclust | 1.0000 | 1.0000 | 1.0000 | — | — | — |
| 0.9 | mmseqs2 | 1.0000 | 1.0000 | 1.0000 | — | — | — |

## Annotation consistency

Scores are means of per-cluster representative-to-member means. Experimental GO excludes empty-empty comparisons.

| Threshold | Method | Pfam exact | Pfam Jaccard | GO all | GO experimental | Experimental pairs |
|---:|---|---:|---:|---:|---:|---:|
| 0.3 | clustkit | 0.9827 | 0.9910 | 0.7907 | 0.0890 | 1143 |
| 0.3 | linclust | 0.9938 | 0.9972 | 0.8605 | 0.0971 | 785 |
| 0.3 | mmseqs2 | 0.9855 | 0.9927 | 0.8083 | 0.0921 | 999 |
| 0.5 | clustkit | 0.9923 | 0.9964 | 0.8458 | 0.1003 | 829 |
| 0.5 | cd-hit | 0.9920 | 0.9963 | 0.8524 | 0.1095 | 797 |
| 0.5 | linclust | 0.9954 | 0.9982 | 0.8673 | 0.1035 | 726 |
| 0.5 | mmseqs2 | 0.9937 | 0.9972 | 0.8508 | 0.0981 | 823 |
| 0.7 | clustkit | 0.9975 | 0.9991 | 0.8671 | 0.1164 | 669 |
| 0.7 | cd-hit | 0.9961 | 0.9984 | 0.8689 | 0.1164 | 637 |
| 0.7 | linclust | 0.9953 | 0.9982 | 0.8770 | 0.1162 | 617 |
| 0.7 | mmseqs2 | 0.9962 | 0.9984 | 0.8787 | 0.1145 | 638 |
| 0.9 | clustkit | 0.9958 | 0.9985 | 0.8922 | 0.1223 | 388 |
| 0.9 | cd-hit | 0.9933 | 0.9975 | 0.8924 | 0.1229 | 373 |
| 0.9 | linclust | 0.9975 | 0.9989 | 0.8950 | 0.1183 | 318 |
| 0.9 | mmseqs2 | 0.9959 | 0.9986 | 0.8970 | 0.1172 | 379 |

## High-identity competitor summary

Mean macro F1 across six heterogeneous cells is descriptive; per-cell tables and paired intervals govern interpretation.

| Method | Mean macro F1 across six cells |
|---|---:|
| clustkit | 0.0505 |
| cd-hit | 0.0493 |
| linclust | 0.0421 |
| mmseqs2 | 0.0465 |

Differences with paired 95% intervals excluding zero:

- scope_family: ClustKIT higher than linclust.
- scope_family: ClustKIT higher than mmseqs2.
- scope_superfamily: ClustKIT higher than linclust.
- scope_superfamily: ClustKIT higher than mmseqs2.
- multidomain: ClustKIT higher than cd-hit.
- multidomain: ClustKIT higher than linclust.
- multidomain: ClustKIT higher than mmseqs2.
- swissprot: ClustKIT higher than cd-hit.
- swissprot: ClustKIT higher than linclust.
- swissprot: ClustKIT higher than mmseqs2.

### TIGRFAM 40-family 0.9 AMI

| Rank | Baseline | ClustKIT | Comparison | Delta | Paired 95% CI |
|---|---:|---:|---|---:|---|
| tax_class | 0.2151 | 0.2159 | ClustKIT − baseline | 0.0008 | [-0.0000, 0.0015] |
| tax_class | 0.2151 | 0.2159 | ClustKIT − cd-hit | 0.0173 | [0.0121, 0.0225] |
| tax_class | 0.2151 | 0.2159 | ClustKIT − linclust | 0.0356 | [0.0269, 0.0450] |
| tax_class | 0.2151 | 0.2159 | ClustKIT − mmseqs2 | 0.0159 | [0.0125, 0.0197] |
| tax_family | 0.4289 | 0.4305 | ClustKIT − baseline | 0.0015 | [-0.0002, 0.0032] |
| tax_family | 0.4289 | 0.4305 | ClustKIT − cd-hit | 0.0348 | [0.0253, 0.0439] |
| tax_family | 0.4289 | 0.4305 | ClustKIT − linclust | 0.0723 | [0.0570, 0.0892] |
| tax_family | 0.4289 | 0.4305 | ClustKIT − mmseqs2 | 0.0331 | [0.0275, 0.0393] |
| tax_genus | 0.5496 | 0.5515 | ClustKIT − baseline | 0.0019 | [-0.0002, 0.0041] |
| tax_genus | 0.5496 | 0.5515 | ClustKIT − cd-hit | 0.0335 | [0.0232, 0.0435] |
| tax_genus | 0.5496 | 0.5515 | ClustKIT − linclust | 0.0791 | [0.0618, 0.0996] |
| tax_genus | 0.5496 | 0.5515 | ClustKIT − mmseqs2 | 0.0319 | [0.0250, 0.0396] |

## Candidate promotion audit

- Mean family-F1 delta: 0.038686
- Family-bootstrap 95% CI: [0.036064, 0.041321]
- Mean pairwise-precision delta: 0.079251
- Worst cell macro-F1 delta: -0.002599
- Promotion guardrails passed: True

## Dataset scope and limitations

| Dataset | Validation size | Selection and caveat |
|---|---:|---|
| Pfam G | 2,429 sequences | Existing held-out seed-family set; high thresholds are near-singleton regimes |
| Pfam H | 1,776 sequences | Existing held-out seed-family set; 76% of members are shorter than 150 residues |
| SCOPe/ASTRAL | 13,265 domains | Stable 2.08 ASTRAL <95% SEQRES subset; disjoint superfamilies; at most 200 per family |
| TIGRFAM | 80,000 sequences | 40 hash-selected families, 2,000 per family; taxonomy is a proxy within homologous families |
| Multi-domain | 1,800 constructs | 90 architectures and 20 replicates; controlled two-domain concatenations |
| Swiss-Prot | 4,811 proteins | 757 complete Pfam architectures; at most 20 per architecture |
| Threshold fidelity | 180 sequences | 60 empirical backbones plus controlled 92%/85% substitution variants; 16,110 exhaustive pairs |

**Round-2 baseline and candidate.** The baseline is the source frozen at commit 3879b88 (`benchmarks/multidb/baseline_round2`), which is the round-1 candidate; its validation outputs are reused unchanged (`*_baseline` directories link to `final_validation/*_candidate`). Competitor outputs (CD-HIT 4.8.1, MMseqs2 6e3c640) are reused from round 1 because inputs, tool versions, and parameters are unchanged. CD-HIT 0.3 is N/A.

**What changed in the candidate.** (1) Edge acceptance now requires the best local alignment to span at least 80% of both sequences below 50% identity and at least 70% at 50% identity and above, in addition to identity (identical residues / shorter length) reaching the threshold. (2) Candidate generation replaces MinHash/LSH buckets with a diagonal-aware k-mer index (top 256 targets per sequence) plus exhaustive comparison of sequences shorter than 150 residues (below 50% identity) or 80 residues (50-70%) against length-compatible sequences. (3) Leiden uses a fixed seed. All candidate settings, including the threshold-aware coverage default, were chosen on development splits (Pfam dev2, SCOPe development, multi-domain development, Swiss-Prot development) using exhaustive all-vs-all alignments as ground truth; no validation label or score informed any choice. Validation cells at 0.5-0.9 were first produced with a uniform 0.8 coverage default and then rerun after the threshold-aware default was fixed on development data; the superseded outputs are preserved in `*_candidate_cov08` directories and are not used in the tables.

**Validation reuse.** The validation splits were scored once in round 1 and once in round 2. They are therefore no longer strictly untouched, although they were never used for parameter selection.

**Semantics.** Equal nominal thresholds do not guarantee identical identity or linkage semantics across tools. The ClustKIT acceptance rule is now closer to the MMseqs2 default (`--cov-mode 0 -c 0.8`) than to CD-HIT, which applies no coverage constraint by default; sequence fragments are therefore no longer merged with full-length sequences unless `--coverage-mode shorter` is used. Family labels at high identity describe biological granularity, not threshold correctness; threshold-fidelity results are reported separately. At SCOPe 0.3 the candidate aligned 18,220,744 candidate pairs (17.3 million from the short-sequence floor) and kept 64,665 edges after coverage filtering, versus 21,964,716 candidates and 64,952 edges for the baseline, so the gain comes from which edges are kept, not from how many.

**Runtime.** Candidate runs used 16-24 threads and baseline runs 8 threads, so wall-clock times are not directly comparable; per-cell runtimes are recorded in each `run.json`. At 0.3 the candidate's CPU time is similar to the baseline's on SCOPe (285 s on 24 threads vs 863 s on 8 threads) and lower on Swiss-Prot (48 s on 24 threads vs 477 s on 8 threads); at 0.7-0.9 the candidate is an order of magnitude faster because the k-mer index replaces near-exhaustive LSH buckets.

**TIGRFAM.** Within-family taxonomy AMI improves over the baseline at 0.3 and 0.5 and is unchanged at 0.7-0.9, and ClustKIT exceeds all three competitors at 0.9 with paired intervals excluding zero. At 0.5 (all ranks) and at 0.7 (genus) ClustKIT remains below CD-HIT and MMseqs2: with connected-component linkage ClustKIT forms fewer, larger clusters per family (about 80 versus 120-140 per 2,000 sequences at 0.5), which lowers agreement with fine taxonomic ranks. On eight development families, `--cluster-method leiden` at 0.5 raised family- and genus-level AMI by 0.19 and 0.15 with a similar cluster count, but it reduced Pfam dev2 macro F1 by 0.016 at 0.5, so connected components remain the default and Leiden is documented as the option for taxonomy-level resolution. At 0.3, Linclust's higher family- and genus-level AMI comes with far more clusters per family and should be read as a granularity difference, not as better family recovery (its pairwise recall on every family-recovery suite is the lowest of the four tools).

Results support claims only for these empirical and controlled datasets and configurations, not a universal accuracy ranking.

## Completion

All configured cells are complete or explicitly N/A.
