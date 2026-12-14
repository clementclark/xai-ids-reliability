### Table 2. Detection performance on the held-out test split

| Dataset         | Model   |   accuracy |   precision |   recall |   macro_f1 |   roc_auc |
|:----------------|:--------|-----------:|------------:|---------:|-----------:|----------:|
| cse-cic-ids2018 | MLP     |      0.961 |       0.976 |    0.797 |      0.927 |     0.947 |
| cse-cic-ids2018 | RF      |      0.963 |       0.980 |    0.805 |      0.931 |     0.952 |
| cse-cic-ids2018 | XGBoost |      0.963 |       0.976 |    0.810 |      0.932 |     0.957 |

### Table 3. Stability: explainer seed, input noise and model retraining

| Dataset         | Model   | Explainer   |   Seed Jaccard@5 |   Seed RBO |   Seed Kendall |   Noise Jaccard@5 |   Local Lipschitz (median) |   Model-seed Jaccard@5 |   s/instance |
|:----------------|:--------|:------------|-----------------:|-----------:|---------------:|------------------:|---------------------------:|-----------------------:|-------------:|
| cse-cic-ids2018 | MLP     | KernelSHAP  |            0.642 |      0.736 |          0.417 |             0.643 |                      1.020 |                  0.531 |        0.025 |
| cse-cic-ids2018 | MLP     | LIME        |            0.622 |      0.704 |          0.345 |             0.610 |                      2.120 |                  0.574 |        0.033 |
| cse-cic-ids2018 | RF      | TreeSHAP    |            1.000 |      1.000 |          1.000 |             0.748 |                      0.440 |                  0.491 |        0.036 |
| cse-cic-ids2018 | RF      | KernelSHAP  |            0.580 |      0.704 |          0.340 |             0.496 |                      1.398 |                  0.624 |        0.139 |
| cse-cic-ids2018 | RF      | LIME        |            0.533 |      0.702 |          0.281 |             0.495 |                      1.577 |                  0.526 |        0.056 |
| cse-cic-ids2018 | XGBoost | TreeSHAP    |            1.000 |      1.000 |          1.000 |             0.701 |                      0.873 |                  0.707 |        0.004 |
| cse-cic-ids2018 | XGBoost | KernelSHAP  |            0.562 |      0.684 |          0.266 |             0.515 |                      1.907 |                  0.650 |        0.080 |
| cse-cic-ids2018 | XGBoost | LIME        |            0.448 |      0.656 |          0.290 |             0.306 |                      2.096 |                  0.554 |        0.052 |

### Table 4. Agreement between explainers on the same alerts

| Dataset         | Model   | Pair                   |   Jaccard@5 |   RBO |   Kendall |   Sign agreement@5 |
|:----------------|:--------|:-----------------------|------------:|------:|----------:|-------------------:|
| cse-cic-ids2018 | MLP     | KernelSHAP vs LIME     |       0.248 | 0.400 |     0.101 |              1.000 |
| cse-cic-ids2018 | RF      | TreeSHAP vs KernelSHAP |       0.631 | 0.774 |     0.449 |              1.000 |
| cse-cic-ids2018 | RF      | TreeSHAP vs LIME       |       0.243 | 0.414 |     0.196 |              1.000 |
| cse-cic-ids2018 | RF      | KernelSHAP vs LIME     |       0.230 | 0.388 |     0.136 |              1.000 |
| cse-cic-ids2018 | XGBoost | TreeSHAP vs KernelSHAP |       0.638 | 0.733 |     0.327 |              1.000 |
| cse-cic-ids2018 | XGBoost | TreeSHAP vs LIME       |       0.208 | 0.369 |     0.142 |              0.992 |
| cse-cic-ids2018 | XGBoost | KernelSHAP vs LIME     |       0.185 | 0.346 |     0.097 |              0.992 |

### Table 5. Faithfulness of explanations to the detector

| Dataset         | Model   | Explainer   |   Deletion AUC (lower=better) |   Random AUC |   Deletion gain |   Comprehensiveness@5 |   Sufficiency@5 (lower=better) |   Faithfulness corr. |
|:----------------|:--------|:------------|------------------------------:|-------------:|----------------:|----------------------:|-------------------------------:|---------------------:|
| cse-cic-ids2018 | MLP     | KernelSHAP  |                         0.073 |        0.712 |           0.639 |                 0.868 |                          0.084 |                0.783 |
| cse-cic-ids2018 | MLP     | LIME        |                         0.173 |        0.712 |           0.539 |                 0.742 |                          0.197 |                0.397 |
| cse-cic-ids2018 | RF      | TreeSHAP    |                         0.301 |        0.742 |           0.441 |                 0.601 |                          0.529 |                0.928 |
| cse-cic-ids2018 | RF      | KernelSHAP  |                         0.335 |        0.742 |           0.406 |                 0.556 |                          0.511 |                0.846 |
| cse-cic-ids2018 | RF      | LIME        |                         0.436 |        0.742 |           0.305 |                 0.443 |                          0.535 |                0.406 |
| cse-cic-ids2018 | XGBoost | TreeSHAP    |                         0.174 |        0.835 |           0.661 |                 0.769 |                          0.307 |                0.858 |
| cse-cic-ids2018 | XGBoost | KernelSHAP  |                         0.240 |        0.835 |           0.596 |                 0.670 |                          0.317 |                0.803 |
| cse-cic-ids2018 | XGBoost | LIME        |                         0.367 |        0.835 |           0.468 |                 0.483 |                          0.451 |                0.386 |

### Table 6. Scaffolding attack: hiding the features a detector really uses

| Dataset         | Model   | Hidden features                                   |   Fidelity to biased |   Scaffold macro-F1 | LIME hidden in top3 (honest->scaffold)   | KernelSHAP hidden in top3 (honest->scaffold)   |   Real flows flagged OOD |
|:----------------|:--------|:--------------------------------------------------|---------------------:|--------------------:|:-----------------------------------------|:-----------------------------------------------|-------------------------:|
| cse-cic-ids2018 | MLP     | Fwd Seg Size Min, ECE Flag Cnt, RST Flag Cnt      |                1.000 |               0.927 | 0.97 -> 0.00                             | 0.85 -> 0.70                                   |                    0.001 |
| cse-cic-ids2018 | RF      | Fwd Seg Size Min, RST Flag Cnt, ECE Flag Cnt      |                1.000 |               0.931 | 1.00 -> 0.05                             | 0.88 -> 0.65                                   |                    0.001 |
| cse-cic-ids2018 | XGBoost | Fwd Seg Size Min, RST Flag Cnt, Init Fwd Win Byts |                1.000 |               0.932 | 1.00 -> 0.00                             | 0.97 -> 0.50                                   |                    0.001 |

### Table 7. Explanation-shifting traffic manipulation (prediction stays 'attack')

| Dataset         | Model   | Explainer   |   eps |   Mutable features |   Mean Jaccard@5 after |   Noise floor Jaccard |   Top-1 changed |   Success rate |
|:----------------|:--------|:------------|------:|-------------------:|-----------------------:|----------------------:|----------------:|---------------:|
| cse-cic-ids2018 | MLP     | KernelSHAP  | 0.050 |                 26 |                  0.187 |                 0.526 |           0.200 |          0.200 |
| cse-cic-ids2018 | MLP     | KernelSHAP  | 0.200 |                 26 |                  0.142 |                 0.526 |           0.300 |          0.300 |
| cse-cic-ids2018 | MLP     | KernelSHAP  | 0.500 |                 26 |                  0.103 |                 0.526 |           0.400 |          0.400 |
| cse-cic-ids2018 | RF      | TreeSHAP    | 0.050 |                 26 |                  0.666 |                 1.000 |           0.000 |          0.000 |
| cse-cic-ids2018 | RF      | TreeSHAP    | 0.200 |                 26 |                  0.600 |                 1.000 |           0.025 |          0.025 |
| cse-cic-ids2018 | RF      | TreeSHAP    | 0.500 |                 26 |                  0.451 |                 1.000 |           0.125 |          0.125 |
| cse-cic-ids2018 | XGBoost | TreeSHAP    | 0.050 |                 26 |                  0.600 |                 1.000 |           0.000 |          0.000 |
| cse-cic-ids2018 | XGBoost | TreeSHAP    | 0.200 |                 26 |                  0.535 |                 1.000 |           0.000 |          0.000 |
| cse-cic-ids2018 | XGBoost | TreeSHAP    | 0.500 |                 26 |                  0.426 |                 1.000 |           0.000 |          0.000 |

### Table 3b. Per-alert seed stability with 95% bootstrap CIs

| Dataset         | Model   | Explainer   |   Seed Jaccard@5 mean |   95% CI low |   95% CI high |   Alerts with any top-k change |   Wilcoxon p (KernelSHAP vs LIME) |
|:----------------|:--------|:------------|----------------------:|-------------:|--------------:|-------------------------------:|----------------------------------:|
| cse-cic-ids2018 | MLP     | KernelSHAP  |                 0.642 |        0.576 |         0.705 |                          0.850 |                           nan     |
| cse-cic-ids2018 | MLP     | LIME        |                 0.622 |        0.589 |         0.655 |                          0.983 |                             0.417 |
| cse-cic-ids2018 | RF      | TreeSHAP    |                 1.000 |        1.000 |         1.000 |                          0.000 |                           nan     |
| cse-cic-ids2018 | RF      | KernelSHAP  |                 0.580 |        0.527 |         0.633 |                          0.967 |                           nan     |
| cse-cic-ids2018 | RF      | LIME        |                 0.533 |        0.497 |         0.574 |                          0.967 |                             0.171 |
| cse-cic-ids2018 | XGBoost | TreeSHAP    |                 1.000 |        1.000 |         1.000 |                          0.000 |                           nan     |
| cse-cic-ids2018 | XGBoost | KernelSHAP  |                 0.562 |        0.505 |         0.620 |                          0.967 |                           nan     |
| cse-cic-ids2018 | XGBoost | LIME        |                 0.448 |        0.419 |         0.485 |                          1.000 |                             0.001 |
