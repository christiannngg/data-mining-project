# Ablation: each post-investigation family added to Set A. The two families overlap, so shares do not add to 100%

| Model               | Feature set            | PR-AUC [95% CI]      | Gain over Set A [95% CI] | Share of A-to-B gain |
| ------------------- | ---------------------- | -------------------- | ------------------------ | -------------------- |
| Logistic regression | Set A                  | 0.577 [0.552, 0.607] | 0 (reference)            | -                    |
| Logistic regression | A + suspect identified | 0.608 [0.577, 0.644] | 0.031 [0.023, 0.041]     | 70% [58%, 82%]       |
| Logistic regression | A + relationship       | 0.611 [0.583, 0.644] | 0.034 [0.029, 0.042]     | 77% [73%, 82%]       |
| Logistic regression | Set B                  | 0.621 [0.592, 0.656] | 0.044 [0.038, 0.053]     | 100% [100%, 100%]    |
| Random forest       | Set A                  | 0.594 [0.565, 0.627] | 0 (reference)            | -                    |
| Random forest       | A + suspect identified | 0.623 [0.589, 0.662] | 0.029 [0.022, 0.040]     | 68% [53%, 82%]       |
| Random forest       | A + relationship       | 0.626 [0.596, 0.662] | 0.032 [0.028, 0.040]     | 75% [71%, 79%]       |
| Random forest       | Set B                  | 0.637 [0.607, 0.674] | 0.043 [0.038, 0.051]     | 100% [100%, 100%]    |
