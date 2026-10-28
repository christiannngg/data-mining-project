# Clearance prediction on held-out agencies. Positive class: cleared

| Model                       | Feature set  | PR-AUC [95% CI]      | Lift over baseline [95% CI] | MCC    | Balanced acc. |
| --------------------------- | ------------ | -------------------- | --------------------------- | ------ | ------------- |
| Majority class              | none         | 0.430 [0.393, 0.471] | -0.039 [-0.068, -0.029]     | 0.000  | 0.500         |
| Offense-type clearance rate | offense only | 0.469 [0.426, 0.535] | 0 (reference)               | -0.022 | 0.493         |
| Logistic regression         | Set A        | 0.577 [0.552, 0.607] | 0.108 [0.063, 0.132]        | 0.249  | 0.625         |
| Decision tree               | Set A        | 0.574 [0.545, 0.608] | 0.105 [0.060, 0.126]        | 0.238  | 0.619         |
| Random forest               | Set A        | 0.594 [0.565, 0.627] | 0.125 [0.081, 0.146]        | 0.268  | 0.635         |
| Logistic regression         | Set B        | 0.621 [0.592, 0.656] | 0.152 [0.110, 0.173]        | 0.328  | 0.664         |
| Decision tree               | Set B        | 0.599 [0.560, 0.644] | 0.130 [0.093, 0.145]        | 0.320  | 0.654         |
| Random forest               | Set B        | 0.637 [0.607, 0.674] | 0.168 [0.126, 0.188]        | 0.344  | 0.672         |
