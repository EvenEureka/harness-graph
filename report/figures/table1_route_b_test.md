| Policy | Repair | Mean calls | Mean tokens | Repair vs always CONTINUE (points, 95% repository bootstrap) |
|---|---|---|---|---|
| Always CONTINUE (G3; equals G1 at cap 54) | 85.6% | 31.0 | 353k | reference |
| Frozen controller, lambda* = 0.0 | 84.0% | 31.3 | 345k | -1.6 [-3.2, -0.4] |
| Frozen controller, lambda_cons = 0.01 | 84.4% | 31.2 | 345k | -1.2 [-2.0, -0.4] |
| Random routing, same proportions (G2) | 84.6% | 31.4 |  | controller minus G2: -0.6 [-1.3, +0.1] |
| Always RESET_WITH_DIGEST (G4) | 71.6% | 34.9 | 286k | -14.0 |
| Always FORK_JOIN (G5) | 68.0% | 39.1 | 266k | -17.6 |
| Stop at call 20 | 44.4% | 17.9 | 115k | -41.2 |

250 test tasks, 7 repositories, 176 routed at call 20. Endpoint A met: False. Endpoint B met: False.
Audit gates: Gate 1 PASS, Gate 2 PASS, Gate 3 PASS, Gate 4 FAIL (Gate 4 fails on one item: no uniform cap within 54 calls reaches the controller's mean calls).
