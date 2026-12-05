# Final deployment selection

SarcasmLens V2 (hybrid Logistic Regression) is selected for deployment. V3 achieved higher mean grouped CV Macro-F1 (47.02% versus 45.36%), but V2 achieved higher retrospective full-test Macro-F1 (52.27% versus 49.21%). V2 also had 41.02 times faster mean local CPU inference and 291.70 times smaller artifacts (V3/V2 ratio).

The test was previously examined and contains only two sarcastic samples. Probabilities are uncalibrated. Local benchmarking does not establish cloud performance. V3 is retained as a research candidate. No model was retrained or modified. Public deployment and permissions remain pending.
