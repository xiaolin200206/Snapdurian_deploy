# H1 with Ultralytics pre-processing (exploratory sensitivity analysis promised in D12)

Same models, test sets, labels, evaluator and core classes as the main H1; only the pre-processing differs:
OpenCV decoding, long side resized to 640 with INTER_LINEAR, Ultralytics LetterBox (what training used),
instead of the server's PIL bilinear resize (what growers receive). Tree-level bootstrap, 2000 replicates, seed 0.

| farm | older | newer | server: older / newer / diff | Ultralytics: older / newer / diff | 95% CI (Ultralytics diff) |
|---|---|---|---|---|---|
| penang | v0 | v1 | 0.331 / 0.477 / +0.147 | 0.319 / 0.458 / +0.139 | +0.107 to +0.271 |
| johor | v1 | v2 | 0.496 / 0.592 / +0.096 | 0.477 / 0.564 / +0.087 | +0.027 to +0.118 |
| labis | v2 | v3 | 0.451 / 0.528 / +0.078 | 0.436 / 0.522 / +0.086 | +0.057 to +0.123 |

Pooled H1 with Ultralytics pre-processing: +0.104 (95% CI +0.080 to +0.149); with the server pre-processing (main result): see results/summary.md.
