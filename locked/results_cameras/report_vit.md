# Camera traps, unequal shares, vit

Design SHA-256: 8c2892a63aaa90ae455c559dda1e98aeacbcc3d2393de04b86e2d510953f4e45. Predictions SHA-256: dc7a34bc724b4d06c4cbe30270ecf4de2aa60f96c6518ed4971e57be2e652dff. 8 animals, 67 target locations.

## Registered test (97.5% intervals; both must lie above zero)

| Quantity | Predicted before | Measured | Interval over animals | Interval over target locations | Animals above zero |
|---|---|---|---|---|---|
| C1: 6 more bursts from the place with 2, minus from the place with 9 | +0.0514 | +0.0320 | [+0.0087, +0.0553] | [+0.0232, +0.0414] | 8 of 8 |

**C1 CONFIRMED**

## The other predictions (95% intervals, no test)

| Quantity | Predicted before | Measured | Interval over animals | Interval over target locations | Animals above zero |
|---|---|---|---|---|---|
| new place minus place with 9 | +0.0661 | +0.0583 | [+0.0424, +0.0742] | [+0.0503, +0.0659] | 8 of 8 |
| new place minus place with 2 | +0.0147 | +0.0263 | [+0.0123, +0.0403] | [+0.0181, +0.0339] | 8 of 8 |
| archive 5+5+5 minus archive 9+4+2 | +0.0312 | +0.0142 | [+0.0008, +0.0277] | [+0.0056, +0.0228] | 6 of 8 |

Recall before a visit: 0.482 (9+4+2), 0.496 (5+5+5). Gain: new place +0.0836, place with 9 +0.0254, place with 2 +0.0574.
