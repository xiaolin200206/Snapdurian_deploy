# Camera traps, unequal shares, resnet50

Design SHA-256: 8c2892a63aaa90ae455c559dda1e98aeacbcc3d2393de04b86e2d510953f4e45. Predictions SHA-256: dc7a34bc724b4d06c4cbe30270ecf4de2aa60f96c6518ed4971e57be2e652dff. 8 animals, 67 target locations.

## Registered test (97.5% intervals; both must lie above zero)

| Quantity | Predicted before | Measured | Interval over animals | Interval over target locations | Animals above zero |
|---|---|---|---|---|---|
| C1: 6 more bursts from the place with 2, minus from the place with 9 | +0.0594 | +0.0421 | [+0.0194, +0.0648] | [+0.0299, +0.0542] | 8 of 8 |

**C1 CONFIRMED**

## The other predictions (95% intervals, no test)

| Quantity | Predicted before | Measured | Interval over animals | Interval over target locations | Animals above zero |
|---|---|---|---|---|---|
| new place minus place with 9 | +0.0764 | +0.0825 | [+0.0606, +0.1045] | [+0.0718, +0.0930] | 8 of 8 |
| new place minus place with 2 | +0.0170 | +0.0404 | [+0.0209, +0.0600] | [+0.0282, +0.0524] | 8 of 8 |
| archive 5+5+5 minus archive 9+4+2 | +0.0360 | +0.0197 | [-0.0084, +0.0478] | [+0.0085, +0.0303] | 7 of 8 |

Recall before a visit: 0.276 (9+4+2), 0.295 (5+5+5). Gain: new place +0.1160, place with 9 +0.0335, place with 2 +0.0756.
