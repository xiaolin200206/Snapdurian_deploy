# Validation on the official out-of-distribution locations

Design SHA-256: 62569fc8d3c4ca661804d03a65be9720aaab4ceaa03e7be52b6dc17da12cd803. 32 targets, 30 sources.

## Primary tests (97.5% intervals, because there are two)

| Quantity | Mean [interval] | Over |
|---|---|---|
| H1: new_site - old_same, main animal group | +0.0210 [+0.0090, +0.0339] | 252 pairs |
| H2: source chosen from five named photographs - random source | +0.0072 [-0.0007, +0.0152] | 32 targets |

Main animal group: 21 sources and 12 targets (3, 27, 57, 101, 120, 260, 270, 289, 301, 309, 311, 320).
H1 with any one target left out: +0.0192 to +0.0239.

## Behind H1 (95% intervals; pairs that share an animal unless stated)

| Quantity | Mean [interval] | Over |
|---|---|---|
| swap, main group | +0.0310 [+0.0190, +0.0439] | 252 pairs |
| new_site, main group | +0.0303 [+0.0186, +0.0422] | 252 pairs |
| old_same, main group | +0.0093 [+0.0016, +0.0174] | 252 pairs |
| new_site - old_same, main group | +0.0210 [+0.0105, +0.0322] | 252 pairs |
| swap, other groups | +0.0045 [-0.0019, +0.0134] | 73 pairs |
| new_site, other groups | +0.0047 [-0.0016, +0.0136] | 73 pairs |
| old_same, other groups | +0.0087 [+0.0007, +0.0210] | 73 pairs |
| new_site - old_same, other groups | -0.0040 [-0.0117, +0.0027] | 73 pairs |
| swap, all targets | +0.0251 [+0.0145, +0.0361] | 325 pairs |
| new_site, all targets | +0.0246 [+0.0143, +0.0350] | 325 pairs |
| old_same, all targets | +0.0092 [+0.0031, +0.0157] | 325 pairs |
| new_site - old_same, all targets | +0.0154 [+0.0056, +0.0245] | 325 pairs |
| swap, all targets, every pair | +0.0075 [+0.0027, +0.0131] | 960 pairs |
| new_site, all targets, every pair | +0.0073 [+0.0027, +0.0126] | 960 pairs |
| old_same, all targets, every pair | +0.0024 [+0.0000, +0.0050] | 960 pairs |
| new_site - old_same, all targets, every pair | +0.0049 [+0.0013, +0.0092] | 960 pairs |
| new_site - old_same, main group, sources with few shared bursts | +0.0250 [+0.0122, +0.0380] | 144 pairs |

## Behind H2 (95% intervals)

| Quantity | Mean [interval] | Over |
|---|---|---|
| random source | +0.0075 [+0.0027, +0.0123] | 32 targets |
| five named photographs | +0.0147 [+0.0058, +0.0237] | 32 targets |
| five photographs, visual similarity only | +0.0188 [+0.0041, +0.0336] | 32 targets |
| all core animals of the target known | +0.0260 [+0.0125, +0.0395] | 32 targets |
| always location 2 | +0.0192 [+0.0059, +0.0324] | 32 targets |
| best source in hindsight | +0.0510 [+0.0336, +0.0685] | 32 targets |
| five named photographs - random source of the same animal group | -0.0009 [-0.0084, +0.0065] | 26 targets |
| visual similarity - random | +0.0113 [-0.0008, +0.0234] | 32 targets |
| five named photographs - always location 2 | -0.0044 [-0.0161, +0.0073] | 32 targets |
| H2 in the main group | +0.0086 [-0.0081, +0.0254] | 12 targets |
| H2 in the other groups | +0.0064 [-0.0001, +0.0128] | 20 targets |
| H2 on split val | +0.0060 [-0.0084, +0.0205] | 13 targets |
| H2 on split test | +0.0080 [+0.0005, +0.0155] | 19 targets |
| H2 where a source has a previewed animal | +0.0072 [+0.0003, +0.0141] | 32 targets |

## Pre-specified reading

**H1 CONFIRMED: images from a new location beat old images of the same species in the main animal group.**

**H2 NOT CONFIRMED: the interval includes zero.**
