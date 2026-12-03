# iWildCam sequential replication — finetune

- Primary metric: target-core macro recall.
- Edges with positive three-seed mean: **2/2**.
- Mean effect across edges: **+0.0252**.
- Sequence-bootstrap 95% interval for the mean edge effect: **[+0.0136, +0.0387]**.
- Design SHA-256: `c2992ac4c19519feb57c9d4cb8e82b49a651c3465222f62c89e52f7d141398cb`.

The interval resamples camera sequences within each target location and preserves paired baseline/swap predictions. It is descriptive for this locked set of locations; it is not a population-randomized estimate over all possible camera sites.
