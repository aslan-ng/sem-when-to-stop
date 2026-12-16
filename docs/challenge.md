# Challenge: Know when to stop

**Scientific question.** Can a microscopy workflow measure eutectic-carbide area fraction reliably, identify when a cheap view is inadequate, and improve its decision using an additional recorded observation?

**Input.** An initially available short-dwell BSE image of one region. Through the replay API, a method may request a high-dwell BSE or complementary SE image. Public training data include annotations; labels of the held-out specimen are for evaluation only.

**Output.** A fraction in [0,1], optionally a segmentation, a confidence/reliability score, and a decision to accept, acquire or abstain. Store the complete acquisition sequence and cumulative proxy cost.

**Success.** A demonstrably useful error–cost–coverage tradeoff compared with training mean, always-low, always-high and equal-budget random-upgrade controls. Report area-fraction MAE in percentage points, segmentation IoU when available, accepted coverage, wrong stops, and per-specimen performance. A method should recognize difficult cases, not merely discard nearly everything.

**Starter scope.** Three specimen-held-out folds, a common 1024-pixel crop, and two BSE observations. Extension ideas: detector fusion; calibration using training specimens; image quality versus predictive uncertainty; generalization to new specimen states; error decomposition into phase-boundary and bulk mistakes. Keep all tuning within the training specimens. Expanding to other microscopes/voltages is an extension requiring a new split/manifest.

**Baseline results.** The starter quality gate does not beat random upgrades. Improving segmentation and confidence across specimens is the first challenge; use the recorded views to investigate whether a better method can choose useful additional images. See the [baseline comparison](baseline-results.md).

**Limits.** Public labels are approximate microstructure references, not perfect physical truth. There are only three specimens. Replay omits microscope overhead, registration costs, simultaneous-detector behavior, drift and specimen damage. Its cost is a numeric dwell-based proxy on the registered crop, never a measured electron dose or real acquisition time.
