# Measurement experiment · 0.2.0

## Design fixed before scoring the new methods

Compare against the completed v0.1.0 runs. The earlier results motivated
this experiment, so the three public specimens remain exploratory evidence.
Keep every crop of each held-out specimen out of all training and calibration.

- Preserve the official folds, crop, 5 pp tolerance, charged initial low BSE,
  10.5 µs/pixel extra budget, temperature 0, seed 17 and six agent steps.
  Run the deterministic policy and both local Qwen 3.5 sizes with and without
  acquired images. Use the same prompt and settings within each pair.
- Retain fitted and Otsu segmentation. Add a local mean threshold blended
  equally with Otsu (65-pixel window) and a two-component diagonal Gaussian
  mixture on smoothed intensity and local texture (20 EM iterations).
  Use the training-fitted Otsu polarity for the two new methods. Use
  one-pixel Gaussian smoothing, a 9-pixel local standard deviation and
  perturb normalized intensity by ±0.04 for sensitivity.
- Cross-fit all candidates in each training pair. Train on one specimen and
  predict the other, then swap. Retain only numerical descriptors and errors.
  Refit segmentation on both training specimens for the outer evaluation.
- Find the three nearest cross-fitted regions using training-standardized
  descriptors of acquired views (intensity variation, noise, fractions,
  sensitivity, component density, largest component share, boundary density
  and disagreement). Include paired fraction differences only for acquired
  views. Compare the same three neighbors for all candidate actions.
- Report mean absolute error and count within tolerance for each method and
  view among those neighbors. Rank by mean loss (absolute error plus a
  5 pp penalty for a miss). Forecast an acquisition by comparing the best
  mean loss on that view with the best currently available mean loss.
  Use training outcomes only. Do not take a separate oracle minimum per ROI.
- The deterministic policy accepts the lowest-loss current candidate with
  at least two hits and nonzero contrast. Otherwise buy the largest positive
  forecast gain per unit cost, or abstain if none exists. The agent can
  choose its own action based on the same evidence. No global spread veto.
- Report actual cost, coverage, accepted macro MAE, IoU and wrong stops.
  Separately audit candidate availability at fixed inputs after decisions.
  Never pass evaluation-only diagnostics to policies. Keep all outcomes,
  including failures and zero-coverage folds.
