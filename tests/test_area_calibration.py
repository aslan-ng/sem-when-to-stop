import numpy as np

from sem_stop.area_calibration import (
    AreaCalibrator, CalibrationExample, blend, fit_components, pixel_metrics,
)


def test_locked_views_keep_original_weighting():
    scores = np.array([0.6, 0.2, 0.8, 0.4])[:, None, None]
    np.testing.assert_allclose(blend(scores, "bse"), 0.2)
    np.testing.assert_allclose(blend(scores, "se"), 0.6)
    np.testing.assert_allclose(blend(scores, "dual"), 0.55)


def test_area_and_mask_outputs_are_distinct():
    y = np.array([[True, True, False, False], [True, False, False, False]])
    scores = np.repeat(np.where(y, 0.7, 0.3)[None, ...], 4, axis=0)
    example = CalibrationExample(scores - 0.5, scores, y)
    indices = [np.arange(y.size)]
    fit = AreaCalibrator([example], indices, "dual")
    calibrated = [m(p) for m, p in zip(fit_components([example], indices), scores, strict=True)]
    pred = {key: (x, mask, p) for key, x, mask, p in fit.predictions(
        blend(example.margins, "dual"), blend(scores, "dual"), blend(calibrated, "dual"), "dual"
    )}
    assert pred["hard_reference"][0] == y.mean()
    assert pred["soft_platt"][1] is None
    assert np.all((0 <= pred["soft_platt"][2]) & (pred["soft_platt"][2] <= 1))
    assert pred["soft_raw"][0] != pred["hard_reference"][0]


def test_reliability_bin_totals_and_exact_scores():
    p = np.array([[0.0, 0.5, 1.0]])
    y = np.array([[False, True, True]])
    result = pixel_metrics(p, y)
    assert sum(x["count"] for x in result["bins"]) == 3
    assert sum(x["positive_count"] for x in result["bins"]) == 2
    assert result["brier"] == 0.25 / 3
    assert result["ece10"] == 0.5 / 3
