"""Protocol contracts for the experiment drivers that do not need raw images."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from vcirsaf.engine import crossview, gate, manta, pixel, plugin, robustness
from vcirsaf.engine.pixel import pro_auc


def test_manta_config_has_the_twelve_leaf_classes():
    import yaml

    spec = yaml.safe_load(Path("configs/datasets/manta.yaml").read_text(
        encoding="utf-8"))
    assert len(spec["classes"]) == 12
    assert len(set(spec["classes"])) == 12


def test_manta_scores_are_averaged_per_sample():
    panel = np.arange(10, dtype=np.float32)
    averaged = manta._sample_means(panel, 2)
    assert averaged.shape == (2,)
    assert averaged.tolist() == [2.0, 7.0]


def test_ratio_sweep_uses_a_fixed_300_panel_batch():
    labels = np.asarray([0] * 300 + [1] * 300)
    rng = np.random.default_rng(0)
    subset = robustness.stratified(labels, 0.01, 300, rng)
    assert subset.size == 300
    assert int(labels[subset].sum()) == 3


def test_crossview_batches_share_queries_and_change_only_fillers():
    paths = []
    for index in range(300):
        paths.append(str(Path("normal") / ("N%04d" % index) / "image.jpg"))
    for index in range(100):
        for view in range(3):
            paths.append(str(Path("defect") / ("S%04d" % index)
                             / ("C%d.jpg" % view)))
    scores = {("S%04d" % i): float(i) for i in range(100)}
    normal, query, filler_a, filler_b = crossview._build_batches(
        "synthetic", paths, scores)
    assert len(normal) == 96
    assert len(query) == 32
    assert len(filler_a) == 64
    assert len(filler_b) == 64
    assert len(set(normal)) == 96
    assert len(set(query)) == 32
    assert set(query).isdisjoint(set(normal))


def test_patchcore_style_local_average_keeps_the_token_count():
    tokens = torch.randn(3, 16, 8)
    smoothed = plugin.local_average(tokens)
    assert smoothed.shape == tokens.shape
    assert torch.allclose(smoothed.norm(dim=-1), torch.ones(3, 16), atol=1e-5)


def test_greedy_coreset_returns_the_requested_budget():
    bank = torch.randn(50, 8)
    selected = plugin.greedy_coreset(bank, 10)
    assert selected.shape == (10, 8)


def test_pro_auc_is_high_for_a_mask_matching_the_score():
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 1
    score = mask.astype(np.float64) + np.random.default_rng(0).normal(
        0, 0.01, mask.shape)
    assert pro_auc(score, mask) > 0.9
    assert np.isnan(pro_auc(score, np.zeros_like(mask)))


def test_timing_scores_run_on_cpu_for_all_three_paths():
    from vcirsaf.engine import timing

    torch.manual_seed(0)
    query = torch.nn.functional.normalize(torch.randn(8, 16, 8), dim=-1)
    support = torch.nn.functional.normalize(torch.randn(4, 16, 8), dim=-1)
    paths = ["/tmp/S%04d/img.jpg" % (index // 2) for index in range(8)]
    for method in ("support", "saf", "patchcore"):
        scores = timing._scores(method, query, support, paths, k=2)
        assert scores.shape == (8,)
        assert np.isfinite(scores).all()


def test_random_admission_never_samples_masked_slots():
    order = np.asarray([[0, 1, -1, -1], [2, -1, -1, -1]])
    keep_size = np.asarray([3, 2])
    mask = gate.random_admission_mask(order, keep_size, np.random.default_rng(0))
    assert not mask[0, 2:].any()
    assert not mask[1, 1:].any()
    assert mask[0].sum() == 2
    assert mask[1].sum() == 1


def test_pixel_masks_reject_a_defect_without_ground_truth(tmp_path):
    from PIL import Image

    mask_path = tmp_path / "mask.png"
    Image.fromarray(np.zeros((448, 448), dtype=np.uint8)).save(mask_path)
    image_path = tmp_path / "image.jpg"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image_path)
    index = {str(image_path.resolve()): mask_path}

    def transform(image):
        return np.asarray(image.resize((448, 448)))

    masks = pixel._masks([image_path, image_path], [0, 0], transform, index)
    assert masks.shape == (2, 448, 448)
    other = tmp_path / "other.jpg"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(other)
    with pytest.raises(RuntimeError, match="defect panels"):
        pixel._masks([other], [1], transform, index)
    allowed = pixel._masks([other], [1], transform, index, allow_missing=True)
    assert allowed.shape == (1, 448, 448) and not allowed.any()


def test_six_plus_two_quota_prefers_the_specified_label_counts():
    from vcirsaf.engine import intervention

    labels = np.asarray([0, 0, 0, 0, 1, 1, 1])
    panel = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    chosen, defects = intervention._select(
        np.arange(7), labels, panel, "anchored", np.random.default_rng(0))
    assert defects == 2
    # Only four normal candidates exist, so the quota is 4 normal + 2 defect.
    assert len(chosen) == 6
    assert sum(1 for j in chosen if labels[j] == 1) == 2


def test_gpu_pixel_auroc_matches_sklearn_with_ties():
    torch.manual_seed(0)
    scores = torch.randint(0, 5, (64, 64)).float()
    masks = torch.zeros(64, 64, dtype=torch.bool)
    masks[:16, :] = True
    from vcirsaf.engine.pixel import _pixel_auroc_gpu
    from sklearn.metrics import roc_auc_score

    value = _pixel_auroc_gpu(scores, masks)
    expected = roc_auc_score(masks.reshape(-1).numpy(),
                             scores.reshape(-1).numpy())
    assert abs(value - expected) < 1e-12
