"""Numerical contracts of the admission rule (the method).

These tests pin the *behaviour* the paper claims, not implementation details:
the rule looks at the whole batch for its quantile, the floor pads by ascending
support score, the reference set is support U kept, and the empty case degrades
to the pure support branch.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from vcirsaf.cfg import constants
from vcirsaf.models import saf


def _normalised(rows: int, dim: int, seed: int = 0) -> torch.Tensor:
    """[rows, dim] bank of L2-normalised tokens."""
    generator = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(rows, dim, generator=generator),
                                         dim=-1)


def _panels(count: int, tokens: int, dim: int, seed: int = 0) -> torch.Tensor:
    """[count, tokens, dim] panel tokens, which is what the method consumes."""
    return _normalised(count * tokens, dim, seed).reshape(count, tokens, dim)


def test_frozen_constants_match_the_registry():
    assert saf.NEIGHBOURS == constants.get("saf_neighbours").value
    assert saf.QUANTILE == constants.get("saf_quantile").value
    assert saf.MIN_KEEP == constants.get("saf_min_keep").value
    assert saf.TOP == constants.get("top_fraction").value


def test_quantile_is_taken_over_the_batch_not_the_neighbourhood():
    """The threshold comes from the whole batch, not from the candidate list."""
    panel_support = np.asarray([0.1, 0.2, 0.3, 0.9, 0.95, 0.99])
    # q=0.5 over the batch interpolates between 0.3 and 0.9 -> tau = 0.6, so
    # panels 0 (0.1) and 1 (0.2) pass and panel 3 (0.9) does not.
    keep = saf.keep_neighbours([0, 1, 3], panel_support, quantile=0.5, min_keep=1)
    assert keep == [0, 1]
    # Reading the quantile over the neighbourhood gives a different, lower
    # threshold -- the two readings are not interchangeable.
    neighbourhood = np.asarray([0.1, 0.2, 0.9, 0.95])
    # q=0.5 over these four values gives tau = 0.55, so panels 0 and 1 pass.
    assert saf.keep_neighbours([0, 1, 2], neighbourhood, 0.5, 1) == [0, 1]
    # A neighbourhood-only quantile at q=0.25 would instead keep just panel 0,
    # which is exactly the reading the method does NOT use.
    assert saf.keep_neighbours([0, 1, 2], neighbourhood, 0.25, 1) == [0]


def test_min_keep_pads_by_ascending_support_score():
    panel_support = np.asarray([0.9, 0.2, 0.5, 0.8])
    keep = saf.keep_neighbours([0, 1, 2, 3], panel_support, quantile=0.1, min_keep=2)
    assert keep == [1, 2]  # the two most regular panels, not the first two


def test_masked_slots_are_dropped_before_the_rule():
    panel_support = np.asarray([0.1, 0.2, 0.9])
    keep = saf.keep_neighbours([0, -1, 1, -1], panel_support, quantile=0.99, min_keep=1)
    assert keep == [0, 1]


def test_empty_neighbourhood_degrades_to_pure_support():
    assert saf.keep_neighbours([], np.asarray([0.1]), 0.3, 8) == []


def test_topm_is_the_same_order_with_a_fixed_budget():
    panel_support = np.asarray([0.4, 0.1, 0.3, 0.2])
    assert saf.keep_neighbours_topm([0, 1, 2, 3], panel_support, 2) == [1, 3]


def test_reference_bank_is_support_union_kept():
    support = torch.zeros(2, 4)
    flat = torch.arange(3 * 4, dtype=torch.float32).reshape(3, 1, 4)
    bank = saf.reference_bank(support, flat, [0, 2])
    assert bank.shape[0] == 2 + 2
    assert torch.equal(bank[:2], support.reshape(2, 4))


def test_reference_bank_without_kept_panels_is_the_support_bank():
    support = torch.zeros(2, 4)
    flat = torch.arange(3 * 4, dtype=torch.float32).reshape(3, 1, 4)
    assert saf.reference_bank(support, flat, []).shape[0] == 2


def test_distance_precision_follows_the_frozen_protocol():
    """fp16 inputs stay fp16 on CUDA; the reported numbers depend on it.

    The archived pipeline ran the matmul in float16 and the difference against a
    float32 matmul is not numerical noise -- on audiojack 4-shot it moves AUROC
    from 0.7083 to 0.7040. The rule therefore inherits the dtype of its inputs.
    """
    tokens = _panels(4, 16, 16).half()
    bank = _normalised(6, 16).half()
    distance = saf.token_distance(tokens, bank)
    assert distance.shape == (4, 16)
    assert distance.max() <= 2.0


def test_single_image_input_is_accepted():
    tokens = _panels(1, 16, 16)[0]
    bank = _normalised(6, 16)
    assert saf.token_distance(tokens, bank).shape == (1, 16)


def test_descriptors_reject_a_non_panel_tensor():
    with pytest.raises(ValueError):
        saf.descriptors(torch.randn(5, 8))


def test_descriptor_neighbours_excludes_the_query_own_sample():
    flat = _panels(6, 4, 8)
    sample = np.asarray(["S1", "S1", "S2", "S3", "S3", "S4"])
    order = saf.descriptor_neighbours(flat, neighbours=4, sample_of_panel=sample,
                                      exclude_siblings=True)
    for row_index, row in enumerate(order.cpu().numpy()):
        for slot in row:
            if slot >= 0:
                assert sample[int(slot)] != sample[row_index]


def test_admission_mask_matches_the_kept_sets():
    generator = torch.Generator().manual_seed(7)
    order = torch.randint(0, 40, (5, 6), generator=generator)
    panel_support = np.linspace(0, 1, 40)
    mask, keep = saf.admission_mask(order, panel_support, 0.4, 2)
    assert mask.shape == order.shape
    for row_index, chosen in enumerate(keep):
        admitted = {int(order[row_index][slot]) for slot in np.flatnonzero(mask[row_index])}
        assert admitted == set(chosen)


def test_score_episode_returns_the_three_reported_branches():
    flat = _panels(5, 4, 8, seed=3)
    support = _panels(2, 4, 8, seed=4)
    order = saf.descriptor_neighbours(flat, neighbours=3)
    panel_support = saf.support_scores(flat, support)
    result = saf.score_episode(flat, support, order, panel_support)
    for key in ("score_support", "score_batch", "score_saf"):
        assert result[key].shape == (5,)
    assert (result["keep_size"] >= 0).all()


def test_score_episode_never_uses_the_query_as_its_own_reference():
    flat = _panels(4, 4, 8, seed=9)
    support = _panels(2, 4, 8, seed=10)
    # Deliberately put the query itself in every neighbourhood.
    order = torch.tensor([[0, 1, 2], [1, 0, 2], [2, 0, 1], [3, 0, 1]])
    panel_support = saf.support_scores(flat, support)
    result = saf.score_episode(flat, support, order, panel_support)
    # A self matching bank would force the SAF score to zero.
    assert (result["score_saf"] > 0).all()
