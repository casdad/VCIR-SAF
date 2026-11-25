"""SAF: support-anchored filtering of the in-batch reference bank.

This module is the paper's method. The rule decides *which batch panels may
enter the reference set*; scoring is the standard nearest-neighbour statistic.

For a query panel i with its n descriptor-nearest batch panels N(i) (the query's
own physical sample excluded):

1. score every test panel against the support bank, a_j = s_sup(j);
2. tau = quantile({a_j : j in batch}, q);
3. keep {j in N(i) : a_j <= tau}, padded to min_keep by ascending a_j when the
   quantile retains too few;
4. reference R(i) = support panels U kept;
5. score i against R(i) with the host statistic.

There is deliberately no gate, no query-level weight and no interpolation
exponent: the only tunable quantity is one within-batch quantile q (with a floor
m). When q is too small the rule degrades to the pure support branch; when it is
too large it degrades to support U all neighbours. Both directions stay inside
the two known branches, which is why the rule cannot invert a strong branch the
way a mis-estimated weight can.

Frozen constants live in vcirsaf.cfg.constants; this module implements the rule
and never selects a constant against an outcome.
"""
from __future__ import annotations

import numpy as np
import torch

from ..cfg import constants

NEIGHBOURS = int(constants.get("saf_neighbours").value)
QUANTILE = float(constants.get("saf_quantile").value)
MIN_KEEP = int(constants.get("saf_min_keep").value)
TOP = float(constants.get("top_fraction").value)


def descriptors(flat: torch.Tensor) -> torch.Tensor:
    """[N, P, D] -> [N, D] L2-normalised mean patch-token descriptor (Eq. 2)."""
    if flat.dim() != 3:
        raise ValueError("expected panel tokens [N, P, D], got %s"
                         % (tuple(flat.shape),))
    return torch.nn.functional.normalize(
        torch.nn.functional.normalize(flat, dim=-1).mean(dim=1), dim=-1)


def descriptor_neighbours(flat: torch.Tensor, neighbours: int = NEIGHBOURS,
                          sample_of_panel: np.ndarray | None = None,
                          exclude_siblings: bool = True) -> torch.Tensor:
    """Build the query-conditioned candidate pool N(i) (section 3.3).

    sample_of_panel[i] is the physical sample panel i belongs to. With
    exclude_siblings the panels of the query's own physical sample are excluded,
    so a multi-view query never uses its own other views as a reference. When a
    row has fewer than n admissible panels the missing slots are -1 and the
    admission rule drops them (no back-filling, as in the paper).
    """
    descriptor = descriptors(flat)
    similarity = descriptor @ descriptor.T
    if sample_of_panel is None:
        similarity.fill_diagonal_(-2.0)
    elif exclude_siblings:
        own = torch.from_numpy(
            sample_of_panel[:, None] == sample_of_panel[None, :]).to(similarity.device)
        similarity = similarity.masked_fill(own, -2.0)
    else:
        similarity.fill_diagonal_(-2.0)
    width = min(neighbours, max(1, similarity.shape[1] - 1))
    order = torch.topk(similarity, width, dim=1).indices
    # A masked slot can survive topk when the row has fewer admissible panels
    # than width; mark it so it can never be used as a reference index.
    order = torch.where(similarity.gather(1, order) <= -1.5,
                        torch.full_like(order, -1), order)
    del similarity, descriptor
    return order


def top_fraction_mean(distance: torch.Tensor, top: float = TOP) -> np.ndarray:
    """Eq. 5: mean of the largest top fraction of the per-token distances."""
    count = max(1, int(round(distance.shape[1] * top)))
    return distance.topk(count, dim=1).values.mean(dim=1).float().cpu().numpy()


def token_distance(tokens: torch.Tensor, bank: torch.Tensor,
                   chunk_q: int = 32, chunk_b: int = 8192) -> torch.Tensor:
    """Eq. 4: [N, P] minimum cosine distance from each token to the bank.

    bank is [M, D] (flat). The bank is streamed in blocks so a 600-panel batch
    against a 40-panel neighbour bank never materialises the full [N, P, M]
    tensor.

    Precision is part of the protocol: the reported numbers were produced with
    float16 token caches and a float16 matmul (CUDA only). The float32 path gives
    a systematically different score (0.7040 vs 0.7083 on audiojack 4-shot), so
    the dtype is fixed here rather than left to the caller -- see
    tests/test_saf.py::test_distance_precision_matches_the_frozen_protocol.
    """
    # Accept a single image ([P, D]) as well as a batch ([N, P, D]).
    if tokens.dim() == 2:
        tokens = tokens.unsqueeze(0)
    half = tokens.dtype == torch.float16 and tokens.is_cuda
    dtype = torch.float16 if half else torch.float32
    tokens = tokens.to(dtype)
    bank = bank.to(dtype)
    best = torch.full((tokens.shape[0], tokens.shape[1]), 2.0,
                      device=tokens.device, dtype=dtype)
    for start in range(0, tokens.shape[0], chunk_q):
        block = tokens[start:start + chunk_q]
        local = torch.full((block.shape[0], block.shape[1]), 2.0,
                           device=tokens.device, dtype=dtype)
        for bstart in range(0, bank.shape[0], chunk_b):
            piece = bank[bstart:bstart + chunk_b]
            distance = 1.0 - torch.einsum("bpd,cd->bpc", block, piece)
            local = torch.minimum(local, distance.min(dim=2).values)
            del distance
        best[start:start + chunk_q] = local
    return best


def support_scores(flat: torch.Tensor, support_flat: torch.Tensor,
                   top: float = TOP) -> np.ndarray:
    """Eq. 3-4 against the support bank: the per-panel regularity score a_j."""
    query = torch.nn.functional.normalize(flat, dim=-1)
    bank = support_flat.reshape(-1, support_flat.shape[-1])
    return top_fraction_mean(token_distance(query, bank), top)


def keep_neighbours(neighbours, panel_support: np.ndarray,
                    quantile: float = QUANTILE,
                    min_keep: int = MIN_KEEP) -> list[int]:
    """Eq. 6: apply the admission rule to one query's neighbourhood.

    panel_support is indexed by panel, so the quantile is taken over the whole
    batch, not over the neighbourhood: that is what makes the threshold a
    within-batch relative quantity with no cross-domain scalar in it. Entries
    -1 (masked slots) are dropped before the rule runs.
    """
    neighbours = [int(j) for j in neighbours if int(j) >= 0]
    if not neighbours:
        return []
    threshold = float(np.quantile(panel_support, quantile))
    keep = [j for j in neighbours if panel_support[j] <= threshold]
    if len(keep) < min_keep:
        keep = sorted(neighbours, key=lambda j: panel_support[j])[:min_keep]
    return keep


def keep_neighbours_topm(neighbours, panel_support: np.ndarray,
                         top_m: int = MIN_KEEP) -> list[int]:
    """The fixed-budget instance of the same ranking rule (no quantile).

    Sorting by support compatibility and taking the top_m smallest is the same
    admission order; only the budget differs. The paper reports this as an
    equal-budget control, not as a second method (section 5.4, supplement S2).
    """
    neighbours = [int(j) for j in neighbours if int(j) >= 0]
    if not neighbours:
        return []
    return sorted(neighbours, key=lambda j: panel_support[j])[:top_m]


def reference_bank(support_flat: torch.Tensor, flat: torch.Tensor,
                   keep: list[int]) -> torch.Tensor:
    """Eq. 7: support U kept as one [M, D] token bank."""
    support = support_flat.reshape(-1, support_flat.shape[-1])
    if keep:
        extra = flat[torch.as_tensor(keep, device=flat.device)].reshape(
            -1, flat.shape[-1])
        return torch.cat([support, extra], dim=0)
    return support


def score_bank(flat: torch.Tensor, bank: torch.Tensor, top: float = TOP) -> np.ndarray:
    """Eq. 5 against an arbitrary reference bank (the host statistic)."""
    query = torch.nn.functional.normalize(flat, dim=-1)
    bank = torch.nn.functional.normalize(bank, dim=-1).reshape(-1, bank.shape[-1])
    return top_fraction_mean(token_distance(query, bank), top)


def admission_mask(order: torch.Tensor, panel_support: np.ndarray,
                   quantile: float = QUANTILE, min_keep: int = MIN_KEEP,
                   rule: str = "quantile") -> tuple[np.ndarray, list[list[int]]]:
    """The admission rule as a boolean [N, n] mask over the neighbour slots.

    Returns (mask, keep) so a driver that also needs the identity of the admitted
    panels (purity, defect leakage, new-view share) does not re-run the rule.
    """
    order_np = order.cpu().numpy()
    n, width = order_np.shape
    mask = np.zeros((n, width), dtype=bool)
    keep: list[list[int]] = []
    for i, row in enumerate(order_np):
        candidates = [int(j) for j in row if j >= 0]
        if rule == "quantile":
            chosen = keep_neighbours(candidates, panel_support, quantile, min_keep)
        elif rule == "topm":
            chosen = keep_neighbours_topm(candidates, panel_support, min_keep)
        else:
            raise ValueError(f"unknown admission rule: {rule!r}")
        keep.append(chosen)
        chosen_set = set(chosen)
        for slot, panel in enumerate(row):
            if int(panel) >= 0 and int(panel) in chosen_set:
                mask[i, slot] = True
    return mask, keep


def score_episode(flat: torch.Tensor, support_flat: torch.Tensor,
                  order: torch.Tensor, panel_support: np.ndarray,
                  quantile: float = QUANTILE, min_keep: int = MIN_KEEP,
                  rule: str = "quantile") -> dict:
    """Score one episode batch with VCIR-SAF.

    Returns the branches the paper reports plus the admission diagnostics:
    score_support (pure support), score_batch (all candidates, i.e. the
    no-filter union), score_saf (the method), the per-query keep sizes and the
    fallback rate (how often the floor, not the quantile, set the budget).
    """
    mask, keep = admission_mask(order, panel_support, quantile, min_keep, rule)
    # A reference bank may never contain the query itself. The drivers already
    # exclude it through descriptor_neighbours; this guard keeps the public
    # function safe when it is called with an arbitrary index matrix.
    keep = [[int(j) for j in row if int(j) >= 0 and int(j) != i]
            for i, row in enumerate(keep)]
    mask = np.zeros(order.shape, dtype=bool)
    for i, row in enumerate(order.cpu().numpy()):
        chosen = set(keep[i])
        for slot, panel in enumerate(row):
            if int(panel) >= 0 and int(panel) in chosen:
                mask[i, slot] = True
    support_bank = support_flat.reshape(-1, support_flat.shape[-1])
    score_support = score_bank(flat, support_bank)
    # The no-filter branch is also self-excluded: scoring a query against a bank
    # containing its own tokens would trivially return zero.
    query = torch.nn.functional.normalize(flat, dim=-1)
    count = flat.shape[0]
    score_batch = np.empty(count, dtype=np.float64)
    score_saf = np.empty(count, dtype=np.float64)
    for i in range(count):
        others = torch.cat([flat[:i], flat[i + 1:]], dim=0)
        score_batch[i] = score_bank(flat[i:i + 1], others)[0]
        bank = reference_bank(support_flat, flat, keep[i])
        distance = token_distance(query[i:i + 1],
                                  torch.nn.functional.normalize(bank, dim=-1))
        score_saf[i] = top_fraction_mean(distance)[0]
    threshold = float(np.quantile(panel_support, quantile))
    passed = np.asarray([
        len([j for j in row if int(j) >= 0 and panel_support[int(j)] <= threshold])
        for row in order.cpu().numpy()], dtype=np.int64)
    return {
        "score_support": score_support,
        "score_batch": score_batch,
        "score_saf": score_saf,
        "mask": mask,
        "keep": keep,
        "keep_size": np.asarray([len(k) for k in keep], dtype=np.int64),
        "fallback": passed < min_keep,
        "panel_support": np.asarray(panel_support, dtype=np.float64),
    }
