"""Dataset adapter contracts that do not need the raw images."""
from __future__ import annotations

import numpy as np
import pytest

from vcirsaf import data
from vcirsaf.data import datasets


def test_physical_sample_id_reads_the_real_iad_layout():
    path = "datasets/real_iad/extracted/Real-IAD/usb/OK/S0180/usb_0180_OK_C3.jpg"
    assert datasets.physical_sample_id(path) == "S0180"


def test_physical_sample_id_rejects_an_ambiguous_path():
    with pytest.raises(ValueError):
        datasets.physical_sample_id("datasets/real_iad/usb/OK/usb_OK_C3.jpg")


def test_category_lists_are_unique_and_non_empty():
    categories = datasets.REAL_IAD_CATEGORIES
    assert len(categories) == 18
    assert len(set(categories)) == 18


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError):
        datasets.pools("NoSuchDataset", "bottle")


def test_token_cache_layout_maps_the_archive_names():
    from vcirsaf.engine import episode

    assert episode.TOKENS_LAYOUT["real_iad_qs"] == "anchored_realiad_tokens"
    assert episode.TOKENS_LAYOUT["manta_tiny"] == "manta_adaptive_confirm/tokens"


def test_sample_ids_falls_back_to_the_panel_index():
    from vcirsaf.engine import episode

    ids = episode.sample_ids(["/a/b/c.jpg", "/a/b/S0007/d.jpg"])
    assert ids[0] == "#0"
    assert ids[1] == "S0007"

def test_support_token_cache_rebases_onto_a_moved_data_root(tmp_path):
    """Archived keys are absolute; a relocated dataset must still hit them."""
    import torch
    from pathlib import Path
    from types import SimpleNamespace

    from vcirsaf.engine import episode

    old = ("/old/root/datasets/real_iad/extracted/Real-IAD/audiojack/OK/"
           "S0273/audiojack_0273_OK_C3.jpg")
    archived = {old: np.zeros((4, 8), dtype=np.float16)}
    moved = Path("/new/place/Real-IAD/audiojack/OK/S0273/"
                 "audiojack_0273_OK_C3.jpg")
    case = SimpleNamespace(train_normal=[moved])
    bank = episode.load_support(case, [0], torch.device("cpu"), None, None,
                                {}, archived)
    assert tuple(bank.flat.shape) == (4, 8)
    # An unrelated file must not silently borrow a neighbouring entry:
    # it has to go through a fresh extraction (here a sentinel transform).
    from PIL import Image

    other_path = tmp_path / "other.jpg"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(other_path)

    def sentinel(_image):
        raise RuntimeError("fresh extraction")

    other = SimpleNamespace(train_normal=[other_path])
    with pytest.raises(RuntimeError, match="fresh extraction"):
        episode.load_support(other, [0], torch.device("cpu"), None,
                            sentinel, {}, archived)
