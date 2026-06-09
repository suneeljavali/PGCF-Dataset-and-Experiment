"""Tests for CMSVDDataset and CMSVDSplit."""
import pytest
from pgcf.dataset import CMSVDSplit, CMSVDDataset, PART_NAMES, NUM_PARTS


def test_part_names():
    assert len(PART_NAMES) == 6
    assert "head" in PART_NAMES
    assert "torso" in PART_NAMES


def test_num_parts():
    assert NUM_PARTS == 6


def test_split_missing_data():
    with pytest.raises(FileNotFoundError):
        CMSVDSplit("data/cmsvd/splits_nonexistent", fold=1)


def test_split_fold_range():
    with pytest.raises(AssertionError):
        CMSVDSplit("data/cmsvd/splits", fold=0)
    with pytest.raises(AssertionError):
        CMSVDSplit("data/cmsvd/splits", fold=6)


def test_fold_sizes():
    """Verify expected fold sizes from paper Section 4.2."""
    from pgcf.dataset import CMSVDSplit
    expected = {"train": 5121, "val": 1707, "test": 1707}
    for k, v in expected.items():
        assert CMSVDSplit.FOLD_SIZES[k] == v, f"Fold size mismatch for {k}"


def test_instance_counts():
    """Verify expected per-fold instance counts from Table 2."""
    from pgcf.dataset import CMSVDSplit
    expected = [5423, 5423, 5423, 5423, 5421]
    assert CMSVDSplit.INSTANCE_PER_FOLD == expected
