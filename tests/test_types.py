"""Tests for vardax._src._types."""

import pytest


class TestBatch1D:
    def test_fields(self, batch_1d):
        assert hasattr(batch_1d, "input")
        assert hasattr(batch_1d, "mask")
        assert hasattr(batch_1d, "target")

    def test_shapes_consistent(self, batch_1d):
        assert batch_1d.input.shape == batch_1d.mask.shape
        assert batch_1d.input.shape == batch_1d.target.shape

    def test_is_pytree(self, batch_1d):
        # Batch1D is now an eqx.Module (a JAX pytree, not a NamedTuple).
        import jax

        leaves = jax.tree_util.tree_leaves(batch_1d)
        assert len(leaves) == 3


class TestBatch2D:
    def test_fields(self, batch_2d):
        assert hasattr(batch_2d, "input")
        assert hasattr(batch_2d, "mask")
        assert hasattr(batch_2d, "target")

    def test_shapes_consistent(self, batch_2d):
        assert batch_2d.input.shape == batch_2d.mask.shape
        assert batch_2d.input.shape == batch_2d.target.shape

    def test_ndim(self, batch_2d):
        assert batch_2d.input.ndim == 4


class TestBatch2DMultivar:
    @pytest.mark.slow
    def test_ndim(self, batch_2d_multivar):
        assert batch_2d_multivar.input.ndim == 5

    def test_channel_dim(self, batch_2d_multivar):
        # (B, T, C, H, W) — C is index 2
        assert batch_2d_multivar.input.shape[2] == 2
