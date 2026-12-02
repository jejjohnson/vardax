"""The documented ``vardax.adapters`` import path works."""

from __future__ import annotations

import importlib

import jax
import jax.numpy as jnp
import pytest

import vardax as vdx


def _model():
    return vdx.FourDVarNet1D(
        state_dim=4,
        n_time=3,
        latent_dim=2,
        hidden_dim=3,
        n_solver_steps=1,
        key=jax.random.PRNGKey(0),
    )


def _batch(target, n=1):
    return vdx.Batch1D(
        input=jnp.zeros((n, 3, 4)), mask=jnp.ones((n, 3, 4)), target=target
    )


def test_recon_task_is_the_training_loss():
    pipekit_train = importlib.import_module("vardax.adapters.pipekit_train")
    batch = _batch(jnp.ones((1, 3, 4)))
    loss, metrics = pipekit_train.ReconTask().loss_fn(
        _model(), (batch, batch.target), None
    )
    assert jnp.allclose(loss, vdx.train_loss_fn(_model(), batch))
    assert jnp.allclose(metrics["loss"], loss)


def test_recon_task_needs_a_target():
    pipekit_train = importlib.import_module("vardax.adapters.pipekit_train")
    batch = _batch(None)
    with pytest.raises(vdx.MissingInputError, match="target"):
        pipekit_train.ReconTask().loss_fn(_model(), (batch, None), None)


def test_a_model_trains_in_a_training_loop():
    pt = pytest.importorskip("pipekit_train")
    equinox_backend = pytest.importorskip("pipekit_train.backends.equinox")
    target = jax.random.normal(jax.random.PRNGKey(1), (8, 3, 4))
    batch = vdx.Batch1D(input=target, mask=jnp.ones_like(target), target=target)
    history = pt.History()
    trained, _ = pt.TrainingLoop(
        equinox_backend.EquinoxModelOp(_model()),
        pt.ArrayDataset(batch, batch.target),
        task=importlib.import_module("vardax.adapters.pipekit_train").ReconTask(),
        optimizer_config={"name": "adam", "lr": 1e-2},
        max_steps=20,
        batch_size=4,
        callbacks=(history,),
    ).run()
    _, losses = history.series("loss")
    assert len(losses) == 20
    assert losses[-1] < losses[0]
    assert isinstance(trained.module, vdx.FourDVarNet1D)
