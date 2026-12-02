# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.0
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 07 — Prior Pre-training for Lorenz-63
#
# This notebook demonstrates a two-stage training strategy for 4DVarNet:
#
# **Stage 1 — Autoencoder pre-training:**
# Minimise the reconstruction loss $\|x - \varphi(x)\|^2$ on clean L63
# trajectories to obtain a good prior without any observation masking.
#
# **Stage 2 — End-to-end fine-tuning:**
# Initialise `FourDVarNet1D` with the pre-trained prior weights and fine-tune
# end-to-end on the partially-observed reconstruction task.
#
# We then compare learning curves and final reconstruction quality against
# training from scratch (no pre-training).

# %%
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import equinox as eqx
from pipekit_train import ArrayDataset, History, TrainingLoop
from pipekit_train.backends.equinox import EquinoxModelOp

from vardax import (
    BilinAEPrior1D,
    FourDVarNet1D,
)
from vardax._src.utils.dynamical_systems import simulate_lorenz63
from vardax.adapters.pipekit_train import PriorTask, ReconTask
from vardax._src.utils.patches import trajectory_to_xr_dataset, extract_patches
from vardax._src.utils.masks import regular_mask
from vardax._src.utils.noise import add_gaussian_noise
from vardax._src.utils.preprocessing import xr_to_batch1d
from vardax._src.utils.standardize import compute_scaler_params, apply_standardization

# %% [markdown]
# ## 1. Simulate L63 and prepare data

# %%
key = jax.random.PRNGKey(0)
time_coords, states = simulate_lorenz63(
    key, sigma=10.0, rho=28.0, beta=8.0 / 3.0, dt=0.01, n_steps=5000, n_burn_in=1000
)
ds = trajectory_to_xr_dataset(states, time_coords, feature_names=["X", "Y", "Z"])
# Split the trajectory in time *before* cutting windows, so no window
# straddles the boundary: windows drawn at random from one trajectory and
# split afterwards would leak test timesteps into the training set.
n_time = ds.sizes["time"]
ds_train = extract_patches(ds.isel(time=slice(0, int(0.8 * n_time))), n_patches=160, n_timesteps=20, seed=42)
ds_test = extract_patches(ds.isel(time=slice(int(0.8 * n_time), None)), n_patches=40, n_timesteps=20, seed=43)
ds_train = regular_mask(ds_train, variable="state", obs_interval=2)
ds_test = regular_mask(ds_test, variable="state", obs_interval=2)
ds_train = add_gaussian_noise(ds_train, variable="state", sigma=0.5, seed=0, name="obs")
ds_test = add_gaussian_noise(ds_test, variable="state", sigma=0.5, seed=1, name="obs")
mean, std = compute_scaler_params(ds_train, variable="state", mask_variable="mask")
ds_train = apply_standardization(ds_train, variables=["state", "obs"], mean=mean, std=std)
ds_test = apply_standardization(ds_test, variables=["state", "obs"], mean=mean, std=std)

batch_train = xr_to_batch1d(ds_train, state_var="state", obs_var="obs", mask_var="mask")
batch_test = xr_to_batch1d(ds_test, state_var="state", obs_var="obs", mask_var="mask")
print(f"Train: {batch_train.input.shape}, Test: {batch_test.input.shape}")

# %% [markdown]
# ## 2. Stage 1 — Pre-train the prior as an autoencoder
#
# Minimise $\|x - \varphi(x)\|^2$ on clean (unmasked) state trajectories.

# %%
# (NNX removed in Epic 0 — vardax is now equinox-native)

B, T, N = batch_train.input.shape
prior = BilinAEPrior1D(state_dim=N, latent_dim=8, n_time=T, key=jax.random.PRNGKey(10))

# θ̂_φ = argmin_θ mean((x − φ_θ(x))²) on clean windows, 300 Adam steps on mini-batches of 16
pretrain_history = History()
pretrained, _ = TrainingLoop(
    EquinoxModelOp(prior),
    ArrayDataset(batch_train.target, batch_train.target),
    task=PriorTask(),
    optimizer_config={"name": "adam", "lr": 1e-3},
    max_steps=300,
    batch_size=16,
    callbacks=(pretrain_history,),
).run()
prior = pretrained.module
pretrain_losses = pretrain_history.series("loss")[1]
print(f"Pre-train final loss: {pretrain_losses[-1]:.6f}")

# %% [markdown]
# ## 3. Stage 2a — Fine-tune with pre-trained prior

# %%
model_pretrained = FourDVarNet1D(
    state_dim=N, n_time=T, latent_dim=8, hidden_dim=16, n_solver_steps=10,
    key=jax.random.PRNGKey(1),
)

# Copy pre-trained prior weights into the model's prior sub-module.
# In Equinox, replace the prior subtree in-place with the pre-trained one.
model_pretrained = eqx.tree_at(lambda m: m.prior, model_pretrained, prior)

# %% [markdown]
# ## 4. Stage 2b — Train from scratch (no pre-training)

# %%
model_scratch = FourDVarNet1D(
    state_dim=N, n_time=T, latent_dim=8, hidden_dim=16, n_solver_steps=10,
    key=jax.random.PRNGKey(1),
)

# %% [markdown]
# Train both models end-to-end for the same number of steps.

# %%
N_FINETUNE = 200  # Adam steps on mini-batches of 16 windows, the same for both


def finetune(model):
    """θ̂ = argmin_θ mean((x̂_θ(y, m) − x)²) from ``model``; returns the model and its history."""
    history = History()
    trained, _ = TrainingLoop(
        EquinoxModelOp(model),
        ArrayDataset(batch_train, batch_train.target),
        task=ReconTask(),
        optimizer_config={"name": "adam", "lr": 1e-3},
        max_steps=N_FINETUNE,
        batch_size=16,
        callbacks=(history,),
    ).run()
    return trained.module, history


model_pretrained, history_pretrained = finetune(model_pretrained)
model_scratch, history_scratch = finetune(model_scratch)

# %% [markdown]
# ## 4. Compare learning curves and reconstruction quality

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Learning curves
axes[0].semilogy(*history_pretrained.series("loss"), label="Pre-trained prior")
axes[0].semilogy(*history_scratch.series("loss"), label="From scratch")
axes[0].set_xlabel("Step")
axes[0].set_ylabel("Train loss")
axes[0].set_title("Learning curves")
axes[0].legend()

# Final test MSE
out_pretrained = model_pretrained(batch_test)
out_scratch = model_scratch(batch_test)
target = batch_test.target
mse_pretrained = float(jnp.mean((out_pretrained - target) ** 2))
mse_scratch = float(jnp.mean((out_scratch - target) ** 2))

bars = axes[1].bar(
    ["Pre-trained prior", "From scratch"],
    [mse_pretrained, mse_scratch],
    color=["#77dd77", "#aec6cf"],
)
axes[1].set_ylabel("Test MSE")
axes[1].set_title("Reconstruction quality")
for bar, val in zip(bars, [mse_pretrained, mse_scratch]):
    axes[1].text(
        bar.get_x() + bar.get_width() / 2.0,
        bar.get_height() * 1.01,
        f"{val:.4f}",
        ha="center",
        va="bottom",
    )

plt.tight_layout()
plt.show()
print(f"Pre-trained MSE: {mse_pretrained:.4f}  |  From-scratch MSE: {mse_scratch:.4f}")
