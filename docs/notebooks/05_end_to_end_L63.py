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
# # 05 — End-to-End Lorenz-63 Pipeline
#
# This notebook demonstrates the full data-preprocessing and training pipeline
# for 4DVarNet on the Lorenz-63 attractor, using the functional utilities in
# `vardax._src.utils`.
#
# **Pipeline overview:**
# 1. Simulate L63 with Diffrax
# 2. Build an xarray Dataset and extract patches
# 3. Add observation masks and Gaussian noise
# 4. Train/test split in time (before patch extraction)
# 5. Standardize
# 6. Convert to `Batch1D`
# 7. Visualize raw data
# 8. Train `FourDVarNet1D`
# 9. Evaluate and visualize reconstruction

# %%
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from pipekit_train import ArrayDataset, History, TrainingLoop
from pipekit_train.backends.equinox import EquinoxModelOp

from vardax import FourDVarNet1D
from vardax.adapters.pipekit_train import ReconTask
from vardax._src.utils.dynamical_systems import simulate_lorenz63
from vardax._src.utils.patches import trajectory_to_xr_dataset, extract_patches
from vardax._src.utils.masks import regular_mask
from vardax._src.utils.noise import add_gaussian_noise
from vardax._src.utils.preprocessing import xr_to_batch1d
from vardax._src.utils.standardize import (
    compute_scaler_params,
    apply_standardization,
    inverse_standardization,
)
from vardax._src.utils.viz import (
    plot_3d_attractor,
    plot_state_grid,
    plot_trajectories,
    plot_reconstruction_comparison,
)

# %% [markdown]
# ## 1. Simulate Lorenz-63

# %%
key = jax.random.PRNGKey(0)
time_coords, states = simulate_lorenz63(
    key,
    sigma=10.0,
    rho=28.0,
    beta=8.0 / 3.0,
    dt=0.01,
    n_steps=5000,
    n_burn_in=1000,
)
print(f"states shape: {states.shape}, time range: [{time_coords[0]:.2f}, {time_coords[-1]:.2f}]")

# %% [markdown]
# ## 2. Build xarray Dataset and Extract Patches

# %%
ds = trajectory_to_xr_dataset(states, time_coords, feature_names=["X", "Y", "Z"])
print(ds)

# %% [markdown]
# ## 3. Train/Test Split in Time, Then Extract Patches
#
# The trajectory is split in time *before* cutting windows, so no window
# straddles the boundary. Windows drawn at random from one trajectory and
# split afterwards would leak test timesteps into the training set.

# %%
n_time = ds.sizes["time"]
ds_train = extract_patches(ds.isel(time=slice(0, int(0.8 * n_time))), n_patches=160, n_timesteps=20, seed=42)
ds_test = extract_patches(ds.isel(time=slice(int(0.8 * n_time), None)), n_patches=40, n_timesteps=20, seed=43)
print(f"train patches: {ds_train.sizes['patch']}, test patches: {ds_test.sizes['patch']}")

# %% [markdown]
# ## 4. Add Observation Masks and Gaussian Noise

# %%
ds_train = regular_mask(ds_train, variable="state", obs_interval=2)
ds_test = regular_mask(ds_test, variable="state", obs_interval=2)
ds_train = add_gaussian_noise(ds_train, variable="state", sigma=0.5, seed=0, name="obs")
ds_test = add_gaussian_noise(ds_test, variable="state", sigma=0.5, seed=1, name="obs")
print(ds_train)

# %% [markdown]
# ## 5. Standardize

# %%
mean, std = compute_scaler_params(ds_train, variable="state", mask_variable="mask")
print(f"mean={mean:.4f}, std={std:.4f}")

ds_train = apply_standardization(ds_train, variables=["state", "obs"], mean=mean, std=std)
ds_test = apply_standardization(ds_test, variables=["state", "obs"], mean=mean, std=std)

# %% [markdown]
# ## 6. Convert to Batch1D

# %%
batch_train = xr_to_batch1d(ds_train, state_var="state", obs_var="obs", mask_var="mask")
batch_test = xr_to_batch1d(ds_test, state_var="state", obs_var="obs", mask_var="mask")
print(f"train: input={batch_train.input.shape}, mask={batch_train.mask.shape}, target={batch_train.target.shape}")

# %% [markdown]
# ## 7. Visualize Raw Data

# %%
fig, ax = plot_3d_attractor(states)
ax.set_title("Lorenz-63 Attractor")
plt.tight_layout()
plt.show()

# %%
fig, ax = plot_state_grid(states[:200], time_coords[:200])
ax.set_title("State Hovmöller")
plt.tight_layout()
plt.show()

# %%
fig, ax = plot_trajectories(states[:200], time_coords[:200])
ax.set_title("L63 Trajectories")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 8. Train FourDVarNet1D

# %%
# (NNX removed in Epic 0 — vardax is now equinox-native)

N = batch_train.input.shape[-1]   # 3 (X, Y, Z)
T = batch_train.input.shape[1]    # 20

model = FourDVarNet1D(
    state_dim=N,
    n_time=T,
    latent_dim=8,
    hidden_dim=16,
    n_solver_steps=5,
    key=jax.random.PRNGKey(1),
)

# θ̂ = argmin_θ mean((x̂_θ(y, m) − x)²), 500 Adam steps on mini-batches of 16 windows
history = History()
trained, _ = TrainingLoop(
    EquinoxModelOp(model),
    ArrayDataset(batch_train, batch_train.target),
    task=ReconTask(),
    optimizer_config={"name": "adam", "lr": 1e-3},
    max_steps=500,
    batch_size=16,
    callbacks=(history,),
).run()
model = trained.module
train_losses = history.series("loss")[1]
print(f"final train loss {train_losses[-1]:.4f}")

fig, ax = plt.subplots(figsize=(8, 3))
ax.semilogy(*history.series("loss"))
ax.set_xlabel("Step")
ax.set_ylabel("Train MSE")
ax.set_title("4DVarNet L63 training")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 9. Evaluate and Visualize Reconstruction

# %%
recon = model(batch_test)
gap = 1 - batch_test.mask  # the unobserved steps
print(f"test MSE {float(jnp.mean((recon - batch_test.target) ** 2)):.4f}, on the gaps {float(jnp.sum(gap * (recon - batch_test.target) ** 2) / jnp.sum(gap)):.4f}")

target_np = jnp.array(batch_test.target)
input_np = jnp.array(batch_test.input)
recon_np = jnp.array(recon)

fig, axes = plot_reconstruction_comparison(target_np, input_np, recon_np, mask=batch_test.mask, sample_idx=0)
plt.suptitle("4DVarNet L63 Reconstruction")
plt.show()
