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
# # 06 — End-to-End Lorenz-96 Pipeline
#
# This notebook demonstrates the full data-preprocessing and training pipeline
# for 4DVarNet on the Lorenz-96 attractor, using the functional utilities in
# `vardax._src.utils`.
#
# **Pipeline overview:**
# 1. Simulate L96 with Diffrax (N=40, F=8)
# 2. Build an xarray Dataset and extract patches
# 3. Add observation masks and Gaussian noise
# 4. Train/test split in time (before patch extraction) and standardize
# 5. Visualize the L96 attractor (`plot_l96_grid`)
# 6. Train `FourDVarNet1D` (default bilinear autoencoder prior)
# 7. Evaluate and visualize reconstruction

# %%
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from pipekit_train import ArrayDataset, History, TrainingLoop
from pipekit_train.backends.equinox import EquinoxModelOp

from vardax import (
    FourDVarNet1D,
    simulate_lorenz96,
    plot_l96_grid,
    plot_l96_trajectories,
    plot_reconstruction_comparison,
)
from vardax._src.utils.patches import trajectory_to_xr_dataset, extract_patches
from vardax._src.utils.masks import regular_mask
from vardax._src.utils.noise import add_gaussian_noise
from vardax._src.utils.preprocessing import xr_to_batch1d
from vardax.adapters.pipekit_train import ReconTask
from vardax._src.utils.standardize import (
    compute_scaler_params,
    apply_standardization,
    inverse_standardization,
)

# %% [markdown]
# ## 1. Simulate Lorenz-96

# %%
key = jax.random.PRNGKey(0)
N = 40
time_coords, states = simulate_lorenz96(
    key,
    n_sites=N,
    forcing=8.0,
    dt=0.01,
    n_steps=5000,
    n_burn_in=1000,
)
print(f"states shape: {states.shape}, time range: [{time_coords[0]:.2f}, {time_coords[-1]:.2f}]")

# %% [markdown]
# ## 2. Build xarray Dataset and Extract Patches

# %%
ds = trajectory_to_xr_dataset(states, time_coords)
# Split the trajectory in time *before* cutting windows, so no window
# straddles the boundary: windows drawn at random from one trajectory and
# split afterwards would leak test timesteps into the training set.
n_time = ds.sizes["time"]
ds_train = extract_patches(ds.isel(time=slice(0, int(0.8 * n_time))), n_patches=160, n_timesteps=20, seed=42)
ds_test = extract_patches(ds.isel(time=slice(int(0.8 * n_time), None)), n_patches=40, n_timesteps=20, seed=43)
print(ds_train)

# %% [markdown]
# ## 3. Add Observation Masks and Gaussian Noise

# %%
ds_train = regular_mask(ds_train, variable="state", obs_interval=2)
ds_test = regular_mask(ds_test, variable="state", obs_interval=2)
ds_train = add_gaussian_noise(ds_train, variable="state", sigma=0.5, seed=0, name="obs")
ds_test = add_gaussian_noise(ds_test, variable="state", sigma=0.5, seed=1, name="obs")
print(ds_train)

# %% [markdown]
# ## 4. Standardize

# %%
print(f"train patches: {ds_train.sizes['patch']}, test patches: {ds_test.sizes['patch']}")

mean, std = compute_scaler_params(ds_train, variable="state", mask_variable="mask")
print(f"mean={mean:.4f}, std={std:.4f}")

ds_train = apply_standardization(ds_train, variables=["state", "obs"], mean=mean, std=std)
ds_test = apply_standardization(ds_test, variables=["state", "obs"], mean=mean, std=std)

# %% [markdown]
# ## 5. Visualize the L96 Attractor

# %%
fig, ax = plot_l96_grid(states[:500], time_coords[:500])
ax.set_title("Lorenz-96 Space-Time (Hovmöller)")
plt.tight_layout()
plt.show()

# %%
fig, ax = plot_l96_trajectories(states[:500], time_coords[:500], n_vars=5)
ax.set_title("L96 Trajectories (5 variables)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Train FourDVarNet1D
#
# `FourDVarNet1D` builds its own `BilinAEPrior1D` over the flattened
# `(T, N)` window; the per-state `L96Prior` autoencoder targets the
# `(B, N)` seam and is not used here.

# %%
# (NNX removed in Epic 0 — vardax is now equinox-native)

batch_train = xr_to_batch1d(ds_train, state_var="state", obs_var="obs", mask_var="mask")
batch_test = xr_to_batch1d(ds_test, state_var="state", obs_var="obs", mask_var="mask")
print(f"train: input={batch_train.input.shape}, mask={batch_train.mask.shape}, target={batch_train.target.shape}")

# %%
_, T_dim, N_dim = batch_train.input.shape
model = FourDVarNet1D(
    state_dim=N_dim,
    n_time=T_dim,
    latent_dim=16,
    hidden_dim=32,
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
ax.set_title("4DVarNet L96 training")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Evaluate and Visualize Reconstruction

# %%
recon = model(batch_test)
gap = 1 - batch_test.mask  # the unobserved steps
print(f"test MSE {float(jnp.mean((recon - batch_test.target) ** 2)):.4f}, on the gaps {float(jnp.sum(gap * (recon - batch_test.target) ** 2) / jnp.sum(gap)):.4f}")

target_np = jnp.array(batch_test.target)
input_np = jnp.array(batch_test.input)
recon_np = jnp.array(recon)

fig, axes = plot_reconstruction_comparison(target_np, input_np, recon_np, mask=batch_test.mask, sample_idx=0)
plt.suptitle("4DVarNet L96 Reconstruction")
plt.show()
