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
# # 03 — 4DVarNet End-to-End on Lorenz-63
#
# Demonstrates end-to-end training of `FourDVarNet1D` on simulated
# Lorenz-63 windows with pipekit-train's `TrainingLoop`, with train and
# validation learning curves.

# %%
# (NNX removed in Epic 0 — vardax is now equinox-native)
import jax
import matplotlib.pyplot as plt
from pipekit_train import ArrayDataset, History, TrainingLoop
from pipekit_train.backends.equinox import EquinoxModelOp

from vardax import FourDVarNet1D, simulate_lorenz63
from vardax._src.utils.masks import regular_mask
from vardax._src.utils.noise import add_gaussian_noise
from vardax._src.utils.patches import extract_patches, trajectory_to_xr_dataset
from vardax._src.utils.preprocessing import xr_to_batch1d
from vardax._src.utils.standardize import apply_standardization, compute_scaler_params
from vardax.adapters.pipekit_train import ReconTask

# %% [markdown]
# ## Generate training data
#
# Lorenz-63 windows from the simulator, split in time before patch
# extraction (so no window straddles the train/validation boundary), masked
# every other step, with Gaussian observation noise, and standardised with
# the training statistics. Each split becomes a pipekit-train `ArrayDataset`,
# one row per window, which the loop shuffles into mini-batches.

# %%
key = jax.random.PRNGKey(0)
time_coords, states = simulate_lorenz63(
    key, sigma=10.0, rho=28.0, beta=8.0 / 3.0, dt=0.01, n_steps=5000, n_burn_in=1000
)
ds = trajectory_to_xr_dataset(states, time_coords, feature_names=["X", "Y", "Z"])
n_time = ds.sizes["time"]
ds_train = extract_patches(ds.isel(time=slice(0, int(0.8 * n_time))), n_patches=80, n_timesteps=20, seed=42)
ds_val = extract_patches(ds.isel(time=slice(int(0.8 * n_time), None)), n_patches=24, n_timesteps=20, seed=43)
ds_train = regular_mask(ds_train, variable="state", obs_interval=2)
ds_val = regular_mask(ds_val, variable="state", obs_interval=2)
ds_train = add_gaussian_noise(ds_train, variable="state", sigma=0.5, seed=0, name="obs")
ds_val = add_gaussian_noise(ds_val, variable="state", sigma=0.5, seed=1, name="obs")
mean, std = compute_scaler_params(ds_train, variable="state", mask_variable="mask")
ds_train = apply_standardization(ds_train, variables=["state", "obs"], mean=mean, std=std)
ds_val = apply_standardization(ds_val, variables=["state", "obs"], mean=mean, std=std)

batch_train = xr_to_batch1d(ds_train, state_var="state", obs_var="obs", mask_var="mask")
batch_val = xr_to_batch1d(ds_val, state_var="state", obs_var="obs", mask_var="mask")

train_set = ArrayDataset(batch_train, batch_train.target)
val_set = ArrayDataset(batch_val, batch_val.target, split="val")
print(f"train: {len(train_set)} windows of {batch_train.input.shape[1:]}, val: {len(val_set)} windows")

# %% [markdown]
# ## Define and train model

# %%
model = FourDVarNet1D(
    state_dim=3,
    n_time=20,
    latent_dim=8,
    hidden_dim=16,
    n_solver_steps=5,
    key=jax.random.PRNGKey(1),
)

# θ̂ = argmin_θ mean((x̂_θ(y, m) − x)²), by Adam on mini-batches of 8 windows
BATCH, N_EPOCHS = 8, 10
steps_per_epoch = len(train_set) // BATCH
history = History()
trained, artifact = TrainingLoop(
    EquinoxModelOp(model),
    train_set,
    val_dataset=val_set,
    task=ReconTask(),
    optimizer_config={"name": "adam", "lr": 1e-3},
    max_steps=N_EPOCHS * steps_per_epoch,
    batch_size=BATCH,
    eval_every_n_steps=steps_per_epoch,
    log_every_n_steps=steps_per_epoch,
    callbacks=(history,),
).run()
model = trained.module
print(f"{artifact.backend_info['final_step']} steps, final validation MSE {artifact.backend_info['final_eval_metrics']['loss']:.4f}")

# %% [markdown]
# ## Plot learning curves

# %%
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(*history.series("loss"), label="Train (per step)", alpha=0.6)
ax.plot(*history.series("loss", split="eval"), "o-", label="Val (per epoch)")
ax.set_xlabel("Step")
ax.set_ylabel("MSE")
ax.set_title("4DVarNet Learning Curves (L63)")
ax.legend()
plt.tight_layout()
plt.show()
