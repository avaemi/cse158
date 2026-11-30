# %% [markdown]
# # Section 4: Evaluation
# We compare every model on the same held-out **test** set. Nothing is re-trained or re-tuned here;
# the test data is only used for final reporting.

# %%
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SEED = 158
N_BOOT = 1000   # number of bootstrap resamples for confidence intervals

# Find the repo root from anywhere inside it, then locate the files we need
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "person3-modeling").is_dir())
SPLITS = ROOT / "person2-data-eda" / "outputs" / "splits"   # train/val/test from Section 2
MODEL_OUT = ROOT / "person3-modeling" / "outputs"           # predictions from Section 3
OUT_DIR = ROOT / "person4-evaluation" / "outputs"
FIG_DIR = ROOT / "person4-evaluation" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Plot style (same as Sections 2 and 3)
BLUE, ORANGE, GRAY = "#257de0", "#f5a35c", "#666666"
PURPLE = "#8e44ad"
GREEN = "#2e9e6b"
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
    "axes.titleweight": "bold", "xtick.color": GRAY, "ytick.color": GRAY,
})

# %% [markdown]
# ## 4.1 Evaluation metrics
# **Task:** predict the star rating (1-5) a user gives a recipe.
#
# - **MSE (primary metric).** This is what our models minimize. It punishes big misses
#   (predicting 5 for a 1-star review) much more than small ones, which is the behavior we want.
# - **MAE (secondary metric).** Easy to read: the average number of stars we are off by.
# - **Why report both?** They can disagree. About 76% of ratings are 5 stars, so "Always 5" is exactly
#   right most of the time (low MAE) but badly wrong on the rest (high MSE). MAE alone would reward a
#   model that ignores users and recipes, so we **rank models by MSE**.
# - **Why not accuracy?** Ratings are ordered. Being off by 1 star is better than being off by 4,
#   but accuracy treats both as equally wrong.
# - **Fair comparison.** Every model is fit on train only, tuned on validation only, and scored on the
#   same test rows. Predictions are clipped to [1, 5].
#
# **Baselines.** We evaluate against one baseline per metric, both computed from the training set only:
# - **MSE baseline: User mean.** Each user's average training rating. It is the strongest simple
#   baseline, so beating it shows that adding recipe information helps.
# - **MAE baseline: Always 5.** Predict 5 stars for every rating.
#
# The Section 3 "tuned" user mean (which shrinks averages toward the overall average)
# is treated as a model, not a baseline, and is labeled "(tuned)".

# %%
# Load the test predictions from Section 3 and the training set from Section 2
preds = pd.read_csv(MODEL_OUT / "test_predictions.csv")
results = pd.read_csv(MODEL_OUT / "results.csv", index_col="model")
train = pd.read_csv(SPLITS / "train.csv")
y = preds["rating"].to_numpy()

# Baseline 1 (MSE): plain user mean from training data.
# Users not seen in training would fall back to the training-set average rating.
user_means = train.groupby("user_id")["rating"].mean()
preds["base_user_mean"] = preds["user_id"].map(user_means).fillna(train["rating"].mean())
# Baseline 2 (MAE): always predict 5 stars
preds["base_always_5"] = 5.0

# Our models: prediction column -> display name
MODELS = {
    "pred_linear_regression": "Linear regression",
    "pred_user_mean": "User mean (tuned)",
    "pred_bias_model": "Bias model",
    "pred_latent_factor_model": "Latent factor model",
}

def mse(y, p): return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))
def mae(y, p): return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))
def sq_err(col): return (y - preds[col].to_numpy()) ** 2      # squared error for each test rating
def abs_err(col): return np.abs(y - preds[col].to_numpy())    # absolute error for each test rating

# The two baseline numbers every model is compared against
BASE_MSE = mse(y, preds["base_user_mean"])
BASE_MAE = mae(y, preds["base_always_5"])
print(f"Test set: {len(preds):,} ratings")
print(f"MSE baseline (User mean):  {BASE_MSE:.4f}")
print(f"MAE baseline (Always 5):   {BASE_MAE:.4f}")

# Sanity check: recomputed scores should match Section 3's saved results
for col, key in [("pred_user_mean", "2 User mean"), ("pred_bias_model", "3 Bias model")]:
    assert abs(mse(y, preds[col]) - results.loc[key, "test MSE"]) < 1e-3, f"{key} does not match results.csv"

# %% [markdown]
# ## 4.2 Results vs. baselines
# Percent improvement = `(baseline - model) / baseline × 100`. Positive means the model beats the
# baseline; negative means it is worse.
# - **MSE** is compared with the User mean baseline.
# - **MAE** is compared with the Always 5 baseline.
#
# In the charts, the orange bar is the baseline and the dotted vertical line extends it across the
# chart. Blue bars to the left of the line beat the baseline.

# %%
# One row per model: its test MSE and MAE, and how they compare with the two baselines
table = pd.DataFrame({
    name: {"test MSE": mse(y, preds[col]), "test MAE": mae(y, preds[col])}
    for col, name in MODELS.items()
}).T
table.index.name = "model"
table["MSE % better than User mean"] = 100 * (BASE_MSE - table["test MSE"]) / BASE_MSE
table["MAE % better than Always 5"] = 100 * (BASE_MAE - table["test MAE"]) / BASE_MAE
print(table.round(4).to_string())

# Bar charts of our models, with the baseline marked by a dotted vertical line
panels = [("test MSE", BASE_MSE, "User mean"),
          ("test MAE", BASE_MAE, "Always 5")]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True, layout="constrained")
for ax, (metric, base_value, base_desc) in zip(axes, panels):
    # Bar is labeled just "Baseline" (orange, top); the legend says which baseline it is
    vals = pd.concat([pd.Series({"Baseline": base_value}), table[metric]])
    colors = [ORANGE] + [BLUE] * len(table)
    bars = ax.barh(vals.index, vals.values, color=colors)
    ax.bar_label(bars, labels=[f"{v:.4f}" for v in vals], padding=3, fontsize=8)
    ax.axvline(base_value, color=ORANGE, linestyle=":", linewidth=2,
               label=f"Baseline: {base_desc} ({base_value:.4f})")
    ax.set(title=f"{metric}", xlim=(0, max(vals.max(), base_value) * 1.18))
    ax.grid(axis="y", visible=False)
    # Legend sits below the chart (outside the plotting area) so it never covers the bars
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
# The y-axis is shared, so invert it once (inverting in each panel would flip it back).
# This puts the baseline at the top and the models in order below it.
axes[0].invert_yaxis()
fig.savefig(FIG_DIR / "1_test_mse_mae.png", bbox_inches="tight", dpi=150)
plt.show()

# %% [markdown]
# **Takeaway (4.2).**
# - **MSE (our primary metric):** our final model, the latent factor model, is about 5.4% better than the
#   User mean baseline (0.3540 vs. 0.3743), along with the bias model (0.3539). The tuned user mean is 2.4%
#   better than the plain user mean, so shrinking toward the global mean helps.
# - **Recipe content alone is not enough:** linear regression, which sees only recipe features, is 10.8%
#   *worse* than the User mean baseline. What is in the recipe tells us less than knowing who the reviewer is.
# - **MAE:** no model beats Always 5 (every model is 27-52% worse). About 76% of test ratings are 5 stars,
#   so always predicting 5 is exactly right on three quarters of the test set (MAE 0.311). Our models
#   predict values like 4.7, which are never exactly right, so they pay a small error on every 5-star
#   rating. MAE is minimized by the *median* (5 stars for almost every user) while MSE is minimized by the
#   *mean*, which is why the two metrics disagree and why we rank by MSE. Always 5 is also a degenerate
#   strategy: it ignores users and recipes and is off by 4 stars on every 1-star review, which MSE punishes.
# - Within our models, MAE and MSE agree on the broad ordering: models that use both reviewer and recipe
#   history are best (0.3958), and linear regression is worst (0.4730).

# %% [markdown]
# ## 4.3 Are the differences real or just noise?
# We resample the test set with replacement 1000 times and recompute the *paired* difference in error
# between the baseline and each model.
#
# - **Gain** = baseline error - model error. Positive = model is better, negative = model is worse.
# - **Verdict** (from the 95% interval of the gain):
#   - **better**: the whole interval is above 0, so the model reliably beats the baseline.
#   - **worse**: the whole interval is below 0, so the model reliably loses to the baseline.
#   - **no clear difference**: the interval includes 0, so the gap could be noise.
#
# Note that an interval that excludes 0 only says the difference is *real*. The sign of the gain
# says which way it goes.

# %%
def paired_ci(err_baseline, err_model):
    """Mean gain (baseline error - model error) and its 95% bootstrap interval."""
    rng = np.random.default_rng(SEED)   # same seed every call, so all comparisons use the same resamples
    gain = err_baseline - err_model
    n = len(gain)
    boot_means = np.array([gain[rng.integers(0, n, n)].mean() for _ in range(N_BOOT)])
    return gain.mean(), *np.percentile(boot_means, [2.5, 97.5])

def verdict(lo, hi):
    """Read the direction of the effect from the interval, not just whether it excludes 0."""
    if lo > 0: return "better"
    if hi < 0: return "worse"
    return "no clear difference"

ci_rows = []
for col, name in MODELS.items():
    mse_gain, mse_lo, mse_hi = paired_ci(sq_err("base_user_mean"), sq_err(col))
    mae_gain, mae_lo, mae_hi = paired_ci(abs_err("base_always_5"), abs_err(col))
    ci_rows.append({
        "model": name,
        "MSE gain vs User mean": round(mse_gain, 4),
        "MSE 95% CI": f"[{mse_lo:.4f}, {mse_hi:.4f}]",
        "MSE verdict": verdict(mse_lo, mse_hi),
        "MAE gain vs Always 5": round(mae_gain, 4),
        "MAE 95% CI": f"[{mae_lo:.4f}, {mae_hi:.4f}]",
        "MAE verdict": verdict(mae_lo, mae_hi),
    })
ci_df = pd.DataFrame(ci_rows).set_index("model")
print(ci_df.to_string())

# One head-to-head MSE comparison between our own models. Unlike the tests above, it has no
# baseline: it asks one specific question from our research.
#   Do taste vectors help?  (latent factor model vs. bias model)
def head_to_head(col_a, col_b, label):
    """Gain of model b over model a (positive = b is better)."""
    m, lo, hi = paired_ci(sq_err(col_a), sq_err(col_b))
    print(f"{label}: gain {m:+.5f}, 95% CI [{lo:.5f}, {hi:.5f}] -> {verdict(lo, hi)}")

print()
head_to_head("pred_bias_model", "pred_latent_factor_model",
             "Latent factor vs. bias model (+ = latent factor better)")

# %% [markdown]
# **Takeaway (4.3).**
# - **The MSE differences are real.** Our final model, the latent factor model, reliably beats the User mean
#   baseline (gain 0.0204, 95% CI [0.0187, 0.0222]), as do the bias model and the tuned user mean. Linear
#   regression reliably loses to it (gain -0.0406, 95% CI [-0.0441, -0.0369]). Every MAE verdict is "worse",
#   consistent with Section 4.2.
# - **Taste vectors add little value on top of the bias model.** The latent factor vs. bias model gain is
#   -0.00007, about 0.02% of the bias model's MSE. With ~84,500 test ratings even a gap this small is
#   detectable, but it is too small to matter in practice: the two models perform essentially the same.
# - **The reviewer matters more than the recipe.** Every model built on reviewer history beats the baseline,
#   while the recipe-only linear regression is reliably worse, which answers our research question.

# %% [markdown]
# ## 4.4 Where do the models fail?
# ### Error by how much history the user or recipe has
# Each test rating is placed in a bin by how many training ratings its user (left) or recipe (right) has.
# We plot the average test MSE in each bin. The recipe bin "0 (unseen)" is the cold-start case:
# those recipes have no training history, so the bias model can only use the user's bias.

# %%
# Columns to plot, with display names and colors: gray for the baseline (dashed so it stands out),
# then purple, orange, blue and green for our models.
# Order: baseline, linear regression, user mean, bias model, latent factor model.
PLOT = {
    "base_user_mean":           ("User mean (baseline)", GRAY,   "--"),
    "pred_linear_regression":   ("Linear regression",    PURPLE, "-"),
    "pred_user_mean":           ("User mean (tuned)",    ORANGE, "-"),
    "pred_bias_model":          ("Bias model",           BLUE,   "-"),
    "pred_latent_factor_model": ("Latent factor model",  GREEN,  "-"),
}

def mse_by_bin(count_col, bins, labels):
    """Average test MSE of each plotted model within each history-size bin."""
    group = pd.cut(preds[count_col], bins, labels=labels)
    out = pd.DataFrame({name: pd.Series(sq_err(col)).groupby(group, observed=True).mean()
                        for col, (name, _, _) in PLOT.items()})
    out["n ratings"] = group.value_counts().reindex(out.index)
    return out

user_tbl = mse_by_bin("user_train_count", [0, 5, 10, 20, 50, np.inf], ["1-5", "6-10", "11-20", "21-50", "50+"])
recipe_tbl = mse_by_bin("recipe_train_count", [-1, 0, 1, 2, 5, 20, np.inf],
                        ["0 (unseen)", "1", "2", "3-5", "6-20", "20+"])
print("MSE by number of the user's training ratings:\n", user_tbl.round(4).to_string())
print("\nMSE by number of the recipe's training ratings:\n", recipe_tbl.round(4).to_string())
print(f"\nShare of test ratings on unseen recipes: {(preds['recipe_train_count'] == 0).mean():.1%}")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True, layout="constrained")
for ax, tbl, title, xlabel in [(axes[0], user_tbl, "MSE by user activity", "User's training ratings"),
                               (axes[1], recipe_tbl, "MSE by recipe popularity", "Recipe's training ratings")]:
    for name, color, style in PLOT.values():
        ax.plot(range(len(tbl)), tbl[name], marker="o", color=color, linestyle=style,
                linewidth=2, markersize=6, label=name)
    ax.set_xticks(range(len(tbl)), tbl.index)
    ax.set(title=title, xlabel=xlabel)
axes[0].set_ylabel("Test MSE")
axes[1].legend(frameon=False, fontsize=8)
fig.savefig(FIG_DIR / "2_error_by_history.png", bbox_inches="tight", dpi=150)
plt.show()

# %% [markdown]
# **Takeaway (error by history).**
# - **User activity:** every model does worse for users with little history (baseline MSE 0.659 for users with
#   1-5 training ratings vs. 0.302 for 50+). The latent factor model is among the best in every bin, and its gain
#   over the baseline is largest where history is thin (0.5438 vs. 0.6587 for 1-5 ratings, about 17% lower, vs.
#   about 3% for 50+), because regularization stops one or two ratings from dominating a user's estimate.
# - **Linear regression** beats the plain user mean only for users with 1-5 ratings (0.5845 vs. 0.6587). A
#   prediction that ignores the reviewer is safer than a noisy average of a few ratings, but it loses once the
#   user's average becomes reliable.
# - **Recipe popularity:** unseen recipes (12.8% of test ratings) are the cold-start case. The latent factor model
#   is only slightly better than the baseline there (0.4780 vs. 0.4872) because it has only the user's side to
#   work with. Its gain is largest for recipes with 20+ ratings (0.3384 vs. 0.3731), where the recipe's
#   parameters are well estimated. Error is lowest for recipes with 6-20 ratings and rises again at 20+ for
#   every model.
# - Linear regression is worse than the baseline in every recipe bin, including unseen recipes (0.5553 vs.
#   0.4872), which is the one case where recipe content could have helped.

# %% [markdown]
# ### Error by true star rating
# Because most ratings are 5 stars, a model can look good by always predicting high.
# Splitting the error by the *true* rating shows whether a model can spot the low ratings.
# The second plot zooms in on 4 and 5 stars, whose errors are too small to read in the first plot.

# %%
by_star = pd.DataFrame({name: pd.Series(sq_err(col)).groupby(y).mean()
                        for col, (name, _, _) in PLOT.items()})
by_star["share of test ratings"] = pd.Series(y).value_counts(normalize=True).sort_index()
by_star.index.name = "true rating"
print(by_star.round(4).to_string())

LIGHT_GRAY = "#7f7f7f"   # lighter gray for the baseline bar
width = 0.16   # five bars per group

# All five star ratings
fig, ax = plt.subplots(figsize=(7, 3.6))
for k, (name, color, _) in enumerate(PLOT.values()):
    ax.bar(np.arange(1, 6) + (k - 2) * width, by_star[name], width=width,
           color=LIGHT_GRAY if color == GRAY else color, label=name)
ax.set(title="Test MSE by true rating", xlabel="True stars", ylabel="MSE", xticks=range(1, 6))
ax.legend(frameon=False, fontsize=8)
fig.savefig(FIG_DIR / "3_error_by_true_rating.png", bbox_inches="tight", dpi=150)
plt.show()

# Zoom in on 4 and 5 stars (too small to read when 1-star errors are included)
fig, ax = plt.subplots(figsize=(7, 3.6))
zoom = by_star.loc[[4, 5]]
for k, (name, color, _) in enumerate(PLOT.values()):
    bars = ax.bar(np.arange(len(zoom)) + (k - 2) * width, zoom[name], width=width,
                  color=LIGHT_GRAY if color == GRAY else color, label=name)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in zoom[name]], padding=2, fontsize=6)
ax.set(title="Test MSE by true rating (4 and 5 stars only)", xlabel="True stars", ylabel="MSE")
ax.set_xticks(range(len(zoom)), [str(s) for s in zoom.index])
ax.legend(frameon=False, fontsize=8)
fig.savefig(FIG_DIR / "3b_error_by_true_rating_4_5.png", bbox_inches="tight", dpi=150)
plt.show()

# %% [markdown]
# **Takeaway (error by true rating).**
# - **The error is dominated by rare low ratings.** The 1-star MSE is about 11-14, vs. about 0.1 for 5-star
#   ratings. 1- and 2-star ratings are only 1.6% of the test set but make up about a third of the latent factor
#   model's total MSE.
# - **No model can spot low ratings.** On 1-star ratings the latent factor model is no better than the User mean
#   baseline (11.34 vs. 11.28), and on 2-star ratings it is only slightly better (5.81 vs. 5.88). All models
#   predict high for nearly everyone, so a 1-star review is a big miss for all of them.
# - **The latent factor model's gains are on the middle ratings:** e.g. 4 stars 0.360 vs. 0.395 for the baseline,
#   and 3 stars 2.11 vs. 2.18.
# - **Linear regression has the lowest 5-star error** (0.098 vs. 0.128 for the baseline) because it ignores the
#   reviewer and mostly predicts values close to the high overall average. It pays for it on low ratings, where
#   it has the highest 1-star error (13.58).

# %% [markdown]
# ## 4.5 Save results

# %%
table.to_csv(OUT_DIR / "final_results.csv")
ci_df.to_csv(OUT_DIR / "bootstrap_ci.csv")
user_tbl.to_csv(OUT_DIR / "error_by_user_activity.csv")
recipe_tbl.to_csv(OUT_DIR / "error_by_recipe_activity.csv")
by_star.to_csv(OUT_DIR / "error_by_true_rating.csv")
print("Saved to", OUT_DIR)
# %%