# %% [markdown]
# # Section 3: Models
# Every model predicts a star rating (1–5) for a (user, recipe) pair. Each one is given a different
# kind of information, so comparing them answers our question: **what predicts a rating, the recipe or the reviewer?**
#
# | # | Model | Uses |
# |---|---|---|
# | 0 | Global mean (baseline) | nothing |
# | 1 | Linear regression | recipe features (nutrition, cook time, # steps, # ingredients) |
# | 2 | User mean | the reviewer's rating history |
# | 2b | Recipe mean | the recipe's rating history |
# | 3 | Bias model | reviewer + recipe history |
# | 4 | Latent factor model | reviewer + recipe history + taste matching |
#
# All models are fit on **train**, hyperparameters (λ, and k for the latent factor model) are picked
# on **validation**, and **test** is used once at the end. Predictions are clipped to [1, 5].

# %%
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

SEED = 158
QUICK = False   # True = small hyperparameter grids, for a fast check

# Load Person 2's splits and recipe features (works from any folder inside the repo)
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "person2-data-eda").is_dir())
P2 = ROOT / "person2-data-eda" / "outputs"
OUT_DIR = ROOT / "person3-modeling" / "outputs"     # results for Person 4
FIG_DIR = ROOT / "person3-modeling" / "figures"     # plots for the slides
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(P2 / "splits" / "train.csv")
val = pd.read_csv(P2 / "splits" / "val.csv")
test = pd.read_csv(P2 / "splits" / "test.csv")
recipes = pd.read_csv(P2 / "recipe_features.csv").set_index("recipe_id")
print(f"train {len(train):,} | val {len(val):,} | test {len(test):,} | global mean {train['rating'].mean():.3f}")

# Same plot style as Section 2
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
    "axes.titleweight": "bold", "xtick.color": GRAY, "ytick.color": GRAY,
})

def mse(y, pred): return float(np.mean((y - pred) ** 2))
def mae(y, pred): return float(np.mean(np.abs(y - pred)))
def clip(pred): return np.clip(pred, 1, 5)

def predict(m, split):
    """Clipped predictions of model m on an encoded split (u, i, y, d)."""
    u, i, _, d = split
    return clip(m.predict(u, i, d))

# %% [markdown]
# **Indexing.** Users and recipes are numbered 0..n-1 using the training set only. A user or recipe that
# never appears in training gets index n, which always holds zeros, so the model falls back on what it
# does know. (All val/test users are in training, but ~13% of val/test recipes are not.)

# %%
user_index = {u: k for k, u in enumerate(train["user_id"].unique())}
recipe_index = {r: k for k, r in enumerate(train["recipe_id"].unique())}
n_users, n_recipes = len(user_index), len(recipe_index)

def encode(d):
    """(user index, recipe index, rating, original rows) for one split."""
    u = d["user_id"].map(user_index).fillna(n_users).astype(np.int64).to_numpy()
    i = d["recipe_id"].map(recipe_index).fillna(n_recipes).astype(np.int64).to_numpy()
    return u, i, d["rating"].to_numpy(dtype=float), d

tr, va, te = encode(train), encode(val), encode(test)

# %% [markdown]
# ## 3.1 Model definitions
# Each model has `fit(u, i, y, d)` on training data and `predict(u, i, d)` for any split.

# %%
class GlobalMean:
    """Model 0: predict the average training rating for everyone."""
    name, uses = "0 Global mean", "nothing"

    def fit(self, u, i, y, d):
        self.alpha = y.mean()
        return self

    def predict(self, u, i, d):
        return np.full(len(u), self.alpha)


class LinearRegressionRecipe:
    """Model 1: ridge regression on recipe features only. It never sees who is rating.
    Features are skewed with huge outliers (cook times up to 2 billion minutes), so we
    take log(1 + x) and standardize before fitting."""
    name, uses = "1 Linear regression", "recipe features"
    feature_cols = ["calories", "total_fat", "sugar", "sodium", "protein", "sat_fat", "carbs",
                    "prop_fat", "minutes", "n_steps", "n_ingredients"]

    def __init__(self, lam=1.0):
        self.lam = lam

    def _X(self, d):
        X = recipes.reindex(d["recipe_id"].to_numpy())[self.feature_cols].fillna(self.medians)
        return np.log1p(X.clip(lower=0).to_numpy())

    def fit(self, u, i, y, d):
        self.medians = recipes[self.feature_cols].median()
        X = self._X(d)
        self.scaler = StandardScaler().fit(X)
        self.model = Ridge(alpha=self.lam).fit(self.scaler.transform(X), y)
        return self

    def predict(self, u, i, d):
        return self.model.predict(self.scaler.transform(self._X(d)))

    def coefficients(self):
        return pd.Series(self.model.coef_, index=self.feature_cols).round(4)


class ShrunkMean:
    """Models 2 / 2b: each user's (or recipe's) average rating, pulled toward the global mean:
        pred = (sum of ratings + lam * alpha) / (count + lam)
    lam = 0 is the plain average (Person 1's baseline). A larger lam trusts entities with few ratings less."""

    def __init__(self, by, lam=0.0):
        self.by, self.lam = by, lam
        self.name = "2 User mean" if by == "user" else "2b Recipe mean"
        self.uses = "reviewer history" if by == "user" else "recipe history"

    def fit(self, u, i, y, d):
        key, n = (u, n_users) if self.by == "user" else (i, n_recipes)
        self.alpha = y.mean()
        sums = np.bincount(key, weights=y, minlength=n)
        counts = np.bincount(key, minlength=n)
        self.means = np.append((sums + self.lam * self.alpha) / (counts + self.lam), self.alpha)
        return self

    def predict(self, u, i, d):
        return self.means[u if self.by == "user" else i]


class BiasModel:
    """Model 3: pred = alpha + b_u + b_i
    Minimizes  sum (r - alpha - b_u - b_i)^2 + lam * (sum b_u^2 + sum b_i^2)
    with the alternating closed-form updates from lecture (each step is exact given the others)."""
    name, uses = "3 Bias model", "reviewer + recipe history"

    def __init__(self, lam=5.0, iters=100, tol=1e-7):
        self.lam, self.iters, self.tol = lam, iters, tol

    def fit(self, u, i, y, d):
        count_u = np.bincount(u, minlength=n_users)
        count_i = np.bincount(i, minlength=n_recipes)
        bu, bi = np.zeros(n_users), np.zeros(n_recipes)
        prev = np.inf
        for _ in range(self.iters):
            alpha = np.mean(y - bu[u] - bi[i])
            bu = np.bincount(u, weights=y - alpha - bi[i], minlength=n_users) / (self.lam + count_u)
            bi = np.bincount(i, weights=y - alpha - bu[u], minlength=n_recipes) / (self.lam + count_i)
            loss = np.sum((y - alpha - bu[u] - bi[i]) ** 2) + self.lam * (bu @ bu + bi @ bi)
            if prev - loss < self.tol * prev:   # stop once the objective stops improving
                break
            prev = loss
        self.alpha = alpha
        self.bu, self.bi = np.append(bu, 0.0), np.append(bi, 0.0)   # unseen -> 0
        return self

    def predict(self, u, i, d):
        return self.alpha + self.bu[u] + self.bi[i]


def ridge_per_entity(key, n, X, t, reg):
    """For every user (or recipe) e, solve the small ridge regression
        min_theta  sum over e's ratings of (t - X theta)^2 + sum_p reg[p] * theta_p^2
    for all of them at once: build each X^T X and X^T t with bincount, then one batched solve."""
    dim = X.shape[1]
    A, b = np.empty((n, dim, dim)), np.empty((n, dim))
    for p in range(dim):
        b[:, p] = np.bincount(key, weights=X[:, p] * t, minlength=n)
        for q in range(p, dim):
            A[:, p, q] = A[:, q, p] = np.bincount(key, weights=X[:, p] * X[:, q], minlength=n)
    A[:, np.arange(dim), np.arange(dim)] += reg
    return np.linalg.solve(A, b[..., None])[..., 0]


class LatentFactorModel:
    """Model 4: pred = alpha + b_u + b_i + g_u . g_i   (g = k-dimensional "taste" vectors)
    Minimizes  sum (r - pred)^2 + lam_b * (sum b^2) + lam_g * (sum |g|^2)
    with alternating least squares: holding the recipes fixed, each user's (b_u, g_u) is an exact
    ridge regression, then the other way round. With k = 0 this is exactly the bias model, so the
    gap between models 3 and 4 is what taste matching adds. Keeps the iteration with the best val MSE."""
    name, uses = "4 Latent factor model", "reviewer + recipe history + taste matching"

    def __init__(self, k=5, lam_g=20.0, lam_b=6.0, iters=15):
        self.k, self.lam_g, self.lam_b, self.iters = k, lam_g, lam_b, iters

    def _store(self, alpha, bu, bi, gu, gi):
        zero = np.zeros((1, self.k))   # extra row for unseen users / recipes
        self.alpha = alpha
        self.bu, self.bi = np.append(bu, 0.0), np.append(bi, 0.0)
        self.gu, self.gi = np.vstack([gu, zero]), np.vstack([gi, zero])

    def fit(self, u, i, y, d, val=None):
        rng = np.random.default_rng(SEED)
        reg = np.array([self.lam_b] + [self.lam_g] * self.k)
        alpha, bi = y.mean(), np.zeros(n_recipes)
        gi = 0.1 * rng.standard_normal((n_recipes, self.k))   # small random start
        best = np.inf
        for it in range(self.iters):
            theta = ridge_per_entity(u, n_users, np.column_stack([np.ones(len(u)), gi[i]]), y - alpha - bi[i], reg)
            bu, gu = theta[:, 0], theta[:, 1:]
            theta = ridge_per_entity(i, n_recipes, np.column_stack([np.ones(len(i)), gu[u]]), y - alpha - bu[u], reg)
            bi, gi = theta[:, 0], theta[:, 1:]
            alpha = np.mean(y - bu[u] - bi[i] - np.einsum("nk,nk->n", gu[u], gi[i]))
            self._store(alpha, bu, bi, gu, gi)
            if val is not None:
                v = mse(val[2], predict(self, val))
                if v < best:
                    best, self.best_iter = v, it + 1
                    saved = (self.alpha, self.bu, self.bi, self.gu, self.gi)
        if val is not None:
            self.alpha, self.bu, self.bi, self.gu, self.gi = saved
        return self

    def predict(self, u, i, d):
        return self.alpha + self.bu[u] + self.bi[i] + np.einsum("nk,nk->n", self.gu[u], self.gi[i])

# %% [markdown]
# ## 3.2 Tuning on validation
# For each model we try a grid of hyperparameters, fit on train, and keep the one with the lowest
# validation MSE. The latent factor model reuses the bias model's λ for its bias terms, so the only
# new things it tunes are the number of taste dimensions k and their penalty λ_g.

# %%
if QUICK:
    grids = dict(lr=[1, 100], mean=[0, 5], bias=[3, 6], lfm=[dict(k=5, lam_g=20)])
else:
    grids = dict(lr=[0.1, 1, 10, 100, 1000],
                 mean=[0, 1, 2, 5, 10, 20],
                 bias=[1, 2, 3, 4, 5, 6, 8, 10, 15, 20],
                 lfm=[dict(k=k, lam_g=l) for k in (2, 5, 10) for l in (5, 10, 20, 50)])

tuning_log = []
def tune(label, make, grid, needs_val=False):
    best_v, best_p, best_m = np.inf, None, None
    for params in grid:
        t0 = time.time()
        m = make(**params)
        m.fit(*tr, val=va) if needs_val else m.fit(*tr)
        v = mse(va[2], predict(m, va))
        tuning_log.append({"model": label, **params, "val_mse": v})
        print(f"  {label} {params}: val MSE {v:.4f} ({time.time() - t0:.1f}s)")
        if v < best_v:
            best_v, best_p, best_m = v, params, m
    print(f"  -> best: {best_p}\n")
    return best_m, best_p

models, best_params = {}, {}
models["0"] = GlobalMean().fit(*tr)
models["1"], best_params["linear_regression"] = tune(
    "1 Linear regression", lambda lam: LinearRegressionRecipe(lam), [dict(lam=l) for l in grids["lr"]])
models["2"], best_params["user_mean"] = tune(
    "2 User mean", lambda lam: ShrunkMean("user", lam), [dict(lam=l) for l in grids["mean"]])
models["2b"], best_params["recipe_mean"] = tune(
    "2b Recipe mean", lambda lam: ShrunkMean("recipe", lam), [dict(lam=l) for l in grids["mean"]])
models["3"], best_params["bias_model"] = tune(
    "3 Bias model", lambda lam: BiasModel(lam), [dict(lam=l) for l in grids["bias"]])
lam_b = best_params["bias_model"]["lam"]
models["4"], p = tune(
    "4 Latent factor model", lambda k, lam_g: LatentFactorModel(k, lam_g, lam_b), grids["lfm"], needs_val=True)
best_params["latent_factor_model"] = {**p, "lam_b": lam_b, "best_iteration": models["4"].best_iter}

# %% [markdown]
# ## 3.3 Results

# %%
rows, test_preds = [], {}
for m in models.values():
    pv, pt = predict(m, va), predict(m, te)
    test_preds[m.name] = pt
    rows.append({"model": m.name, "uses": m.uses,
                 "val MSE": mse(va[2], pv), "val MAE": mae(va[2], pv),
                 "test MSE": mse(te[2], pt), "test MAE": mae(te[2], pt)})
results = pd.DataFrame(rows).set_index("model")
baseline = results.loc["0 Global mean", "test MSE"]
results["test MSE % better than baseline"] = 100 * (baseline - results["test MSE"]) / baseline
print(results.round(4).to_string())
print("\nLinear regression weights (standardized log features):")
print(models["1"].coefficients().to_string())

# %% [markdown]
# **Tuning plot** (for the slides): validation MSE as each model's hyperparameters change.

# %%
log = pd.DataFrame(tuning_log)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")

ax = axes[0]
for label, color in [("2 User mean", BLUE), ("2b Recipe mean", ORANGE)]:
    d = log[log["model"] == label]
    ax.plot(d["lam"], d["val_mse"], marker="o", color=color, label=label[2:].strip())
d = log[log["model"] == "3 Bias model"]
ax.plot(d["lam"], d["val_mse"], marker="o", color="#191919", label="Bias model")
ax.set(title="Regularization strength λ", xlabel="λ", ylabel="Validation MSE")
ax.legend(frameon=False, fontsize=9)

ax = axes[1]
d = log[log["model"] == "4 Latent factor model"]
if "k" in d:
    for (k, g), shade in zip(d.groupby("k"), [ORANGE, BLUE, "#191919"]):
        ax.plot(g["lam_g"], g["val_mse"], marker="o", color=shade, label=f"k = {int(k)}")
    ax.set_xscale("log")
    ax.set_xticks(sorted(d["lam_g"].unique()), [f"{v:g}" for v in sorted(d["lam_g"].unique())])
ax.axhline(results.loc["3 Bias model", "val MSE"], color=GRAY, linestyle="--", linewidth=1, label="Bias model (k = 0)")
ax.set(title="Latent factor model", xlabel="λ_g (penalty on taste vectors)", ylabel="Validation MSE")
ax.legend(frameon=False, fontsize=9)
fig.savefig(FIG_DIR / "1_tuning.png", bbox_inches="tight", dpi=150)
plt.show()

# %% [markdown]
# **Saved for Person 4** (`person3-modeling/outputs/`):
# - `results.csv`: val/test MSE and MAE for every model
# - `tuning.csv`, `best_params.json`: every hyperparameter tried and the ones chosen
# - `test_predictions.csv`: each model's prediction for every test rating, plus how many training ratings
#   that user and recipe have (for the error-by-activity plot)

# %%
results.to_csv(OUT_DIR / "results.csv")
log.to_csv(OUT_DIR / "tuning.csv", index=False)
with open(OUT_DIR / "best_params.json", "w") as f:
    json.dump(best_params, f, indent=2, default=float)

preds = test[["user_id", "recipe_id", "rating"]].copy()
preds["user_train_count"] = preds["user_id"].map(train["user_id"].value_counts()).fillna(0).astype(int)
preds["recipe_train_count"] = preds["recipe_id"].map(train["recipe_id"].value_counts()).fillna(0).astype(int)
for name, p in test_preds.items():
    preds["pred_" + name.split(" ", 1)[1].lower().replace(" ", "_")] = p.round(4)
preds.to_csv(OUT_DIR / "test_predictions.csv", index=False)
print("Saved results to", OUT_DIR)

# %% [markdown]
# ## 3.4 Model choices, advantages and disadvantages
# (Numbers are test MSE from 3.3; the global-mean baseline is 0.417.)
#
# **Linear regression (recipe features only).** Tests whether *what's in the recipe* explains its rating.
# We use ridge regression on log-transformed, standardized features because nutrition values are skewed
# and highly correlated with each other (Section 2.7).
# - Advantages: works for any recipe, even one with no ratings yet; the weights are easy to read.
# - Disadvantages: barely beats the baseline (0.4% better). It predicts nearly the same rating for every
#   recipe, because recipe content has almost no relationship with rating (Section 2.6). It also can't
#   tell a harsh reviewer from a generous one.
#
# **User mean and recipe mean (history only).** The simplest way to use rating history from one side.
# We shrink each average toward the global mean (λ), so a user or recipe with 1–2 ratings isn't trusted
# as much as one with 100.
# - Advantages: fast, no training loop, and shrinkage helps (λ = 5 for users, λ = 10 for recipes beat the
#   plain averages in the baselines).
# - Disadvantages: each one ignores the other side. User mean is far stronger (12.3% better than baseline
#   vs. 2.7% for recipe mean): users have many ratings each (≥ 5 by construction), while the median recipe
#   has only 2.
#
# **Bias model (reviewer + recipe history).** `alpha + b_u + b_i` combines both sides: how generous the
# reviewer is and how good the recipe is, each relative to the average. Fit with the alternating closed-form
# updates from lecture; λ = 6 chosen on validation.
# - Advantages: best model (15.0% better than baseline); exact, fast updates (about a second); every
#   parameter has a clear meaning.
# - Disadvantages: assumes everyone agrees on which recipes are good; it can't capture that one person
#   loves spicy food and another doesn't. For recipes not in training it can only use the reviewer's bias.
#
# **Latent factor model (+ taste matching).** Adds a k-dimensional "taste" vector per user and per recipe,
# so a rating can be higher when the two match. We fit it with alternating least squares (each half-step
# is an exact ridge regression, so there's no learning rate to tune), reusing the bias model's λ.
# - Advantages: the most expressive model, and the standard approach in recommender systems.
#   With k = 0 it is exactly the bias model, so it can't be worse in principle.
# - Disadvantages: on this data the taste vectors add nothing: the best setting (k = 10, λ_g = 50) scores the
#   same as the bias model (0.3540 vs. 0.3539). With little regularization the vectors overfit; with
#   enough to stop that they shrink toward zero (tuning plot, right). Reasons: 76% of ratings are 5 stars,
#   so there's little variation left to explain once you know the reviewer and recipe biases, and most recipes
#   have too few ratings to learn a taste vector. It's also slower and harder to interpret.
#
# **Takeaway for our question:** reviewer history alone gets 12.3% of the improvement; adding recipe
# history brings it to 15.0%; recipe content adds essentially nothing. **The reviewer predicts the rating
# far better than the recipe.**
