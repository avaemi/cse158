# %% [markdown]
# # Section 2: Data Cleaning & EDA
# Food.com Recipes and Interactions (Kaggle, Majumder et al. 2019): reviews from 2000–2018.
# We use `RAW_interactions.csv` (user, recipe, date, rating) and `RAW_recipes.csv` (recipe details).
#
# Goal: check whether users rate differently from each other, and whether recipe features relate to ratings.

# %%
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SEED = 158              # fixed seed so the whole team gets the same split
MIN_USER_RATINGS = 5    # minimum ratings per user (see 2.1)

# Find the data/ folder from anywhere in the repo
DATA_DIR = next(p / "data" for p in [Path.cwd(), *Path.cwd().parents]
                if (p / "data" / "RAW_interactions.csv").exists())
# All my outputs go in my own folder
MY_DIR = DATA_DIR.parent / "person2-data-eda"
FIG_DIR = MY_DIR / "figures"            # plots for the slides
OUT_DIR = MY_DIR / "outputs"            # cleaned data for the rest of the team
(OUT_DIR / "splits").mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Plot style
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
    "axes.titleweight": "bold", "xtick.color": GRAY, "ytick.color": GRAY,
})

# %%
interactions = pd.read_csv(DATA_DIR / "RAW_interactions.csv")
recipes = pd.read_csv(DATA_DIR / "RAW_recipes.csv")
print(f"Interactions: {len(interactions):,} | Recipes: {len(recipes):,}")
interactions.head()

# %% [markdown]
# ## 2.1 Data cleaning
# 1. **Remove ratings of 0:** a 0 means a review with no stars, not a real rating.
# 2. **Remove duplicate (user, recipe) pairs:** keep the most recent rating.
# 3. **Keep users with ≥ 5 ratings:** over 70% of users rated only once, so there's no history to learn from.
#    This is the standard "5-core" cutoff (the original paper used 4). We don't filter recipes because most have only 1–2 ratings.

# %%
steps = []
def log_step(name, d):   # track data size after each step
    steps.append({"step": name, "ratings": len(d),
                  "users": d["user_id"].nunique(), "recipes": d["recipe_id"].nunique()})

df = interactions[["user_id", "recipe_id", "date", "rating"]]   # review text not needed
log_step("Raw data", df)

df = df[df["rating"] > 0]
log_step("Remove ratings of 0", df)

# Sort by all three columns so same-day ratings are ordered the same on every computer
df = df.sort_values(["date", "user_id", "recipe_id"]).drop_duplicates(subset=["user_id", "recipe_id"], keep="last")
log_step("Remove duplicates", df)

user_counts = df.groupby("user_id")["rating"].transform("size")
df = df[user_counts >= MIN_USER_RATINGS].reset_index(drop=True)
log_step(f"Users with ≥ {MIN_USER_RATINGS} ratings", df)

pd.DataFrame(steps).set_index("step")

# %% [markdown]
# **Recipe features.** `nutrition` is stored as text: calories, then % daily value of fat, sugar,
# sodium, protein, saturated fat and carbs. We split it into columns and add `prop_fat`
# (share of calories from fat), which describes the type of dish rather than portion size.

# %%
nutrition_cols = ["calories", "total_fat", "sugar", "sodium", "protein", "sat_fat", "carbs"]
nutrition = pd.DataFrame(recipes["nutrition"].apply(ast.literal_eval).tolist(),   # text -> list
                         columns=nutrition_cols, index=recipes.index)

rec = pd.concat([recipes[["id", "minutes", "n_steps", "n_ingredients"]], nutrition], axis=1)
rec = rec.rename(columns={"id": "recipe_id"})

# Fat calories = fat %DV × 78 g (FDA daily value) × 9 cal/g; capped at 1 for bad entries
fat_calories = rec["total_fat"] / 100 * 78 * 9
rec["prop_fat"] = (fat_calories / rec["calories"].replace(0, np.nan)).clip(0, 1).fillna(0)
rec.to_csv(OUT_DIR / "recipe_features.csv", index=False)   # for Person 3's linear regression

df = df.merge(rec, on="recipe_id", how="left")   # add recipe features to each rating

feature_cols = ["calories", "total_fat", "sugar", "sodium", "protein", "prop_fat",
                "minutes", "n_steps", "n_ingredients"]
rec[feature_cols].describe(percentiles=[.1, .5, .9]).T[["10%", "50%", "90%", "max"]].round(2)

# %% [markdown]
# **Outliers:** some entries are clearly wrong (e.g. 2 billion minutes). We keep them but use methods
# that aren't affected by extremes: percentiles, equal-sized bins, and Spearman correlation.

# %% [markdown]
# ## 2.2 Summary statistics

# %%
n_users, n_recipes = df["user_id"].nunique(), df["recipe_id"].nunique()
pd.Series({
    "Ratings": f"{len(df):,}",
    "Users": f"{n_users:,}",
    "Recipes": f"{n_recipes:,}",
    "Sparsity": f"{100 * (1 - len(df) / (n_users * n_recipes)):.3f}%",   # % of user-recipe pairs with no rating
    "Mean rating": f"{df['rating'].mean():.3f}",
    "Variance": f"{df['rating'].var():.3f}",
    "% 5-star ratings": f"{(df['rating'] == 5).mean():.1%}",
    "Date range": f"{df['date'].min()} to {df['date'].max()}",
}).to_frame("Value")

# %% [markdown]
# ## 2.3 Ratings are skewed toward 5 stars
# About 3 in 4 ratings are 5 stars, so predicting the average is already a strong baseline.

# %%
pct = df["rating"].value_counts(normalize=True).sort_index() * 100

fig, ax = plt.subplots(figsize=(6, 3.5))
bars = ax.bar(pct.index, pct.values, color=BLUE, width=0.6)
ax.bar_label(bars, labels=[f"{v:.1f}%" for v in pct.values], padding=3, fontsize=9)
ax.set(title="Rating distribution", xlabel="Stars", ylabel="% of ratings", xticks=[1, 2, 3, 4, 5])
ax.grid(axis="x", visible=False)
fig.savefig(FIG_DIR / "1_rating_distribution.png", bbox_inches="tight", dpi=150)
plt.show()

# %% [markdown]
# ## 2.4 The data is sparse
# Most users and recipes have few ratings (log scale shows the long tail).
# The median recipe has only 2 ratings, so recipes are harder to learn about than users.

# %%
ratings_per_user = df.groupby("user_id").size()
ratings_per_recipe = df.groupby("recipe_id").size()

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for ax, counts, title in [(axes[0], ratings_per_user, "Ratings per user"),
                          (axes[1], ratings_per_recipe, "Ratings per recipe")]:
    bins = np.logspace(0, np.log10(counts.max() + 1), 40)   # log-spaced bins
    ax.hist(counts, bins=bins, color=BLUE, edgecolor="white", linewidth=0.5)
    ax.axvline(counts.median(), color=GRAY, linestyle="--", linewidth=1)
    ax.text(counts.median() * 1.15, ax.get_ylim()[1] * 0.3, f"median = {counts.median():.0f}", color=GRAY, fontsize=9)
    ax.set(xscale="log", yscale="log", title=title, xlabel="Number of ratings (log)", ylabel="Count (log)")
fig.savefig(FIG_DIR / "2_sparsity.png", bbox_inches="tight", dpi=150)
plt.show()

print(f"Recipes with only 1 rating: {(ratings_per_recipe == 1).mean():.1%}")

# %% [markdown]
# ## 2.5 Users rate differently
# User averages are spread out: some give everything 5 stars, others are harsher.
# This supports the "person" side of our question.

# %%
user_avg = df.groupby("user_id")["rating"].mean()
share_always_5 = (df.groupby("user_id")["rating"].min() == 5).mean()   # lowest rating is 5

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(user_avg.clip(lower=3), bins=np.arange(3, 5.05, 0.1),   # few users below 3, grouped at 3
        color=BLUE, edgecolor="white", linewidth=0.5)
ax.set(title="Each user's average rating", xlabel="User's average rating (below 3 grouped at 3)",
       ylabel="Number of users", xlim=(2.95, 5.05))
ax.text(3.05, ax.get_ylim()[1] * 0.85, f"{share_always_5:.0%} of users only give 5 stars", fontsize=9)
fig.savefig(FIG_DIR / "3_user_average_rating.png", bbox_inches="tight", dpi=150)
plt.show()

print("User averages (10th / 50th / 90th pct):", np.percentile(user_avg, [10, 50, 90]).round(2))

# %% [markdown]
# ## 2.6 Recipe features barely change the rating
# We split each feature into 5 equal-sized groups (a scatter plot of 845k points would be unreadable).
# Error bars are 95% confidence intervals. The lines are nearly flat (under 0.06 stars difference).

# %%
plot_features = [("calories", "Calories"), ("prop_fat", "Share of calories from fat"),
                 ("minutes", "Cook time"), ("n_steps", "Number of steps")]

# layout="constrained" makes room for the title and axis labels automatically
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True, layout="constrained")
for ax, (col, label) in zip(axes, plot_features):
    groups = pd.qcut(df[col], 5, duplicates="drop")              # 5 equal-sized groups
    stats = df.groupby(groups, observed=True)["rating"].agg(["mean", "sem"])
    x = np.arange(len(stats))
    ax.errorbar(x, stats["mean"], yerr=1.96 * stats["sem"],       # 95% CI
                color=BLUE, marker="o", markersize=6, linewidth=2, capsize=3)
    ax.set_xticks(x, [f"Q{i + 1}" for i in x])
    ax.set(title=label, xlabel="Low → high")
axes[0].set_ylabel("Average rating")
axes[0].set_ylim(df["rating"].mean() - 0.25, df["rating"].mean() + 0.25)
fig.suptitle("Average rating by recipe feature", fontweight="bold")
fig.savefig(FIG_DIR / "4_rating_by_recipe_feature.png", bbox_inches="tight", dpi=150)
plt.show()

# %% [markdown]
# ## 2.7 Correlation heatmap
# Recipe features correlate strongly with each other (up to 0.92) but barely with rating (≤ 0.04).
# We use Spearman (rank-based) correlation because it isn't thrown off by outliers.

# %%
heat_cols = ["calories", "total_fat", "sat_fat", "sugar", "sodium", "protein", "carbs",
             "minutes", "n_steps", "n_ingredients", "rating"]
corr = df[heat_cols].corr(method="spearman")
cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#efefef", BLUE])   # negative / 0 / positive

fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(heat_cols)), heat_cols, rotation=45, ha="right")
ax.set_yticks(range(len(heat_cols)), heat_cols)
ax.grid(False)
for i in range(len(heat_cols)):   # print values in each cell
    for j in range(len(heat_cols)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if abs(corr.iloc[i, j]) > 0.6 else "#191919")
ax.axhline(len(heat_cols) - 1.5, color="#191919", linewidth=1.5)   # separate the rating row
fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman correlation")
ax.set_title("Correlation between recipe features and rating")
fig.savefig(FIG_DIR / "5_correlation_heatmap.png", bbox_inches="tight", dpi=150)
plt.show()

# %% [markdown]
# ## 2.8 A recipe's rating history matters
# Recipe content doesn't predict ratings, but past ratings do: recipes with more ratings score higher
# (4.54 with 1 rating vs. 4.73 with 20+). This is what the bias and latent factor models learn from.

# %%
recipe_stats = df.groupby("recipe_id")["rating"].agg(["mean", "size"])
recipe_stats["group"] = pd.cut(recipe_stats["size"], [0, 1, 2, 5, 20, np.inf],
                               labels=["1", "2", "3–5", "6–20", "20+"])
by_group = recipe_stats.groupby("group", observed=True)["mean"].agg(["mean", "sem", "size"])

fig, ax = plt.subplots(figsize=(7, 3.5))
x = np.arange(len(by_group))
ax.errorbar(x, by_group["mean"], yerr=1.96 * by_group["sem"],   # 95% CI
            color=BLUE, marker="o", markersize=7, linewidth=2, capsize=3)
for xi, m in enumerate(by_group["mean"]):
    ax.annotate(f"{m:.2f}", (xi, m), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
ax.set_xticks(x, by_group.index)
ax.set(title="Average recipe rating by number of ratings",
       xlabel="Number of ratings the recipe has", ylabel="Average rating")
fig.savefig(FIG_DIR / "6_rating_by_recipe_popularity.png", bbox_inches="tight", dpi=150)
plt.show()

# %% [markdown]
# **EDA takeaways**
# - Most ratings are 5 stars → the global-mean baseline is strong.
# - Users differ a lot → knowing the person should help.
# - Recipe content barely relates to rating → content-based models should be weak.
# - Past ratings carry information → bias and latent factor models should do best.

# %% [markdown]
# ## 2.9 Train / validation / test split
# Random 80 / 10 / 10 split: train to fit models, validation to tune hyperparameters, test for final results.
# Random (not by date) because we're comparing what predicts ratings, not forecasting.
# Saved to `person2-data-eda/outputs/splits/` so everyone uses the same data.

# %%
order = np.random.default_rng(SEED).permutation(len(df))   # shuffle with fixed seed
n_test = n_val = int(0.1 * len(df))
test = df.iloc[order[:n_test]].reset_index(drop=True)
val = df.iloc[order[n_test:n_test + n_val]].reset_index(drop=True)
train = df.iloc[order[n_test + n_val:]].reset_index(drop=True)

split_dir = OUT_DIR / "splits"
for name, d in [("train", train), ("val", val), ("test", test)]:
    d[["user_id", "recipe_id", "date", "rating"]].to_csv(split_dir / f"{name}.csv", index=False)

# Check how many val/test users and recipes never appear in training
seen_users, seen_recipes = set(train["user_id"]), set(train["recipe_id"])
pd.DataFrame([{
    "split": name,
    "ratings": f"{len(d):,}",
    "mean rating": round(d["rating"].mean(), 3),
    "users not in train": f"{(~d['user_id'].isin(seen_users)).mean():.1%}",
    "recipes not in train": f"{(~d['recipe_id'].isin(seen_recipes)).mean():.1%}",
} for name, d in [("train", train), ("val", val), ("test", test)]]).set_index("split")

# %% [markdown]
# The splits have the same average rating. All val/test users appear in training, but ~13% of
# val/test recipes don't (many recipes have just 1 rating); models fall back on the user's bias for those.