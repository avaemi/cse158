# %% [markdown]
# ## Baselines
# Simple prediction methods that establish reference points for evaluating more advanced models and comparing the predictive power of recipe and reviewer rating history.
# - **Always 5:** predict the most common rating.
# - **Global mean (main baseline):** predict the average training rating for everyone.
# - **User mean:** each user's average training rating.
# - **Recipe mean:** each recipe's average training rating (global mean if the recipe isn't in training).

# %%
from pathlib import Path
import numpy as np
import pandas as pd

# Load Person 2's splits (works from any folder inside the repo)
# Splits the data into training, validation, and test sets
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "person2-data-eda").is_dir())
SPLITS = ROOT / "person2-data-eda" / "outputs" / "splits"
train = pd.read_csv(SPLITS / "train.csv")
val = pd.read_csv(SPLITS / "val.csv")
test = pd.read_csv(SPLITS / "test.csv")

# functions for calculating MSE and MAE
def mse(y, pred): return np.mean((y - pred) ** 2)
def mae(y, pred): return np.mean(np.abs(y - pred))

# Calculate baseline averages using only training data
global_mean = train["rating"].mean()
user_means = train.groupby("user_id")["rating"].mean()
recipe_means = train.groupby("recipe_id")["rating"].mean()

# Generate predicted ratings for the selected baseline.
def predict(name, d):
    # Predict 5 stars for every observation.
    if name == "Always 5":
        return np.full(len(d), 5.0)
    # Predict the overall average training rating.
    if name == "Global mean":
        return np.full(len(d), global_mean)
    # Predict using the reviewer's historical average.
    if name == "User mean":   # fall back to the global mean for unseen users
        return d["user_id"].map(user_means).fillna(global_mean).to_numpy()
    # Predict using the recipe's historical average.
    if name == "Recipe mean": # fall back to the global mean for unseen recipes
        return d["recipe_id"].map(recipe_means).fillna(global_mean).to_numpy()

# Evaluate each baseline on the same validation and test sets
# using MSE and MAE to ensure consistent comparisons.
rows = []
for name in ["Always 5", "Global mean", "User mean", "Recipe mean"]:
    pv, pt = predict(name, val), predict(name, test)
    rows.append({"baseline": name,
                 "val MSE": mse(val["rating"], pv), "val MAE": mae(val["rating"], pv),
                 "test MSE": mse(test["rating"], pt), "test MAE": mae(test["rating"], pt)})

# Display the training global mean and baseline performance table.
print(f"Global mean rating (train): {global_mean:.3f}")
print(pd.DataFrame(rows).set_index("baseline").round(4))    # or just "cd .." if you're in person2-data-eda
