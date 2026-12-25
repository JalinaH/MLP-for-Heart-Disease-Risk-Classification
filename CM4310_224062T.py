"""
CM4310 - Artificial Neural Networks & Evolutionary Computing: Mini Project
MLP for heart disease risk classification (UCI Heart Disease, id=45)

224062T - Gunathunga G. A. J. H.

Install:  pip install ucimlrepo scikit-learn pandas numpy matplotlib seaborn
Run:      python CM4310_224062T.py

Tables are printed to the console; plots are saved in the "figures" folder.
The dataset is downloaded from UCI, so an internet connection is needed.
"""

# ======================================================================
# Setup
# ======================================================================

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")   # save plots to files instead of opening windows
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)
from sklearn.exceptions import ConvergenceWarning

SEED = 42
sns.set_theme(style="whitegrid")
pd.set_option("display.precision", 3)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 60)
sys.stdout.reconfigure(encoding="utf-8")   # so "±" prints on any terminal

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

def save_fig(name):
    path = os.path.join(FIG_DIR, f"{name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")

# ======================================================================
# 1. Inspect data quality
# ======================================================================

print("\n=== 1. Inspect data quality ===")

heart = fetch_ucirepo(id=45)
X = heart.data.features.copy()
y_raw = heart.data.targets["num"]

print(f"Total instances: {X.shape[0]} | Features: {X.shape[1]}")
print(heart.variables[["name", "role", "type", "description", "missing_values"]])

# Feature groups (from the UCI variable descriptions)
NUM = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]   # continuous / ordinal count (ca = no. of major vessels 0-3)
BIN = ["sex", "fbs", "exang"]                                    # already 0/1
NOM = ["cp", "restecg", "slope", "thal"]                         # nominal codes -> one-hot

quality = pd.DataFrame({
    "group": ["numerical" if c in NUM else "binary" if c in BIN else "nominal" for c in X.columns],
    "dtype": X.dtypes.astype(str),
    "n_unique": X.nunique(),
    "missing": X.isna().sum(),
    "missing_%": (X.isna().mean() * 100).round(2),
})
print(quality)

y = (y_raw > 0).astype(int)   # binary target

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
y_raw.value_counts().sort_index().plot.bar(ax=ax[0], color="#4C72B0")
ax[0].set(title="Original target `num` (0-4)", xlabel="num", ylabel="patients")
y.value_counts().sort_index().plot.bar(ax=ax[1], color=["#55A868", "#C44E52"])
ax[1].set(title="Binary target", xlabel="0 = no disease, 1 = disease", ylabel="patients")
for a in ax:
    a.bar_label(a.containers[0]); a.tick_params(axis="x", rotation=0)
plt.tight_layout(); save_fig("fig1_class_distribution")

print(pd.DataFrame({"count": y.value_counts().sort_index(), "%": (y.value_counts(normalize=True).sort_index() * 100).round(1)}))

# ======================================================================
# 2. Missing values and outliers
# ======================================================================

print("\n=== 2. Missing values and outliers ===")

CONT = ["age", "trestbps", "chol", "thalach", "oldpeak"]   # continuous features for outlier analysis
print(X[CONT].describe().T)

fig, axes = plt.subplots(1, len(CONT), figsize=(15, 3.5))
for a, c in zip(axes, CONT):
    sns.boxplot(y=X[c], ax=a, color="#8DA0CB"); a.set_title(c); a.set_ylabel("")
plt.suptitle("Boxplots of continuous features", y=1.02); plt.tight_layout(); save_fig("fig2_boxplots")

def iqr_report(df, cols):
    rows = []
    for c in cols:
        q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out = df[(df[c] < lo) | (df[c] > hi)][c]
        rows.append({"feature": c, "Q1": q1, "Q3": q3, "lower": lo, "upper": hi,
                     "n_outliers": len(out), "outlier_values": sorted(out.round(1).tolist())})
    return pd.DataFrame(rows).set_index("feature")

print(iqr_report(X, CONT))

# ======================================================================
# 3. Train/test split and encoding
# ======================================================================

print("\n=== 3. Train/test split and encoding ===")

# Split FIRST (stratified), so imputers/encoders/scalers are fitted on training data only -> no leakage
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
print("Train class balance:", y_train.value_counts(normalize=True).round(3).to_dict())
print("Test  class balance:", y_test.value_counts(normalize=True).round(3).to_dict())

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)   # used for all model selection

def make_preprocessor(scale=True):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM),                                     # numerical: impute (+ scale)
        ("bin", SimpleImputer(strategy="most_frequent"), BIN),                 # binary: kept as 0/1
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), NOM),
    ])

def make_model(hidden=(32,), scale=True, seed=SEED):
    return Pipeline([
        ("prep", make_preprocessor(scale)),
        ("mlp", MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam",
                              alpha=1e-4, max_iter=1000, random_state=seed)),
    ])

prep = make_preprocessor().fit(X_train)
feat_names = prep.get_feature_names_out()
print(f"{len(feat_names)} model inputs after encoding:")
print(list(feat_names))

# ======================================================================
# 4. Baseline MLP
# ======================================================================

print("\n=== 4. Baseline MLP ===")

baseline = make_model(hidden=(32,), scale=True).fit(X_train, y_train)
mlp = baseline.named_steps["mlp"]

print("Architecture :", f"{mlp.n_features_in_} inputs -> {mlp.hidden_layer_sizes} hidden (ReLU) -> {mlp.n_outputs_} output ({mlp.out_activation_})")
print("Loss         : binary cross-entropy (log-loss), optimizer: Adam, L2 alpha = 1e-4")
print("Iterations   :", mlp.n_iter_, "| final training loss:", round(mlp.loss_, 4))

plt.figure(figsize=(6, 3.5))
plt.plot(mlp.loss_curve_)
plt.title("Baseline MLP training loss"); plt.xlabel("epoch"); plt.ylabel("log-loss"); save_fig("fig3_training_loss")

# ======================================================================
# 5. Confusion matrix and metrics
# ======================================================================

print("\n=== 5. Confusion matrix and metrics ===")

y_pred = baseline.predict(X_test)

def metrics(y_true, y_hat):
    return {"accuracy": accuracy_score(y_true, y_hat), "precision": precision_score(y_true, y_hat),
            "recall": recall_score(y_true, y_hat), "f1": f1_score(y_true, y_hat)}

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred), display_labels=["No disease", "Disease"]).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Baseline MLP – test set"); save_fig("fig4_confusion_matrix")

tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}\n")
print(classification_report(y_test, y_pred, target_names=["No disease", "Disease"], digits=3))
print(pd.DataFrame([metrics(y_test, y_pred)], index=["baseline (test)"]))

# ======================================================================
# 6a. Effect of input standardization
# ======================================================================

print("\n=== 6a. Effect of input standardization ===")

def run(hidden, scale, seed):
    """5-fold CV on train + fit on full train -> test. Returns dict of scores."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        cv = cross_validate(make_model(hidden, scale, seed), X_train, y_train, cv=CV,
                            scoring=["accuracy", "f1", "recall"], return_train_score=True)
        model = make_model(hidden, scale, seed).fit(X_train, y_train)
        n_conv_warn = sum(issubclass(x.category, ConvergenceWarning) for x in w)
    test = metrics(y_test, model.predict(X_test))
    return {"cv_train_acc": cv["train_accuracy"].mean(), "cv_val_acc": cv["test_accuracy"].mean(),
            "cv_val_f1": cv["test_f1"].mean(), "cv_val_recall": cv["test_recall"].mean(),
            **{f"test_{k}": v for k, v in test.items()},
            "epochs": model.named_steps["mlp"].n_iter_, "conv_warnings": n_conv_warn}

SEEDS = range(10)
rows = [{"scaling": "standardized" if s else "raw (no scaling)", "seed": sd, **run((32,), s, sd)}
        for s in [True, False] for sd in SEEDS]
res_scale = pd.DataFrame(rows)

# (1) fixed seed 42
fixed = pd.DataFrame([{"scaling": "standardized" if s else "raw (no scaling)", **run((32,), s, SEED)} for s in [True, False]]).set_index("scaling")
print("Fixed seed = 42, hidden = (32,)")
print(fixed.drop(columns=["cv_train_acc"]))

# (2) mean ± std over 10 seeds
cols = ["cv_val_acc", "cv_val_f1", "cv_val_recall", "test_accuracy", "test_precision", "test_recall", "test_f1", "epochs", "conv_warnings"]
agg = res_scale.groupby("scaling")[cols].agg(["mean", "std"])
summary_scale = pd.DataFrame({c: agg[c]["mean"].map("{:.3f}".format) + " ± " + agg[c]["std"].map("{:.3f}".format) for c in cols})
print("Mean ± std over 10 seeds, hidden = (32,)")
print(summary_scale)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
long = res_scale.melt(id_vars=["scaling"], value_vars=["cv_val_acc", "test_accuracy", "test_recall", "test_f1"], var_name="metric")
sns.barplot(data=long, x="metric", y="value", hue="scaling", errorbar="sd", ax=ax[0], palette=["#4C72B0", "#DD8452"])
ax[0].set(title="Scaled vs raw inputs (10 seeds, ± 1 sd)", ylim=(0.4, 1), xlabel="", ylabel="score")
for s, c in [(True, "#4C72B0"), (False, "#DD8452")]:
    curve = make_model((32,), s, SEED).fit(X_train, y_train).named_steps["mlp"].loss_curve_
    ax[1].plot(curve, label="standardized" if s else "raw (no scaling)", color=c)
ax[1].set(title="Training loss, seed 42", xlabel="epoch", ylabel="log-loss", yscale="log"); ax[1].legend()
plt.tight_layout(); save_fig("fig5_standardization")

# ======================================================================
# 6b. Effect of hidden neurons and depth
# ======================================================================

print("\n=== 6b. Effect of hidden neurons and depth ===")

CONFIGS = [(2,), (4,), (8,), (16,), (32,), (64,), (128,), (32, 16), (64, 32)]   # (2,) and (4,) added to probe underfitting
SWEEP_SEEDS = range(5)
rows = [{"config": str(h), "layers": len(h), "seed": sd, **run(h, True, sd)} for h in CONFIGS for sd in SWEEP_SEEDS]
res_size = pd.DataFrame(rows)

cols = ["cv_train_acc", "cv_val_acc", "cv_val_f1", "cv_val_recall", "test_accuracy", "test_recall", "test_f1"]
order = [str(h) for h in CONFIGS]
agg = res_size.groupby("config")[cols].agg(["mean", "std"]).loc[order]
summary_size = pd.DataFrame({c: agg[c]["mean"].map("{:.3f}".format) + " ± " + agg[c]["std"].map("{:.3f}".format) for c in cols})
summary_size["train–val gap"] = (agg["cv_train_acc"]["mean"] - agg["cv_val_acc"]["mean"]).map("{:.3f}".format)
print("Standardized inputs, mean ± std over 5 seeds (CV = 5-fold on training set)")
print(summary_size)

m = res_size.groupby("config")[["cv_train_acc", "cv_val_acc", "test_accuracy"]].agg(["mean", "std"]).loc[order]
x = np.arange(len(order))

fig, ax = plt.subplots(figsize=(10, 4.5))
for col, lab, c in [("cv_train_acc", "training (CV folds)", "#4C72B0"),
                    ("cv_val_acc", "validation (CV folds)", "#DD8452"),
                    ("test_accuracy", "test (held out)", "#55A868")]:
    ax.errorbar(x, m[col]["mean"], yerr=m[col]["std"], marker="o", capsize=3, label=lab, color=c)
ax.axvline(6.5, ls="--", c="grey"); ax.text(6.6, ax.get_ylim()[0] + 0.01, "2 hidden layers →", color="grey")
ax.set_xticks(x, order); ax.set(xlabel="hidden_layer_sizes", ylabel="accuracy",
                               title="Training vs validation vs test accuracy by architecture")
ax.legend(); plt.tight_layout(); save_fig("fig6_architecture")

# ======================================================================
# 7. Summary
# ======================================================================

print("\n=== 7. Summary ===")

best_cfg = agg["cv_val_acc"]["mean"].idxmax()   # chosen on validation, not test
print("Best architecture by mean CV validation accuracy:", best_cfg)
print(pd.DataFrame({
    "Baseline (32,), scaled, seed 42 – test": metrics(y_test, y_pred),
}).T)
