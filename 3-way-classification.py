from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# Load the SMOTE-augmented dataset produced by prepare_data.py.
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR / "smote_augmented_dataset.xlsx"
OUTPUT_DIR = SCRIPT_DIR

ID_COL = "Sub"
LABEL_COL = "Group"
ORIGIN_COL = "sample_origin"
RANDOM_STATE = 42
N_ESTIMATORS = 100

# Label used in the sample-origin indicator to distinguish real vs synthetic rows.
ORIGIN_ORIGINAL = "ORIGINAL"
ORIGIN_SMOTE = "SMOTE"

# For pruning add the excluded features here.
# They will be dropped from the feature set before training.
EXCLUDED_FEATURES = []

USE_SMOTE = True


def load_augmented_data(path: Path):
    """Load the SMOTE-augmented dataset (original + synthetic rows).

    The file is produced by prepare_data.py and already contains the B1/B2/B3
    subtraction features on the ORIGINAL scale, plus a sample_origin indicator.

    Returns:
        df, X, y, is_original (True for original rows, False for SMOTE rows)
    """
    df = pd.read_excel(path)

    required = [ID_COL, LABEL_COL, ORIGIN_COL]
    missing_required = [c for c in required if c not in df.columns]
    if missing_required:
        raise KeyError(
            f"Augmented dataset is missing required columns: {missing_required}. "
            f"Did you run prepare_data.py to create {path.name}?"
        )

    missing = [col for col in EXCLUDED_FEATURES if col not in df.columns]
    if missing:
        raise KeyError(f"Missing excluded feature columns: {missing}")

    is_original = (df[ORIGIN_COL].astype(str).str.upper() == ORIGIN_ORIGINAL)

    X = df.drop(columns=[ID_COL, LABEL_COL, ORIGIN_COL])
    X = X.apply(pd.to_numeric, errors="coerce")
    y = df[LABEL_COL]

    return df, X, y, is_original


def run_loo_random_forest(
    X: pd.DataFrame,
    y: pd.Series,
    is_original: pd.Series,
    use_smote: bool = USE_SMOTE,
):
    """Run Random Forest Leave-One-Out CV over the ORIGINAL samples only.

    Leave-One-Out is performed over the ORIGINAL samples only:
      * Each fold holds out exactly one original sample as the test sample.
      * The training data = all remaining original samples + all synthetic ones.
      * Synthetic samples are never used as test samples.
      * Features are standardized per fold (StandardScaler fit on the training
        rows, applied to the held-out test row).

    Returns:
        y_true, y_pred: labels/predictions for the original samples (fold order)
        importances_per_fold: np.ndarray of shape (n_original, n_features)
    """
    X_values = X.to_numpy()
    y_values = y.to_numpy()
    is_orig_values = is_original.to_numpy()

    n = X_values.shape[0]
    n_features = X_values.shape[1]

    # The only rows we are ever allowed to hold out for testing.
    original_positions = np.where(is_orig_values)[0]

    y_true = []
    y_pred = []
    importances_per_fold = []

    for test_pos in original_positions:
        test_mask = np.zeros(n, dtype=bool)
        test_mask[test_pos] = True

        # Train on everything else: remaining originals + all synthetic rows.
        train_mask = ~test_mask

        X_train, y_train = X_values[train_mask], y_values[train_mask]
        X_test = X_values[test_mask]
        y_test = y_values[test_mask]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        rf = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            # If SMOTE is used, the training data is already balanced.
            # If SMOTE is off, keep class_weight="balanced".
            class_weight=None if use_smote else "balanced",
            max_depth=4,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=RANDOM_STATE,
        )
        rf.fit(X_train_scaled, y_train)

        y_true.append(y_test[0])
        y_pred.append(rf.predict(X_test_scaled)[0])
        importances_per_fold.append(rf.feature_importances_)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    importances_per_fold = np.array(importances_per_fold).reshape(-1, n_features)

    return y_true, y_pred, importances_per_fold


def report_metrics(y_true, y_pred, class_names):
    """Compute and print aggregate metrics over all LOO predictions.

    All predictions come from ORIGINAL (non-SMOTE) test samples only, so the
    metrics below describe performance on real data exclusively.

    Returns a dict with the accuracy and the confusion matrix so the next
    steps can use them for plotting.
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=class_names)

    print("=" * 60)
    print("Leave-One-Out aggregate metrics (ORIGINAL samples only)")
    print("=" * 60)
    print(f"Accuracy           : {accuracy:.3f}")
    print(f"Precision (weighted): {precision:.3f}")
    print(f"Recall (weighted)   : {recall:.3f}")
    print(f"F1 score (weighted) : {f1:.3f}")
    print()
    print(f"Confusion matrix (rows=true, cols=predicted, labels={class_names}):")
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    print(cm_df.to_string())
    print()

    return {"accuracy": accuracy, "confusion_matrix": cm, "class_names": class_names}



def _aggregate_importances(
    importances_per_fold: np.ndarray,
    method: str,
    top_k: int,
):

    n_folds, n_features = importances_per_fold.shape

    if method == "mean":
        score = importances_per_fold.mean(axis=0)
        spread = importances_per_fold.std(axis=0)
        ylabel = "Mean importance"
    elif method == "topk_vote":
        votes = np.zeros(n_features, dtype=int)
        for fold_importances in importances_per_fold:
            top_idx = np.argsort(fold_importances)[::-1][:top_k]
            votes[top_idx] += 1
        score = votes.astype(float)
        spread = None
        ylabel = f"Top-{top_k} vote count (out of {n_folds} folds)"
    else:
        raise ValueError(
            f"Unknown method '{method}'. "
            f"Use 'mean', 'topk_vote', 'borda', or 'median_rank'."
        )

    return score, spread, ylabel

def plot_feature_ranking(
    feature_names,
    importances_per_fold: np.ndarray,
    output_path: Path,
    method: str = "mean",
    top_k: int = 3,
    title: str | None = None,
):
    """Bar chart of feature importance / vote scores aggregated across CV folds.

    The aggregation rule is selected by `method`. See _aggregate_importances
    for the full list. The default ("mean") reproduces the original behavior:
    arithmetic mean of feature_importances_ across folds, with +/- 1 std error
    bars. Voting and rank-based methods do not produce a meaningful per-feature
    spread, so error bars are omitted for them.
    """
    if importances_per_fold.size == 0:
        print("No feature importances to plot (estimator did not expose feature_importances_).")
        return

    n_folds = importances_per_fold.shape[0]
    score, spread, ylabel = _aggregate_importances(importances_per_fold, method, top_k)

    order = np.argsort(score)[::-1]
    sorted_features = [feature_names[i] for i in order]
    sorted_scores = score[order]
    sorted_spread = spread[order] if spread is not None else None

    print(f"Feature ranking (method='{method}', n_folds={n_folds}):")
    for rank, name in enumerate(sorted_features, start=1):
        s = sorted_scores[rank - 1]
        if sorted_spread is not None:
            print(f"  {rank}. {name:<30s}  {s:.4f}  +/- {sorted_spread[rank - 1]:.4f}")
        else:
            print(f"  {rank}. {name:<30s}  {s:.4f}")
    print()

    if title is None:
        title = f"Feature ranking ({method})"

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.bar(
        range(len(sorted_features)),
        sorted_scores,
        yerr=sorted_spread,
        align="center",
        color="skyblue",
        edgecolor="black",
        capsize=4,
    )
    ax.set_xticks(range(len(sorted_features)))
    ax.set_xticklabels(sorted_features, rotation=45, ha="right")
    ax.set_xlabel("Feature")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    print(f"Saved feature ranking to {output_path}")
    plt.show()
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names, accuracy: float, output_path: Path):

    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)

    fig, ax = plt.subplots(figsize=(7, 7))
    sns.heatmap(
        cm_df,
        annot=True,
        cmap="Blues",
        fmt="g",
        cbar=False,
        ax=ax,
    )
    ax.set_title(f"Confusion matrix (LOO)\nAccuracy: {accuracy:.3f}")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    print(f"Saved confusion matrix to {output_path}")
    plt.show()
    plt.close(fig)



def plot_features_boxplot(X: pd.DataFrame, y: pd.Series, class_names, output_path: Path):

    output_path.parent.mkdir(parents=True, exist_ok=True)

    X_numeric = X.apply(pd.to_numeric, errors="coerce")

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X_numeric),
        columns=X_numeric.columns,
        index=X_numeric.index,
    )

    original_range = X_numeric.max() - X_numeric.min()
    scaled_range = X_scaled.max() - X_scaled.min()

    range_ratio = original_range / scaled_range

    plot_df = X_scaled.copy()
    plot_df[LABEL_COL] = y.values

    melted = plot_df.melt(
        id_vars=[LABEL_COL],
        value_vars=list(X_numeric.columns),
        var_name="feature",
        value_name="value",
    )

    sns.set_style("whitegrid")
    n_features = len(X_numeric.columns)
    fig_width = max(18, n_features * 1.2)
    fig,ax=plt.subplots(figsize=(fig_width, 8))

    sns.boxplot(
        data=melted,
        x="feature",
        y="value",
        hue=LABEL_COL,
        hue_order=class_names,
        ax=ax,
        width=0.9,
        showfliers=True,


    )
    # To zoom out the y-axis , comment out the following line. It is set to (-3, 3) to show the standardized values (z-scores) clearly.
    ax.set_ylim(-3, 3)

    ax.set_title("Feature distributions per group after standardization",fontsize=16)
    ax.set_xlabel("Feature",fontsize=13)
    ax.set_ylabel("Standardized value (z-score)",fontsize=13)

    new_labels = []

    for feature in X_numeric.columns:
        ratio = range_ratio[feature]

        label = (
            f"{feature}\n"
            f"{ratio:.2f}"
        )
        new_labels.append(label)

    ax.set_xticklabels(new_labels, rotation=60, ha="right",fontsize=9)

    ax.legend(title=LABEL_COL, loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300,bbox_inches='tight')
    print(f"Saved box plot to {output_path}")

    plt.show()
    plt.close(fig)

def plot_features_3d_pca(X: pd.DataFrame, y: pd.Series, class_names, output_path: Path):
    """
    Plot all features in 3D using PCA.

    PCA converts all original features into 3 new components:
    PC1, PC2, PC3.
    Each point is one subject, colored by its class.
    """

    # Step 1: standardize the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Step 2: convert all features to 3 PCA components
    pca = PCA(n_components=3, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)

    # Step 3: create 3D plot
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    y_arr = y.to_numpy()

    for cls in class_names:
        mask = y_arr == cls

        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            X_pca[mask, 2],
            label=cls,
            s=45,
            alpha=0.8,
            edgecolor="black",
            linewidth=0.4,
        )

    # Explained variance
    var_ratio = pca.explained_variance_ratio_

    ax.set_xlabel(f"PC1 ({var_ratio[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({var_ratio[1] * 100:.1f}%)")
    ax.set_zlabel(f"PC3 ({var_ratio[2] * 100:.1f}%)")

    total_var = var_ratio.sum() * 100
    ax.set_title(f"3D PCA plot of all features\nTotal explained variance: {total_var:.1f}%")

    ax.legend(title=LABEL_COL)
    fig.tight_layout()

    fig.savefig(output_path, dpi=200)
    print(f"Saved 3D PCA plot to {output_path}")

    plt.show()
    plt.close(fig)


def main():

    # Load the pre-built SMOTE-augmented dataset (originals + synthetic rows).
    # X holds the FULL feature set (no EXCLUDED_FEATURES dropped yet).
    df, X, y, is_original = load_augmented_data(DATA_PATH)
    n_original = int(is_original.sum())
    n_synthetic = int((~is_original).sum())

    print(f"Loaded augmented data: {df.shape[0]} rows "
          f"({n_original} {ORIGIN_ORIGINAL} + {n_synthetic} {ORIGIN_SMOTE}), "
          f"{df.shape[1]} columns")
    print(f"Features ({len(X.columns)}): {list(X.columns)}")
    print(f"Class distribution (all rows):")
    print(y.value_counts().to_string())
    print(f"Class distribution (ORIGINAL rows only):")
    print(y[is_original].value_counts().to_string())
    print()

    # -----------------------------------------------------------------
    # Classification. EXCLUDED_FEATURES is applied HERE, to the classifier
    # only -- the saved augmented dataset always keeps every feature.
    # -----------------------------------------------------------------
    classifier_features = [c for c in X.columns if c not in EXCLUDED_FEATURES]
    if EXCLUDED_FEATURES:
        print(f"Excluding {len(EXCLUDED_FEATURES)} feature(s) from the classifier "
              f"(kept in the saved dataset): {EXCLUDED_FEATURES}")
    print(f"Running Random Forest with Leave-One-Out over {n_original} "
          f"original subjects using {len(classifier_features)} feature(s)...")
    print("(SMOTE applied ONCE up front by prepare_data.py; testing only on original samples.)")

    X_pool = X[classifier_features]

    y_true, y_pred, importances_per_fold = run_loo_random_forest(
        X_pool, y, is_original, use_smote=USE_SMOTE
    )
    print(f"Done. Collected {len(y_pred)} predictions "
          f"and importances of shape {importances_per_fold.shape}.")
    print()

    # The classifier / plots use the (possibly pruned) feature subset on the
    # ORIGINAL samples only.
    X_classifier = X.loc[is_original, classifier_features]
    y_original = y[is_original]

    class_names = sorted(y.unique().tolist())
    metrics = report_metrics(y_true, y_pred, class_names)

    plot_features_boxplot(X_classifier, y_original, class_names, OUTPUT_DIR / "boxplot_features.png")
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names,
        metrics["accuracy"],
        OUTPUT_DIR / "confusion_matrix.png",
    )
    for method in ("mean", "topk_vote"):
        plot_feature_ranking(
            classifier_features,
            importances_per_fold,
            OUTPUT_DIR / f"feature_ranking_{method}.png",
            method=method,
            top_k=3,
            title=f"Random Forest feature ranking ({method}, LOO)",
        )
    plot_features_3d_pca(
    X_classifier,
    y_original,
    class_names,
    OUTPUT_DIR / "features_3d_pca.png"
)


if __name__ == "__main__":
    main()
