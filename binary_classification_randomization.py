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
)
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler



# Load the dataset
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR / "smote_augmented_dataset.xlsx"
OUTPUT_DIR = SCRIPT_DIR

ID_COL = "Sub"
LABEL_COL = "Group"
ORIGIN_COL = "sample_origin"
ORIGIN_ORIGINAL = "ORIGINAL"
RANDOM_STATE = 42
N_ESTIMATORS = 100

# Number of label-shuffling (permutation) experiments per pair.
N_RANDOMIZATIONS = 10

DATA_IS_BALANCED = True

EXCLUDED_FEATURES=[]

FEATURE_SUMMARY_PATH = OUTPUT_DIR / "feature_elimination_summary_all_pairs.csv"

# Final number of features to keep for each pair (None = prune down to 1).
FINAL_N_FEATURES = {
    "ADHD vs TD": None,
    "ADHD vs DD": None,
    "DD vs TD": None,
}

def load_augmented_data(path: Path):
    """Load the SMOTE-augmented dataset (original + synthetic rows).
    Returns:
        df, X, y, is_original (True for original rows, False for SMOTE rows)
    """
    df = pd.read_excel(path)

    required = [ID_COL, LABEL_COL, ORIGIN_COL]
    missing_required = [c for c in required if c not in df.columns]
    if missing_required:
        raise KeyError(
            f"Augmented dataset is missing required columns: {missing_required}. "
            f"Did you run 3-way-classification-smote-once.py to create {path.name}?"
        )

    missing = [col for col in EXCLUDED_FEATURES if col not in df.columns]
    if missing:
        raise KeyError(f"Missing excluded feature columns: {missing}")

    is_original = (df[ORIGIN_COL].astype(str).str.upper() == ORIGIN_ORIGINAL)

    X = df.drop(columns=[ID_COL, LABEL_COL, ORIGIN_COL, *EXCLUDED_FEATURES])
    X = X.apply(pd.to_numeric, errors="coerce")
    y = df[LABEL_COL]

    return df, X, y, is_original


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

def create_random_forest():
    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        class_weight=None if DATA_IS_BALANCED else "balanced",
        max_depth=5,
        random_state=RANDOM_STATE,
    )


def run_binary_loo_random_forest(
    X: pd.DataFrame,
    y: pd.Series,
    is_original: pd.Series,
    class_a: str,
    class_b: str,
):
    pair_mask = y.isin([class_a, class_b]).to_numpy()

    X_values = X.to_numpy()[pair_mask]
    y_values = y.to_numpy()[pair_mask]
    is_orig_values = is_original.to_numpy()[pair_mask]

    n = X_values.shape[0]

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

        rf = create_random_forest()
        rf.fit(X_train_scaled, y_train)

        pred = rf.predict(X_test_scaled)[0]

        y_true.append(y_test[0])
        y_pred.append(pred)
        importances_per_fold.append(rf.feature_importances_)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    importances_per_fold = np.array(importances_per_fold)

    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[class_a, class_b])

    return {
        "classes": [class_a, class_b],
        "accuracy": accuracy,
        "f1": f1,
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "importances_per_fold": importances_per_fold,
        "n_test_samples": len(original_positions),
    }

def _aggregate_importances(
    importances_per_fold: np.ndarray,
    method: str = "top_k_vote",
    top_k: int = 3,
):
    """
    Aggregate feature importances across folds.

    method="mean":
        Average Random Forest importance.

    method="top_k_vote":
        In each fold, the top-k features each get one vote.
        Final score = number of votes across folds.
"""
    if method == "mean":
        score = importances_per_fold.mean(axis=0)
        spread = importances_per_fold.std(axis=0)
        ylabel = "Mean Random Forest importance"
        return score, spread, ylabel

    elif method == "top_k_vote":
        n_folds, n_features = importances_per_fold.shape
        score = np.zeros(n_features)

        k = min(top_k, n_features)

        for fold_importances in importances_per_fold:
            order = np.argsort(fold_importances)[::-1]
            top_features = order[:k]
            score[top_features] += 1

        spread = None
        ylabel = f"Top-{top_k} vote count across folds"
        return score, spread, ylabel

    else:
        raise ValueError(
            f"Unknown method: {method}. "
            "Use 'mean' or 'top_k_vote'."
        )


def plot_feature_ranking(
    feature_names,
    importances_per_fold: np.ndarray,
    output_path: Path,
    method: str = "top_k_vote",
    top_k: int = 3,
    title: str | None = None,
):
    """
    Plot feature ranking for the current feature set.
    """

    if importances_per_fold.size == 0:
        print("No feature importances to plot.")
        return

    score, spread, ylabel = _aggregate_importances(
        importances_per_fold,
        method=method,
        top_k=top_k,
    )

    order = np.argsort(score)[::-1]

    sorted_features = [feature_names[i] for i in order]
    sorted_scores = score[order]
    sorted_spread = spread[order] if spread is not None else None

    print(f"Feature ranking using method='{method}', top_k={top_k}:")
    for rank, name in enumerate(sorted_features, start=1):
        s = sorted_scores[rank - 1]

        if sorted_spread is not None:
            print(f"  {rank}. {name:<35s} {s:.4f} +/- {sorted_spread[rank - 1]:.4f}")
        else:
            print(f"  {rank}. {name:<35s} {s:.4f}")

    print()

    if title is None:
        title = f"Feature ranking ({method})"

    fig_width = max(10, len(sorted_features) * 0.7)

    fig, ax = plt.subplots(figsize=(fig_width, 6))

    ax.bar(
        range(len(sorted_features)),
        sorted_scores,
        yerr=sorted_spread,
        align="center",
        edgecolor="black",
        capsize=4,
    )

    ax.set_xticks(range(len(sorted_features)))
    ax.set_xticklabels(sorted_features, rotation=45, ha="right")
    ax.set_xlabel("Feature")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")

    print(f"Saved feature ranking to {output_path}")
    plt.show()
    plt.close(fig)


def get_lowest_ranked_feature(
    feature_names,
    importances_per_fold: np.ndarray,
    method: str = "top_k_vote",
    top_k: int = 3,
):
    """
    Return the feature with the lowest ranking score.
    This feature will be removed next.
    """

    score, _, _ = _aggregate_importances(
        importances_per_fold,
        method=method,
        top_k=top_k,
    )

    order_low_to_high = np.argsort(score)

    lowest_idx = order_low_to_high[0]
    lowest_feature = feature_names[lowest_idx]
    lowest_score = score[lowest_idx]

    return lowest_feature, lowest_score


def plot_features_boxplot(
    X: pd.DataFrame,
    y: pd.Series,
    class_names,
    output_path: Path,
    title: str = "Feature distributions per group after standardization",
):
    """
    Plot standardized boxplots for the selected features.

    NOTE: callers pass ORIGINAL samples only, so these distributions describe
    the real data (synthetic SMOTE rows are excluded from the plots).
    """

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

    # Avoid division by zero
    range_ratio = original_range / scaled_range.replace(0, np.nan)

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

    fig, ax = plt.subplots(figsize=(fig_width, 8))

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

    ax.set_ylim(-3, 3)

    ax.set_title(title, fontsize=16)
    ax.set_xlabel("Feature", fontsize=13)
    ax.set_ylabel("Standardized value (z-score)", fontsize=13)

    new_labels = []

    for feature in X_numeric.columns:
        ratio = range_ratio[feature]

        label = (
            f"{feature}\n"
            f"{ratio:.2f}"
        )
        new_labels.append(label)

    ax.set_xticklabels(new_labels, rotation=60, ha="right", fontsize=9)

    ax.legend(title=LABEL_COL, loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")

    print(f"Saved box plot to {output_path}")

    plt.show()
    plt.close(fig)


def greedy_feature_elimination_pairwise(
    X: pd.DataFrame,
    y: pd.Series,
    is_original: pd.Series,
    class_a: str,
    class_b: str,
    output_dir: Path,
    method: str = "top_k_vote",
    top_k: int = 3,
    min_features: int = 1,
    save_each_step_ranking: bool = False,
    make_plots: bool = True,
    verbose: bool = True,
):
    """
    For one binary pair:

    1. Start with all current features.
    2. Train LOO Random Forest (testing only on ORIGINAL samples).
    3. Rank features.
    4. Remove the lowest-ranked feature.
    5. Repeat until min_features remains.
    6. Return the feature subset AT the final step (min_features).

    """


    remaining_features = list(X.columns)
    removed_features = []

    history = []

    best_accuracy = -1
    best_f1 = -1
    best_features = remaining_features.copy()
    best_removed_features = removed_features.copy()
    best_result = None
    best_step = 0

    step = 0

    while len(remaining_features) >= min_features:
        step += 1

        if verbose:
            print("=" * 80)
            print(f"{class_a} vs {class_b} | Step {step}")
            print(f"Number of features: {len(remaining_features)}")
            print("=" * 80)

        X_current = X[remaining_features]

        result = run_binary_loo_random_forest(
            X_current,
            y,
            is_original,
            class_a,
            class_b,
        )

        accuracy = result["accuracy"]
        f1 = result["f1"]

        if verbose:
            print(f"Accuracy: {accuracy:.4f}")
            print(f"F1      : {f1:.4f}")

        if save_each_step_ranking and make_plots:
            plot_feature_ranking(
                feature_names=remaining_features,
                importances_per_fold=result["importances_per_fold"],
                output_path=output_dir / f"ranking_{class_a}_vs_{class_b}_step_{step:02d}.png",
                method=method,
                top_k=top_k,
                title=f"{class_a} vs {class_b} | Step {step}",
            )

        lowest_feature, lowest_score = get_lowest_ranked_feature(
            feature_names=remaining_features,
            importances_per_fold=result["importances_per_fold"],
            method=method,
            top_k=top_k,
        )

        if verbose:
            print(f"Lowest-ranked feature: {lowest_feature} | score={lowest_score:.4f}")
            print()

        history.append({
            "step": step,
            "n_features": len(remaining_features),
            "accuracy": accuracy,
            "f1": f1,
            "removed_next": lowest_feature,
            "removed_next_score": lowest_score,
            "remaining_features": ", ".join(remaining_features),
            "already_removed_features": ", ".join(removed_features),
        })

        # Selected result = the CURRENT step. Because pruning stops exactly at
        # min_features, after the loop this holds the FINAL step (the one with
        # min_features features) -- NOT the best-accuracy step along the way.
        best_accuracy = accuracy
        best_f1 = f1
        best_features = remaining_features.copy()
        best_removed_features = removed_features.copy()
        best_result = result
        best_step = step

        if len(remaining_features) == min_features:
            break

        remaining_features.remove(lowest_feature)
        removed_features.append(lowest_feature)

    history_df = pd.DataFrame(history)

    pair_name = f"{class_a}_vs_{class_b}"

    if make_plots:
        history_path = output_dir / f"feature_elimination_history_{pair_name}.csv"
        history_df.to_csv(history_path, index=False)

        print(f"Saved elimination history to {history_path}")

        best_features_path = output_dir / f"best_features_{pair_name}.txt"
        with open(best_features_path, "w", encoding="utf-8") as f:
            f.write(f"Pair: {class_a} vs {class_b}\n")
            f.write(f"Final step: {best_step}\n")
            f.write(f"Pruned down to: {min_features} feature(s)\n")
            f.write(f"Accuracy at final step: {best_accuracy:.4f}\n")
            f.write(f"F1 at final step: {best_f1:.4f}\n")
            f.write(f"Number of selected features: {len(best_features)}\n\n")

            f.write("Selected features:\n")
            for feature in best_features:
                f.write(f"{feature}\n")

            f.write("\nFeatures removed before the final step:\n")
            for feature in best_removed_features:
                f.write(f"{feature}\n")

        print(f"Saved best features to {best_features_path}")

        # Boxplots use ORIGINAL samples only, so they show real distributions.
        orig_mask = is_original.to_numpy()

        X_orig = X.loc[orig_mask]
        y_orig = y.loc[orig_mask]

        plot_features_boxplot(
            X=X_orig[best_features],
            y=y_orig,
            class_names=sorted(y_orig.unique().tolist()),
            output_path=output_dir / f"best_features_boxplot_3_classes_{pair_name}.png",
            title=f"Best selected features for {class_a} vs {class_b} - all 3 classes (original samples)",
        )

        pair_orig_mask = orig_mask & y.isin([class_a, class_b]).to_numpy()

        plot_features_boxplot(
            X=X.loc[pair_orig_mask, best_features],
            y=y.loc[pair_orig_mask],
            class_names=[class_a, class_b],
            output_path=output_dir / f"best_features_boxplot_2_classes_{pair_name}.png",
            title=f"Best selected features for {class_a} vs {class_b} - only pair classes (original samples)",
        )

        plot_confusion_matrix(
            best_result["confusion_matrix"],
            best_result["classes"],
            best_result["accuracy"],
            output_dir / f"best_confusion_matrix_{pair_name}.png",
        )

        plot_feature_ranking(
            feature_names=best_features,
            importances_per_fold=best_result["importances_per_fold"],
            output_path=output_dir / f"best_feature_ranking_{pair_name}.png",
            method=method,
            top_k=top_k,
            title=f"Best feature ranking: {class_a} vs {class_b}",
        )

    return {
        "pair": pair_name,
        "class_a": class_a,
        "class_b": class_b,
        "best_step": best_step,
        "best_accuracy": best_accuracy,
        "best_f1": best_f1,
        "best_features": best_features,
        "best_removed_features": best_removed_features,
        "history": history_df,
        "best_result": best_result,
    }


# ======================================================================
# Label-randomization (permutation) test helpers
# ======================================================================

def compute_chance_accuracy(y: pd.Series, is_original: pd.Series, class_a: str, class_b: str):
    """
    Majority-class baseline for a binary pair, computed on the ORIGINAL
    samples only -- those are the only rows ever used as test samples.
    """
    mask = y.isin([class_a, class_b]) & is_original
    y_pair = y[mask]

    total = len(y_pair)
    if total == 0:
        return float("nan")

    largest_class_count = y_pair.value_counts().max()
    return largest_class_count / total


def shuffle_pair_labels(
    X: pd.DataFrame,
    y: pd.Series,
    is_original: pd.Series,
    class_a: str,
    class_b: str,
    seed: int,
):
    """
    Filter the data to the current pair and shuffle ONLY the Group labels.

    The feature values are never touched or reordered: only the label vector is
    permuted, which destroys any real feature/label relationship.

    IMPORTANT: the labels of BOTH the original and the synthetic SMOTE rows are
    shuffled together.

    Returns (X_pair, y_shuffled, is_original_pair) aligned on the same index.
    """
    mask = y.isin([class_a, class_b])

    X_pair = X[mask].copy()
    y_pair = y[mask].copy()
    is_original_pair = is_original[mask].copy()

    rng = np.random.RandomState(seed)
    shuffled_values = y_pair.to_numpy().copy()
    rng.shuffle(shuffled_values)

    y_shuffled = pd.Series(shuffled_values, index=y_pair.index, name=LABEL_COL)

    return X_pair, y_shuffled, is_original_pair


def run_label_randomization_test_pairwise(
    X: pd.DataFrame,
    y: pd.Series,
    is_original: pd.Series,
    class_a: str,
    class_b: str,
    output_dir: Path,
    method: str = "top_k_vote",
    top_k: int = 3,
    min_features: int = 1,
    n_randomizations: int = N_RANDOMIZATIONS,
):
    """
    Run the full label-randomization test for one binary pair.

    For each randomization i:
      1. Filter to the pair.
      2. Shuffle only the Group labels (seed = RANDOM_STATE + i).
      3. Run the exact same greedy feature-elimination/pruning procedure
         on the shuffled labels (make_plots=False so no files are written).
      4. Record best accuracy, best F1, best step and the selected features.

    Testing still happens on ORIGINAL samples only; synthetic rows stay
    training-only, exactly as in the real-label run.
    """
    pair_name = f"{class_a}_vs_{class_b}"
    chance_accuracy = compute_chance_accuracy(y, is_original, class_a, class_b)

    print("\n" + "-" * 90)
    print(f"Label-randomization test for {class_a} vs {class_b} "
          f"({n_randomizations} runs)")
    print(f"Chance (majority-class) accuracy: {chance_accuracy:.4f}")
    print("-" * 90)

    records = []

    for i in range(n_randomizations):
        seed = RANDOM_STATE + i

        X_pair, y_shuffled, is_original_pair = shuffle_pair_labels(
            X, y, is_original, class_a, class_b, seed=seed
        )

        rand_result = greedy_feature_elimination_pairwise(
            X=X_pair,
            y=y_shuffled,
            is_original=is_original_pair,
            class_a=class_a,
            class_b=class_b,
            output_dir=output_dir,
            method=method,
            top_k=top_k,
            min_features=min_features,
            save_each_step_ranking=False,
            make_plots=False,   # never write files/plots during randomization
            verbose=False,      # keep the console readable across many runs
        )

        best_features = rand_result["best_features"]

        record = {
            "pair": pair_name,
            "randomization_id": i + 1,
            "chance_accuracy": chance_accuracy,
            "best_randomized_accuracy": rand_result["best_accuracy"],
            "best_randomized_f1": rand_result["best_f1"],
            "best_randomized_step": rand_result["best_step"],
            "n_selected_features": len(best_features),
            "selected_features": ", ".join(best_features),
            "above_chance": rand_result["best_accuracy"] > chance_accuracy,
            # Filled once the real-label accuracy is available:
            "above_real_accuracy": None,
        }

        records.append(record)

        print(
            f"  [{i + 1:02d}/{n_randomizations}] seed={seed} "
            f"acc={rand_result['best_accuracy']:.4f} "
            f"f1={rand_result['best_f1']:.4f} "
            f"step={rand_result['best_step']} "
            f"n_feat={len(best_features)}"
        )

    return records, chance_accuracy


def plot_randomization_accuracies(
    rand_df: pd.DataFrame,
    chance_accuracy: float,
    real_best_accuracy: float,
    class_a: str,
    class_b: str,
    output_path: Path,
):
    """
    Plot the best pruned accuracy for each randomization run, with
    reference lines for chance accuracy, real-label best accuracy,
    and mean randomized accuracy.
    """
    x = rand_df["randomization_id"].to_numpy()
    accuracies = rand_df["best_randomized_accuracy"].to_numpy()

    # Mean accuracy across all randomization runs.
    mean_accuracy = float(np.mean(accuracies))

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        x,
        accuracies,
        marker="o",
        color="steelblue",
        label="Randomized best accuracy",
    )

    ax.axhline(
        chance_accuracy,
        color="gray",
        linestyle="--",
        linewidth=2,
        label=f"Chance accuracy ({chance_accuracy:.3f})",
    )

    ax.axhline(
        real_best_accuracy,
        color="red",
        linestyle="-",
        linewidth=2,
        label=f"Real-label best accuracy ({real_best_accuracy:.3f})",
    )

    ax.axhline(
        mean_accuracy,
        color="green",
        linestyle=":",
        linewidth=2.5,
        label=f"Mean randomized accuracy ({mean_accuracy:.3f})",
    )

    ax.set_ylim(0, 1)
    ax.set_xlabel("Randomization number")
    ax.set_ylabel("Best accuracy after pruning")
    ax.set_title(f"Random-label test: {class_a} vs {class_b}")
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    print(f"Saved randomization accuracy plot to {output_path}")
    plt.show()
    plt.close(fig)


def main():

    df, X, y, is_original = load_augmented_data(DATA_PATH)

    n_original = int(is_original.sum())
    n_synthetic = int((~is_original).sum())

    print(f"Loaded augmented data: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"  Original samples : {n_original}")
    print(f"  Synthetic (SMOTE): {n_synthetic}")
    print(f"Features ({len(X.columns)}): {list(X.columns)}")
    print("Class distribution (ORIGINAL samples only):")
    print(y[is_original].value_counts().to_string())
    print("NOTE: Leave-One-Out tests ONLY on original samples; synthetic rows "
          "are training-only.")
    print()

    binary_pairs = [
        ("ADHD", "TD"),
        ("ADHD", "DD"),
        ("DD", "TD"),
    ]

    elimination_results = {}
    randomization_summary_rows = []

    for class_a, class_b in binary_pairs:
        pair_name = f"{class_a} vs {class_b}"
        pair_slug = f"{class_a}_vs_{class_b}"

        # Prune down to the manually chosen final count (1 if not set), then
        # report the best accuracy among the steps down to it. The same limit
        # applies to the randomization runs.
        min_features = FINAL_N_FEATURES.get(pair_name) or 1

        # ----------------------------------------------------------
        # 1) Label-randomization test FIRST (before real pruning)
        # ----------------------------------------------------------
        print("\n" + "#" * 90)
        print(f"Running label-randomization test for: {pair_name}")
        print(f"Pruning down to {min_features} feature(s).")
        print("#" * 90)

        rand_records, chance_accuracy = run_label_randomization_test_pairwise(
            X=X,
            y=y,
            is_original=is_original,
            class_a=class_a,
            class_b=class_b,
            output_dir=OUTPUT_DIR,
            method="top_k_vote",
            top_k=3,
            min_features=min_features,
            n_randomizations=N_RANDOMIZATIONS,
        )

        # ----------------------------------------------------------
        # 2) Real-label greedy feature elimination (with plots/files)
        # ----------------------------------------------------------
        print("\n" + "#" * 90)
        print(f"Running greedy feature elimination for: {pair_name}")
        print("#" * 90)

        result = greedy_feature_elimination_pairwise(
            X=X,
            y=y,
            is_original=is_original,
            class_a=class_a,
            class_b=class_b,
            output_dir=OUTPUT_DIR,
            method="top_k_vote",
            top_k=3,
            min_features=min_features,
            save_each_step_ranking=False,
            make_plots=True,
            verbose=True,
        )

        elimination_results[pair_name] = result

        real_best_accuracy = result["best_accuracy"]
        real_best_f1 = result["best_f1"]

        # ----------------------------------------------------------
        # 3) Fill above_real_accuracy and save per-pair CSV
        # ----------------------------------------------------------
        for record in rand_records:
            record["above_real_accuracy"] = (
                record["best_randomized_accuracy"] > real_best_accuracy
            )

        rand_df = pd.DataFrame(rand_records, columns=[
            "pair",
            "randomization_id",
            "chance_accuracy",
            "best_randomized_accuracy",
            "best_randomized_f1",
            "best_randomized_step",
            "n_selected_features",
            "selected_features",
            "above_chance",
            "above_real_accuracy",
        ])

        rand_csv_path = OUTPUT_DIR / f"randomization_results_{pair_slug}.csv"
        rand_df.to_csv(rand_csv_path, index=False)
        print(f"Saved randomization results to {rand_csv_path}")

        # ----------------------------------------------------------
        # 4) Randomization accuracy plot
        # ----------------------------------------------------------
        plot_randomization_accuracies(
            rand_df=rand_df,
            chance_accuracy=chance_accuracy,
            real_best_accuracy=real_best_accuracy,
            class_a=class_a,
            class_b=class_b,
            output_path=OUTPUT_DIR / f"randomization_accuracy_{pair_slug}.png",
        )

        # ----------------------------------------------------------
        # 5) Collect one row for the overall randomization summary
        # ----------------------------------------------------------
        rand_accuracies = rand_df["best_randomized_accuracy"].to_numpy()
        n_above_chance = int(rand_df["above_chance"].sum())
        n_above_real = int(rand_df["above_real_accuracy"].sum())
        n_runs = len(rand_df)

        randomization_summary_rows.append({
            "pair": pair_name,
            "real_best_accuracy": real_best_accuracy,
            "real_best_f1": real_best_f1,
            "chance_accuracy": chance_accuracy,
            "mean_randomized_accuracy": float(np.mean(rand_accuracies)),
            "std_randomized_accuracy": float(np.std(rand_accuracies)),
            "min_randomized_accuracy": float(np.min(rand_accuracies)),
            "max_randomized_accuracy": float(np.max(rand_accuracies)),
            "n_above_chance": n_above_chance,
            "n_above_real_accuracy": n_above_real,
            "percent_above_chance": 100.0 * n_above_chance / n_runs,
            "percent_above_real_accuracy": 100.0 * n_above_real / n_runs,
        })

    # ------------------------------------------------------------------
    # Real-label feature elimination summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("SUMMARY OF BEST RESULTS")
    print("=" * 90)

    summary_rows = []

    for pair_name, result in elimination_results.items():
        summary_rows.append({
            "pair": pair_name,
            "best_step": result["best_step"],
            "best_accuracy": result["best_accuracy"],
            "best_f1": result["best_f1"],
            "n_selected_features": len(result["best_features"]),
            "selected_features": ", ".join(result["best_features"]),
            "removed_features_before_best": ", ".join(result["best_removed_features"]),
        })

    summary_df = pd.DataFrame(summary_rows)

    print(summary_df.to_string(index=False))

    summary_path = OUTPUT_DIR / "feature_elimination_summary_all_pairs.csv"
    summary_df.to_csv(summary_path, index=False)

    print(f"\nSaved summary to {summary_path}")

    # ------------------------------------------------------------------
    # Overall randomization summary across all pairs
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("RANDOMIZATION SUMMARY (ALL PAIRS)")
    print("=" * 90)

    randomization_summary_df = pd.DataFrame(randomization_summary_rows)

    print(randomization_summary_df.to_string(index=False))

    randomization_summary_path = OUTPUT_DIR / "randomization_summary_all_pairs.csv"
    randomization_summary_df.to_csv(randomization_summary_path, index=False)

    print(f"\nSaved randomization summary to {randomization_summary_path}")


if __name__ == "__main__":
    main()
