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
from sklearn.preprocessing import StandardScaler


# Load the dataset
SCRIPT_DIR = Path(__file__).resolve().parent


DATA_PATH = SCRIPT_DIR / "smote_augmented_dataset.xlsx"
OUTPUT_DIR = SCRIPT_DIR

ID_COL = "Sub"
LABEL_COL = "Group"
ORIGIN_COL = "sample_origin"
ORIGIN_ORIGINAL = "ORIGINAL"   # value in ORIGIN_COL that marks a real sample
RANDOM_STATE = 42
N_ESTIMATORS = 100

EXCLUDED_FEATURES = []


DATA_IS_BALANCED = True

FEATURE_SUMMARY_PATH = OUTPUT_DIR / "feature_elimination_summary_all_pairs.csv"


def load_augmented_data(path: Path):
    """Load the SMOTE-augmented dataset (original + synthetic rows).

    Returns:
        df           : the full dataframe
        X            : feature matrix (features only)
        y            : class labels
        is_original  : boolean Series, True for original rows, False for SMOTE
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
    # Features come from an Excel export; make sure they are numeric.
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
    ax.set_title(f"Confusion matrix (LOO, original test samples)\nAccuracy: {accuracy:.3f}")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    print(f"Saved confusion matrix to {output_path}")
    plt.show()
    plt.close(fig)


def create_random_forest(data_is_balanced: bool = DATA_IS_BALANCED):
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
    """
    Binary classification with Leave-One-Out on the augmented pool.


    Leave-One-Out is performed over ORIGINAL samples of the two classes only:
      * Each fold holds out exactly one ORIGINAL sample as the test sample.
      * Training data = all remaining ORIGINAL samples of the pair + ALL
        synthetic samples of the pair.
      * Synthetic samples are NEVER used as a test sample.

    All predictions therefore come from original samples, so every metric is
    computed on real data only. Feature importances are collected per fold.
    """

    # Restrict to the two classes of this pair.
    pair_mask = y.isin([class_a, class_b]).to_numpy()

    X_values = X.to_numpy()[pair_mask]
    y_values = y.to_numpy()[pair_mask]
    is_orig_values = is_original.to_numpy()[pair_mask]

    n = X_values.shape[0]

    # Positions (within this pair) of the original samples -> the only rows we
    # are ever allowed to hold out for testing.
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

        # Scale per fold, fitting only on the training rows (no leakage from the
        # held-out original sample).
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


def plot_binary_accuracies(binary_results, output_path: Path):
    """
    Plot accuracy for each binary classification experiment.
    """

    names = list(binary_results.keys())
    accuracies = [binary_results[name]["accuracy"] for name in names]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(names, accuracies, color="skyblue", edgecolor="black")

    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Binary classification task")
    ax.set_title("Binary classification accuracy using LOO")

    for bar, acc in zip(bars, accuracies):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{acc:.3f}",
            ha="center",
            va="bottom",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    print(f"Saved binary accuracy plot to {output_path}")
    plt.show()
    plt.close(fig)

def plot_accuracy_vs_pruning_steps(elimination_results, output_dir: Path):
    """One figure PER pair: LOO accuracy across all pruning steps.

    x-axis = number of features remaining at that step (inverted, so pruning
    progresses left -> right). y-axis = LOO accuracy on original samples only.
    The best step is marked and labelled.
    """

    for pair_name, result in elimination_results.items():
        history = result["history"]

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(
            history["n_features"],
            history["accuracy"],
            marker="o",
            markersize=5,
            linewidth=2,
            color="tab:blue",
        )

        # Mark and label the best step.
        best_n_features = len(result["best_features"])
        best_accuracy = result["best_accuracy"]

        ax.scatter(
            best_n_features,
            best_accuracy,
            s=170,
            color="tab:red",
            edgecolor="white",
            linewidth=2,
            zorder=5,
            label=f"Best: {best_accuracy:.3f} ({best_n_features} features)",
        )
        ax.annotate(
            f"{best_accuracy:.3f} ({best_n_features} feat.)",
            xy=(best_n_features, best_accuracy),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )

        # Pruning removes features, so read left -> right as the process advances.
        ax.invert_xaxis()

        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
        ax.set_xlabel("Number of features remaining (pruning progresses left to right)", fontsize=12)
        ax.set_ylabel("LOO accuracy (original samples only)", fontsize=12)
        ax.set_title(f"Accuracy across feature-pruning steps: {pair_name}", fontsize=14)
        ax.legend(loc="lower left")

        output_path = output_dir / f"accuracy_vs_pruning_steps_{result['pair']}.png"

        fig.tight_layout()
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        print(f"Saved accuracy-vs-pruning-steps plot to {output_path}")
        plt.show()
        plt.close(fig)

def save_accuracy_table(elimination_results, output_path: Path):
    """Save the accuracy of every pruning step, for every pair, to one CSV."""

    frames = []

    for pair_name, result in elimination_results.items():
        history = result["history"][["step", "n_features", "accuracy", "f1"]].copy()
        history.insert(0, "pair", pair_name)

        # Flag the step the greedy search selected as best for this pair.
        history["is_best_step"] = history["step"] == result["best_step"]

        frames.append(history)

    accuracy_df = pd.concat(frames, ignore_index=True)
    accuracy_df.to_csv(output_path, index=False)

    print(f"Saved accuracy per pruning step ({len(accuracy_df)} rows) to {output_path}")

    return accuracy_df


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
):
    """
    For one binary pair:

    1. Start with all current features.
    2. Train LOO Random Forest (testing only on ORIGINAL samples).
    3. Rank features.
    4. Remove the lowest-ranked feature.
    5. Repeat until min_features remains.
    6. Return the feature subset with the best accuracy.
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

        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1      : {f1:.4f}")

        if save_each_step_ranking:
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

        # Save best result.
        # If accuracy ties, choose the model with fewer features.
        if (
            accuracy > best_accuracy
            or (
                accuracy == best_accuracy
                and len(remaining_features) < len(best_features)
            )
        ):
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

    history_path = output_dir / f"feature_elimination_history_{pair_name}.csv"
    history_df.to_csv(history_path, index=False)

    print(f"Saved elimination history to {history_path}")

    best_features_path = output_dir / f"best_features_{pair_name}.txt"
    with open(best_features_path, "w", encoding="utf-8") as f:
        f.write(f"Pair: {class_a} vs {class_b}\n")
        f.write(f"Best step: {best_step}\n")
        f.write(f"Best accuracy: {best_accuracy:.4f}\n")
        f.write(f"Best F1: {best_f1:.4f}\n")
        f.write(f"Number of selected features: {len(best_features)}\n\n")

        f.write("Selected features:\n")
        for feature in best_features:
            f.write(f"{feature}\n")

        f.write("\nFeatures removed before best step:\n")
        for feature in best_removed_features:
            f.write(f"{feature}\n")

    print(f"Saved best features to {best_features_path}")

    # Boxplots are drawn from ORIGINAL samples only, so they reflect the real
    # (non-synthetic) feature distributions.
    orig_mask = is_original.to_numpy()

    # --------------------------------------------------
    # Plot boxplot of best features with all 3 classes (original samples only)
    # --------------------------------------------------
    X_orig = X.loc[orig_mask]
    y_orig = y.loc[orig_mask]

    plot_features_boxplot(
        X=X_orig[best_features],
        y=y_orig,
        class_names=sorted(y_orig.unique().tolist()),
        output_path=output_dir / f"best_features_boxplot_3_classes_{pair_name}.png",
        title=f"Best selected features for {class_a} vs {class_b} - all 3 classes (original samples)",
    )

    # --------------------------------------------------
    # Plot boxplot of best features with only the 2 pair classes (original only)
    # --------------------------------------------------
    pair_orig_mask = orig_mask & y.isin([class_a, class_b]).to_numpy()

    plot_features_boxplot(
        X=X.loc[pair_orig_mask, best_features],
        y=y.loc[pair_orig_mask],
        class_names=[class_a, class_b],
        output_path=output_dir / f"best_features_boxplot_2_classes_{pair_name}.png",
        title=f"Best selected features for {class_a} vs {class_b} - only pair classes (original samples)",
    )

    # Plot final/best confusion matrix
    plot_confusion_matrix(
        best_result["confusion_matrix"],
        best_result["classes"],
        best_result["accuracy"],
        output_dir / f"best_confusion_matrix_{pair_name}.png",
    )

    # Plot ranking for the best feature subset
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


def main():

    df, X, y, is_original = load_augmented_data(DATA_PATH)

    n_original = int(is_original.sum())
    n_synthetic = int((~is_original).sum())

    print(f"Loaded augmented data: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"  Original samples : {n_original}")
    print(f"  Synthetic (SMOTE): {n_synthetic}")
    print(f"Features ({len(X.columns)}): {list(X.columns)}")
    print("Class distribution (all rows):")
    print(y.value_counts().to_string())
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

    for class_a, class_b in binary_pairs:
        pair_name = f"{class_a} vs {class_b}"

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
            min_features=1,
            save_each_step_ranking=False,
        )

        elimination_results[pair_name] = result

    plot_accuracy_vs_pruning_steps(elimination_results, OUTPUT_DIR)
    save_accuracy_table(
        elimination_results,
        OUTPUT_DIR / "accuracy_per_pruning_step_all_pairs.csv",
    )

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


if __name__ == "__main__":
    main()
