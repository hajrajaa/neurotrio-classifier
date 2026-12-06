from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

# this runs after binary_classification:

from binary_classification import (
    DATA_PATH,
    FEATURE_SUMMARY_PATH,
    ID_COL,
    ORIGIN_ORIGINAL,
    OUTPUT_DIR,
    create_random_forest,
    load_augmented_data,
    plot_confusion_matrix,
)


def parse_feature_list(feature_string):
    """
    Convert selected_features string from CSV into a Python list.
    Example:
    'B1-AlertE, B2-CongE, B3-ValidityE'
    ->
    ['B1-AlertE', 'B2-CongE', 'B3-ValidityE']
    """

    if pd.isna(feature_string):
        return []

    return [
        feature.strip()
        for feature in str(feature_string).split(",")
        if feature.strip()
    ]


def load_pair_feature_sets_from_csv(summary_csv_path: Path, valid_features):
    """
    Load the selected feature set for each pair from:
    feature_elimination_summary_all_pairs.csv (written by
    binary_classification_augmented.py).

    Expected columns:
    - pair
    - selected_features
    """

    summary_df = pd.read_csv(summary_csv_path)

    required_columns = ["pair", "selected_features"]
    missing_columns = [
        col for col in required_columns
        if col not in summary_df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Missing columns in {summary_csv_path}: {missing_columns}"
        )

    pair_feature_sets = {}

    for _, row in summary_df.iterrows():
        pair_name = str(row["pair"]).strip()

        if " vs " in pair_name:
            class_a, class_b = pair_name.split(" vs ")
        elif "_vs_" in pair_name:
            class_a, class_b = pair_name.split("_vs_")
        else:
            raise ValueError(
                f"Cannot understand pair name: {pair_name}. "
                "Expected format like 'ADHD vs TD'."
            )

        class_a = class_a.strip()
        class_b = class_b.strip()

        selected_features = parse_feature_list(row["selected_features"])

        missing_features = [
            feature for feature in selected_features
            if feature not in valid_features
        ]

        if missing_features:
            raise KeyError(
                f"For pair {pair_name}, these features are not in X columns:\n"
                f"{missing_features}"
            )

        pair_feature_sets[(class_a, class_b)] = selected_features

    print("Loaded selected feature sets from CSV:")
    for (class_a, class_b), features in pair_feature_sets.items():
        print(f"{class_a} vs {class_b}: {len(features)} features")
        for feature in features:
            print(f"  - {feature}")
        print()

    return pair_feature_sets


def run_pairwise_voting_loo_with_saved_features(
    X: pd.DataFrame,
    y: pd.Series,
    is_original: pd.Series,
    pair_feature_sets: dict,
):
    """
    Three-way classification by one-vs-one voting, using the feature set that
    binary_classification_augmented selected for each pair.

    This follows the SAME rules as the augmented binary runs:
      * Leave-One-Out is performed over ORIGINAL samples only. A synthetic
        SMOTE sample is never used as the held-out test sample.
      * For each pair's binary classifier, the training data is every remaining
        row of that pair -- the remaining ORIGINAL samples PLUS all synthetic
        samples of the two classes. Only the single held-out original sample is
        excluded.
      * SMOTE is never re-applied; the synthetic rows already exist in the data.

    Each pair votes for one of its two classes; the class with the most votes
    wins, ties broken by summed predicted probability.
    """

    class_names = sorted(y.unique().tolist())

    X_numeric = X.apply(pd.to_numeric, errors="coerce")

    y_values = y.to_numpy()
    is_orig_values = is_original.to_numpy()
    n = len(y_values)

    # The only rows we are ever allowed to hold out for testing.
    original_positions = np.where(is_orig_values)[0]

    y_true = []
    y_pred = []
    votes_per_sample = []
    test_indices_saved = []

    for test_pos in original_positions:
        y_test = y_values[test_pos]

        votes = {cls: 0 for cls in class_names}
        probability_scores = {cls: 0.0 for cls in class_names}

        for (class_a, class_b), selected_features in pair_feature_sets.items():

            # Training pool for this pair: all rows of the two classes except
            # the held-out original test sample. This includes the remaining
            # original samples AND all synthetic samples of the pair.
            in_pair = np.isin(y_values, [class_a, class_b])
            train_mask = in_pair.copy()
            train_mask[test_pos] = False

            X_train_pair = X_numeric.iloc[train_mask][selected_features]
            y_train_pair = y_values[train_mask]

            X_test_pair = X_numeric.iloc[[test_pos]][selected_features]

            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_pair)
            X_test_scaled = scaler.transform(X_test_pair)

            rf = create_random_forest()
            rf.fit(X_train_scaled, y_train_pair)

            pred = rf.predict(X_test_scaled)[0]
            votes[pred] += 1

            proba = rf.predict_proba(X_test_scaled)[0]
            for cls, p in zip(rf.classes_, proba):
                probability_scores[cls] += p

        max_votes = max(votes.values())
        candidates = [
            cls for cls, count in votes.items()
            if count == max_votes
        ]

        if len(candidates) == 1:
            final_pred = candidates[0]
        else:
            final_pred = max(candidates, key=lambda cls: probability_scores[cls])

        y_true.append(y_test)
        y_pred.append(final_pred)
        votes_per_sample.append(votes)
        test_indices_saved.append(test_pos)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=class_names)

    return {
        "classes": class_names,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "votes_per_sample": votes_per_sample,
        "test_indices": np.array(test_indices_saved),
    }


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
    print("NOTE: voting is tested ONLY on original samples; synthetic rows are "
          "training-only.")
    print()

    # --------------------------------------------------
    # Load selected feature sets from the binary summary CSV
    # --------------------------------------------------
    pair_feature_sets = load_pair_feature_sets_from_csv(
        summary_csv_path=FEATURE_SUMMARY_PATH,
        valid_features=list(X.columns),
    )

    # --------------------------------------------------
    # Run final voting
    # --------------------------------------------------
    print("=" * 90)
    print("Running final pairwise voting using selected feature sets from CSV")
    print("=" * 90)

    final_result = run_pairwise_voting_loo_with_saved_features(
        X=X,
        y=y,
        is_original=is_original,
        pair_feature_sets=pair_feature_sets,
    )

    print(f"Final voting accuracy  : {final_result['accuracy']:.4f}")
    print(f"Final voting precision : {final_result['precision']:.4f}")
    print(f"Final voting recall    : {final_result['recall']:.4f}")
    print(f"Final voting F1        : {final_result['f1']:.4f}")
    print()

    print("Final voting confusion matrix:")
    print(pd.DataFrame(
        final_result["confusion_matrix"],
        index=final_result["classes"],
        columns=final_result["classes"],
    ))
    print()

    plot_confusion_matrix(
        final_result["confusion_matrix"],
        final_result["classes"],
        final_result["accuracy"],
        OUTPUT_DIR / "confusion_matrix_final_voting_from_saved_best_features.png",
    )

    # --------------------------------------------------
    # Save predictions (original samples only)
    # --------------------------------------------------
    predictions_df = pd.DataFrame({
        ID_COL: df.iloc[final_result["test_indices"]][ID_COL].values,
        "true_label": final_result["y_true"],
        "predicted_label": final_result["y_pred"],
    })

    for cls in final_result["classes"]:
        predictions_df[f"votes_{cls}"] = [
            votes.get(cls, 0)
            for votes in final_result["votes_per_sample"]
        ]

    predictions_path = OUTPUT_DIR / "final_voting_predictions_from_saved_best_features.csv"
    predictions_df.to_csv(predictions_path, index=False)

    print(f"Saved final voting predictions to {predictions_path}")


if __name__ == "__main__":
    main()
