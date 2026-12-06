# ADHD, DD & TD Classification

Machine learning code for classifying subjects into three groups: **ADHD**, **DD** and **TD**, using features from an attention task.

**Authors:** Rajaa Haj, Natalie Mosleh

> This repository contains code only. The dataset and results are not included, as the work is not yet published.

## Overview

Each subject completed an attention task in three consecutive blocks (B1, B2, B3). Seven attention measures were recorded in each block:

`ValidityE`, `CongE`, `AlertE`, `ValidityXCong`, `AlertXcong`, `ValidityXAlert`, `CongXValidityXAlertness`

The project explores two approaches:

1. **Direct three-way classification**: a single Random Forest model that predicts ADHD, DD or TD.
2. **Pairwise classification with voting**: three binary models (ADHD vs TD, ADHD vs DD, DD vs TD), each with its own selected features, combined into a three-way prediction by majority vote.

## Method

- **Feature engineering:** for `ValidityE`, `CongE` and `AlertE`, change-across-blocks features are added (B2 − B1, B3 − B2, B3 − B1), giving 30 features in total.
- **Class balancing:** SMOTE is applied once to balance the groups. Each row is tagged as `ORIGINAL` or `SMOTE`. Synthetic rows are used for training only; every test case is a real subject.
- **Model:** `RandomForestClassifier` with a fixed random seed (42) for reproducibility.
- **Validation:** Leave-One-Out cross-validation over the real subjects. Feature scaling is fitted inside each fold on the training rows only.
- **Feature pruning:** features are ranked by how often they appear among the top three most important features across folds, and the weakest feature is removed step by step.
- **Random-label test:** the full pruning and validation procedure is repeated with shuffled labels to check that the selected features carry real signal.
- **Voting:** each binary model votes for one of its two groups; the group with the most votes is the final prediction, with ties broken by summed predicted probabilities.

## Files

| Script | What it does |
|---|---|
| `prepare_data.py` | Reads the raw data, builds the change-across-blocks features, applies SMOTE and saves `smote_augmented_dataset.xlsx` |
| `3-way-classification.py` | Trains the three-class model with Leave-One-Out and produces a confusion matrix, feature ranking, box plots and a 3D PCA plot |
| `binary_classification.py` | Runs the three pairwise tasks with automatic feature pruning and writes a summary CSV of selected features |
| `binary_classification_randomization.py` | Repeats the pairwise pruning with shuffled labels (random-label test) |
| `three_way_voting.py` | Combines the three binary models into a three-way prediction by majority vote |

## Run order

```bash
python prepare_data.py                          # 1. run once; all later steps read its output
python 3-way-classification.py                  # 2. direct three-class model
python binary_classification.py                 # 3. pairwise models + feature selection
python binary_classification_randomization.py   # 4. random-label test
python three_way_voting.py                      # 5. final voting classifier
```

Notes:

- Steps 2 to 5 all read `smote_augmented_dataset.xlsx`, produced by step 1.
- `three_way_voting.py` imports settings from `binary_classification.py` and needs the summary CSV from step 3 (or 4).
- Feature pruning for the three-way model is done manually by adding feature names to `EXCLUDED_FEATURES` in `3-way-classification.py`.

## Data

The scripts expect the raw data file `DataWithBlock.xlsx` in the same folder, with a subject ID column `Sub`, a label column `Group` (ADHD / DD / TD), and the seven measures for each block named `B1-<measure>`, `B2-<measure>`, `B3-<measure>`. The data is not included in this repository.

## Requirements

- Python 3
- pandas, numpy, scikit-learn, imbalanced-learn, matplotlib, seaborn, openpyxl

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn openpyxl
```
