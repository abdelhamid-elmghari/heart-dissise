# Heart Disease Prediction — Cleveland Dataset

Clean, end-to-end machine learning project comparing six classifiers on the **UCI Cleveland Heart Disease** dataset, matching the methodology, metrics, figures, and statistical comparisons in `article/article.pdf`.

## Project Structure

```text
heart-dissise/
├── notebook/
│   └── heart-dissise-v1.ipynb
├── images/
│   ├── binary_class_distribution.png
│   ├── pairplot_continuous_features.png
│   ├── key_attribute_distributions.png
│   ├── outliers_before_after_iqr_capping.png
│   ├── model_performance_comparison_validation.png
│   ├── confusion_matrices_all_models_validation.png
│   ├── confusion_matrix_validation_logistic_regression.png
│   ├── roc_curves_comparison_validation.png
│   ├── precision_recall_curves_validation.png
│   └── confusion_matrix_test_logistic_regression.png
├── article/
│   └── article.pdf
├── processed.cleveland.data
├── requirements.txt
├── .gitignore
└── README.md
```

## Folder Contents

| Path | Description |
| :--- | :--- |
| `notebook/heart-dissise-v1.ipynb` | Clean, executed Jupyter notebook (titles only, no code comments) |
| `processed.cleveland.data` | UCI Cleveland Heart Disease dataset (303 patients, 14 columns) |
| `article/article.pdf` | Reference research article |
| `images/binary_class_distribution.png` | Bar chart of binary target classes (`0` vs `1`) |
| `images/pairplot_continuous_features.png` | Pair plot and KDE distributions for `age`, `trestbps`, and `chol` |
| `images/key_attribute_distributions.png` | Pie charts of `sex`, `cp`, and `fbs` |
| `images/outliers_before_after_iqr_capping.png` | Boxplots before vs. after IQR capping on `X_train` |
| `images/model_performance_comparison_validation.png` | Grouped bar chart comparing Accuracy, F1, ROC-AUC, MCC, and PR AUC across all six models |
| `images/confusion_matrices_all_models_validation.png` | Validation confusion matrices for all six classifiers |
| `images/confusion_matrix_validation_logistic_regression.png` | Validation confusion matrix for Logistic Regression |
| `images/roc_curves_comparison_validation.png` | ROC curves comparing all six models on validation |
| `images/precision_recall_curves_validation.png` | Precision–Recall curves comparing all six models on validation |
| `images/confusion_matrix_test_logistic_regression.png` | Final held-out test confusion matrix for Logistic Regression |
| `requirements.txt` | Python dependencies |

## Comparisons Included (Matching `article/article.pdf`)

1. **Exploratory Visuals:** Binary class distribution, continuous feature pair plot, and key attribute pie charts (`sex`, `cp`, `fbs`).
2. **Preprocessing & Scaling:** Median/mode imputation vs. KNN imputation, `ColumnTransformer` encoding/scaling, and scaling comparison (`None` vs. `MinMaxScaler` vs. `StandardScaler`) for both Accuracy and ROC-AUC.
3. **Outlier Capping:** IQR capping (Winsorizing) fitted strictly on `X_train` with before/after boxplots.
4. **Six-Model Validation Comparison:** Accuracy, F1-Score, ROC-AUC, PR AUC, Brier Score, TN/FP/FN/TP, Precision, Recall, Balanced Accuracy, MCC, and Log Loss.
5. **Model Visuals:** Grouped metric bar chart, 6-model confusion matrices grid, ROC curves, and Precision–Recall curves (with both Average Precision and trapezoidal area).
6. **Paired Statistical Testing:** Exact McNemar test with Holm adjustment comparing Logistic Regression against each of the other five models on validation.
7. **Overfitting & Stability Check:** Train vs. Validation vs. 3×5 Repeated Stratified Cross-Validation (`seed=267`) with paired AUC differences.
8. **Threshold Sweep:** Logistic Regression validation metrics at cutoffs `0.25`, `0.40`, `0.50`, `0.60`, and `0.75`.
9. **Final Test Evaluation:** Held-out test metrics (`Accuracy = 0.8852`, `ROC-AUC = 0.9567`), 95% Wilson confidence intervals, classification report, and confusion matrix.

## How to Run

```bash
pip install -r requirements.txt
cd notebook
jupyter nbconvert --to notebook --execute --inplace heart-dissise-v1.ipynb
```
