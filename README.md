# Patient Health Risk Prediction

End-to-end machine learning pipeline that classifies patients as high or low risk from vitals, lab values and lifestyle factors.

> **Data note:** the dataset is synthetic, generated with `Faker` in `AI_Solstice.py`. It contains no real patient information.

## Approach
1. **Data generation, cleaning and EDA** (`AI_Solstice.py`): synthetic records, injected anomalies, anomaly handling and integrity checks.
2. **Modelling** (`pipeline_fixed.py`): one scikit-learn `Pipeline` (`ColumnTransformer` with `StandardScaler` and `OneHotEncoder`, then the model), so preprocessing is fit on training folds only. No leakage and no train/serve skew.
3. **Model selection**: Logistic Regression, Random Forest, Gradient Boosting and Decision Tree, compared with stratified cross-validation.
4. **Tuning**: `RandomizedSearchCV`. The test set is evaluated once at the end.
5. **Leakage control**: `Risk_Score` is a formula of several columns, so the circular drivers (`Tumor_Size_cm`, `Family_History_Cancer`) are excluded by default.

## Results (held-out test set)
| Metric | Baseline | Tuned |
|---|---|---|
| Accuracy | 0.815 | 0.840 |
| Precision | 0.794 | 0.854 |
| Recall | 0.850 | 0.820 |
| F1 | 0.821 | 0.837 |
| AUC | 0.887 | 0.904 |

![Confusion matrix](results/confusion_matrix_fixed.png)
![Feature importance](results/feature_importance_fixed.png)

## Run
```bash
pip install -r requirements.txt
python AI_Solstice.py        # optional: regenerate and clean the data
python pipeline_fixed.py train
python pipeline_fixed.py predict
```

## Structure
```
patient-risk-prediction/
├── README.md
├── requirements.txt
├── pipeline_fixed.py   # main entry point
├── AI_Solstice.py      # data cleaning / EDA
├── data/patient_data_cleaned.csv
└── results/
```
