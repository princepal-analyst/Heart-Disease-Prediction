# Heart Disease Prediction

Classification project that predicts whether a patient is likely to have heart disease from 13 clinical measurements.

> ⚠️ **Educational project only — not a medical device.** Never use it to diagnose, treat or rule out any condition.

## Project structure
```
heart_disease_prediction/
├── heart_disease_prediction.ipynb   # full analysis (already executed, outputs included)
├── generate_data.py                 # creates the synthetic sample dataset
├── app.py                           # Streamlit web interface
├── data/heart.csv                   # dataset (synthetic, UCI-style columns)
├── images/                          # charts exported by the notebook
├── models/                          # trained model + metrics (created by the notebook)
└── requirements.txt
```

## How to run
```bash
pip install -r requirements.txt
streamlit run app.py              # opens http://localhost:8501
```
Optional — view or re-run the analysis (this retrains and overwrites the saved model):
```bash
jupyter notebook heart_disease_prediction.ipynb     # Run → Run All Cells
python generate_data.py                             # regenerate the sample data (then re-run the notebook)
```

## Workflow
1. Load & inspect data
2. Clean – remove duplicates; impossible cholesterol / blood-pressure values become missing; imputation happens inside the pipeline (no leakage)
3. Explore – class balance, numeric features by outcome, disease rate by category, correlations
4. Pipeline – median-impute + scale numeric features, most-frequent-impute + one-hot categorical features
5. Models – Logistic Regression, Random Forest, Gradient Boosting, SVM (stratified 80/20 split, 5-fold CV)
6. Evaluate – accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curves, threshold trade-off, permutation importance

## Streamlit interface
- **Risk check** – enter patient details; get a model-estimated probability, a low/moderate/high band, the inputs pushing the estimate up, and a comparison with dataset averages
- **Explore data** – filter by sex, chest pain type and age; see disease rates and the raw table
- **Model performance** – metrics, comparison table, confusion matrix, ROC curves and feature importance

## Results (synthetic sample data, 600 test patients)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.747 | 0.739 | 0.685 | 0.711 | 0.830 |
| Support Vector Machine | 0.753 | 0.743 | 0.700 | 0.721 | 0.822 |
| Random Forest | 0.738 | 0.725 | 0.685 | 0.704 | 0.816 |
| Gradient Boosting | 0.727 | 0.719 | 0.656 | 0.686 | 0.813 |

The best model is chosen by ROC-AUC. Because the sample data is synthetic (built from a logistic formula plus noise),
logistic regression naturally does best; real data will behave differently.

## Using real data
Download a real heart-disease CSV (e.g. the UCI Cleveland / Kaggle "Heart Disease" dataset), save it as `data/heart.csv` with the columns
`age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target` (target 1 = disease),
re-run the notebook, and the app updates automatically. Check the category coding of your file matches the one in the notebook's table
(some versions code `thal` or `cp` differently) and update the labels in `app.py` if needed.

## Limitations
Small, synthetic data; no external validation; the app's probabilities are not calibrated clinical risks.
