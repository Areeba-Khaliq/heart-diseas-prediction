# Heart Disease Prediction

This project uses machine learning to predict whether a patient has heart disease from basic health information such as age, blood pressure and chest pain type. It compares four models, and the notebook has simple notes explaining each step.

![Summary charts](summary.png)

## Results

**Test set** (184 patients the models never saw, before tuning)

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| XGBoost | 0.815 | 0.804 | 0.882 | 0.841 |
| Logistic Regression | 0.799 | 0.793 | 0.863 | 0.826 |
| Random Forest | 0.788 | 0.789 | 0.843 | 0.815 |
| Decision Tree | 0.723 | 0.743 | 0.765 | 0.754 |

**5-fold cross-validation** (all 920 patients, with Random Forest and XGBoost tuned)

| Model | Mean F1-score |
|---|---|
| Logistic Regression | 0.809 |
| Random Forest | 0.791 |
| XGBoost | 0.790 |

**What I learned**
- The top three models are very close. The gap between them is smaller than the normal ups and downs between folds, so there is no clear winner.
- Logistic Regression is a good choice because it is simple and easy to explain.
- Chest pain marked "asymptomatic", being male, ST depression and exercise-induced angina were the strongest signs of heart disease in this data.
- Tuning raised the cross-validation scores but did not improve the test scores.

**Try the app:** [Heart Disease Predictor on Hugging Face](https://huggingface.co/spaces/Areeba73/heart-disease-predictor)

## Dataset

The data has 920 patients from Cleveland, Hungary, Switzerland and Long Beach.

- Original source: [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) by Janosi, Steinbrunn, Pfisterer and Detrano ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [doi:10.24432/C52P4X](https://doi.org/10.24432/C52P4X))
- Kaggle version: [redwankarimsony/heart-disease-data](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)

The `heart_disease_uci.csv` file here was put together from the UCI files, using the same columns as the Kaggle version.

## Steps in the notebook

1. Load the data and turn the diagnosis into yes or no
2. Explore the data with charts
3. Clean it: drop columns with too many missing values, fix impossible zeros and fill in the gaps
4. Train Logistic Regression, Decision Tree, Random Forest and XGBoost
5. Compare them with accuracy, precision, recall, F1-score, confusion matrices and ROC curves
6. Tune Random Forest and XGBoost
7. Check the results with 5-fold cross-validation
8. See which health factors mattered most

## How to run it

1. Download this repository.
2. Install the libraries:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost notebook
   ```

3. Open the notebook and run all the cells:

   ```bash
   jupyter notebook heart-disease-prediction.ipynb
   ```

Keep `heart_disease_uci.csv` in the same folder as the notebook. The saved results used Python 3.11, scikit-learn 1.2.2 and XGBoost 2.0.3. Newer versions also work, but the XGBoost scores may change slightly.

## Files

| File | What it is |
|---|---|
| `heart-disease-prediction.ipynb` | The notebook |
| `heart_disease_uci.csv` | The data |
| `summary.png` | The summary charts shown above |


## Limitations

- The dataset is small and has missing values. Almost 1 in 5 cholesterol values had to be filled in.
- The models were not tested on patients from other hospitals.
- This is a learning project, **not a medical tool**. Please don't use it to make health decisions.

## Credits

- Data: UCI Machine Learning Repository
