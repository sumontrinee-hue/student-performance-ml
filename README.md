# Predicting Student Academic Performance Using Machine Learning

## Project overview

This project investigates the prediction of students' examination scores using supervised machine learning regression models. It uses the **Student Performance Factors** dataset from Kaggle and compares six regression models using standard regression evaluation metrics.

**Target variable:** `Exam_Score`  
**Task:** Regression  
**Notebook:** `Student_Performance.ipynb`

## Dataset

The dataset is available on Kaggle:

- [Student Performance Factors — Kaggle](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors)

The original dataset contains 6,607 records and 20 columns: 19 predictor variables and the target variable, `Exam_Score`.

The notebook:
- Inspects the dataset and its missing values.
- Imputes missing values in `Teacher_Quality`, `Parental_Education_Level`, and `Distance_from_Home` using the mode.
- Removes the record with `Exam_Score = 101`.
- Uses the resulting 6,606 records for modelling.

The dataset file (`StudentPerformanceFactors.csv`) is not included here. Download it from Kaggle and place it in the working directory before running the notebook, or use the Kaggle download steps included in the notebook.

## Methods

The data is split into training and testing sets using an 80:20 split with `random_state=42`.

Preprocessing is performed using Scikit-learn pipelines and a `ColumnTransformer`:

- **Numerical features:** median imputation followed by `StandardScaler`.
- **Categorical features:** most-frequent imputation followed by one-hot encoding.
- Unseen categories are handled using `handle_unknown='ignore'`.

The six regression models compared are:

1. Linear Regression
2. Decision Tree Regressor
3. Decision Tree Regressor (`max_depth=5`)
4. Random Forest Regressor (100 trees)
5. Manually configured Random Forest Regressor (200 trees, `min_samples_leaf=2`)
6. Gradient Boosting Regressor

Model performance is evaluated using Mean Absolute Error (MAE), Mean Squared Error (MSE), Root Mean Squared Error (RMSE), and the coefficient of determination (R²).

## Test-set results

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Linear Regression | 0.415976 | 2.314240 | 1.521263 | 0.825000 |
| Decision Tree | 1.854009 | 13.844932 | 3.720878 | -0.046938 |
| Decision Tree (Depth 5) | 1.575944 | 5.718198 | 2.391275 | 0.567597 |
| Random Forest | 1.066755 | 3.869756 | 1.967169 | 0.707374 |
| Manually configured Random Forest | 1.027809 | 3.657327 | 1.912414 | 0.723437 |
| Gradient Boosting | 0.745467 | 2.891945 | 1.700572 | 0.781314 |

Linear Regression achieved the lowest test RMSE (1.521263) and highest test R² (0.825000) among the six models in this experiment. Gradient Boosting was the second-best model by these two metrics. The unrestricted Decision Tree performed poorly on the test set.

## Exploratory data analysis

The notebook includes:
- A histogram of examination scores.
- A pie chart showing the distribution of teacher quality.
- Scatterplots of examination scores against hours studied, previous scores, and attendance.
- An actual-versus-predicted plot for Linear Regression.

## How to run

The notebook was developed for Google Colab.

1. Download or clone this project.
2. Open `Student_Performance.ipynb` in Google Colab or a Jupyter environment.
3. Obtain the dataset from the Kaggle link above.
4. If using the notebook's Kaggle download cells in Colab, configure your Kaggle API credentials through Colab Secrets (`KAGGLE_USERNAME` and `KAGGLE_KEY`). Do not place API credentials directly in the notebook or commit them to GitHub.
5. Run the notebook cells in order.

For a local Jupyter environment, install the packages listed in `requirements.txt` and make sure `StudentPerformanceFactors.csv` is available in the notebook's working directory. The Kaggle credential setup cells use Google Colab-specific functionality and may need to be skipped or adapted when running locally.

## Tools and libraries

- Python
- Google Colab / Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Kaggle API (for downloading the dataset)

## Notes

The results reported here correspond to the train-test split and model configurations in the notebook. The manually configured Random Forest is not the result of a GridSearchCV-based hyperparameter search.

