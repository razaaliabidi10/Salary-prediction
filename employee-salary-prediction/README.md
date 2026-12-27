# Employee Salary Prediction System

A machine learning application that estimates the yearly salary (USD) of a professional software developer.
Built for Task 04 of the Devixo Solutions AI/ML Internship.

**Author:** Raza ali

**Live app:** [add your Streamlit link here](https://salary-prediction-e9atapp33wq9ancrkrujwmu.streamlit.app/)

## Objective
Take a user's details, process them, predict a salary and show it in an interactive interface.

## Dataset
[Stack Overflow Developer Survey 2024](https://survey.stackoverflow.co/), used under the Open Database License (ODbL),
downloaded from the [TidyTuesday mirror](https://github.com/rfordatascience/tidytuesday/tree/main/data/2024/2024-09-03).
65,437 responses, 19,819 rows after cleaning.

## Technologies
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib, Streamlit, Git and GitHub.

## Workflow
1. Cleaning: professional developers only, missing salaries and duplicates removed, salaries limited to 5k to 400k USD.
2. Exploratory analysis with 17 charts.
3. Feature engineering, median imputation, scaling and one-hot encoding. Country outliers removed from training data only.
4. Six models and a baseline, compared with 5-fold cross-validation.
5. Tuning of the two best models with RandomizedSearchCV.
6. Salary range from 10th and 90th percentile models.

## Results on test data
| Model | MAE | RMSE | R² |
|---|---|---|---|
| Hist Gradient Boosting | $25,735 | $40,827 | 0.57 |
| Gradient Boosting | $26,415 | $41,800 | 0.55 |
| Random Forest | $26,968 | $42,094 | 0.54 |
| Linear Regression | $26,850 | $42,023 | 0.54 |
| Decision Tree | $28,747 | $43,672 | 0.51 |
| KNN | $30,462 | $45,909 | 0.45 |
| Baseline (median) | $45,368 | $63,668 | -0.05 |

Final model: Hist Gradient Boosting. Tuning did not improve its cross-validation score, so the default settings are used.

## Major findings
1. The clean dataset has 19,819 developers from 154 countries.
2. Median salary is $70,000 and mean salary is $84,378, so the distribution is right-skewed.
3. The most common country is United States of America (20.7% of rows).
4. By country, median salary is highest for United States of America ($145,000) and lowest for India ($21,534).
5. By job role, median salary is highest for Senior Executive (C-Suite, VP, etc.) ($114,649) and lowest for Academic researcher ($44,518).
6. By education level, median salary is highest for Professional degree (JD, MD, Ph.D, Ed.D, etc.) ($85,925) and lowest for Secondary school (e.g. American high school, German Realschule or Gymnasium, etc.) ($49,286).
7. By company size, median salary is highest for 10,000 or more employees ($95,541) and lowest for 2 to 9 employees ($53,262).
8. By work mode, median salary is highest for Remote ($80,000) and lowest for In-person ($49,671).
9. The correlation between professional experience and salary is 0.38.
10. The most important model feature is country, followed by years_professional and job_role.
11. Hist Gradient Boosting has a test MAE of $25,735 and R2 of 0.57, against an MAE of $45,368 for the baseline.

## Project structure
```
app.py              Streamlit application
notebooks/          Full analysis and training notebook
data/               Raw and cleaned data
models/             Saved models
images/             Charts
reports/            Result tables and insights
```

## How to run
Use Python 3.12.
```
pip install -r requirements.txt
streamlit run app.py
```
To retrain, open `notebooks/salary_prediction.ipynb` in Google Colab and choose Runtime, then Run all.

## Limitations
- Self-reported survey data from 2024, covering developers only.
- Some countries have very few responses.
- The model misses factors such as employer and negotiation, and tends to underestimate very high salaries.
- The salary range is approximate.

## Future improvements
Add newer survey years, include programming languages as features and calibrate the salary range.
