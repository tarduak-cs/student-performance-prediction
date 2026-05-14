# Student Performance Predictor

EDA and linear regression on the [Student Performance Factors dataset](https://www.kaggle.com/) (Muhammad Ahmad) to figure out what actually drives exam scores — and whether the obvious factors (attendance, study hours, past grades) really beat the environmental/socioeconomic ones.

## Hypothesis

Attendance, hours studied, and previous scores would be the strongest predictors — stronger than family income, school type, or distance from home.

## Project Structure

```
├── run_model.ipynb                  # Main notebook: EDA + modeling pipeline
└── StudentPerformanceFactors.csv    # Source dataset (from Kaggle)
```

---

## Workflow

### 1. Data sourcing
Pulled the CSV via KaggleHub. Mix of academic, social, and environmental features with `Exam_Score` as the continuous target.

### 2. Cleaning
- Missing values in `Teacher_Quality`, `Parental_Education_Level`, and `Distance_From_Home`
- About 3.4% of rows had at least one null — dropped them
- One-hot encoded categoricals with `pd.get_dummies(drop_first=True)`
- Cast everything to int for modeling

### 3. EDA
- Histogram + KDE on exam score distribution
- Correlation heatmap across all features
- Regression plots for the top three predictors vs `Exam_Score`

Correlations with `Exam_Score`:

| Feature | r |
|---|---|
| Hours Studied | 0.58 |
| Attendance | 0.45 |
| Previous Scores | 0.17 |

Hours studied was the strongest predictor — stronger than previous scores, which I didn't expect. So the hypothesis only partially held up.

### 4. Modeling
- Linear regression from sklearn
- 80/20 train/test split, random_state=42
- Target: `Exam_Score`
- Features: everything after encoding

### 5. Evaluation

| Metric | Value |
|---|---|
| R² | ~0.73 |
| Cross-val R² (5-fold) | ~0.72 |

Residuals were randomly scattered around zero — no systematic pattern. The model tends to underpredict the top-scoring students, which makes sense — there are probably factors not in the dataset (motivation, exam-day stuff) that matter for outliers.

### 6. Feature importance
Ranked coefficients by absolute value. Hours studied, attendance, and a few encoded categoricals had the biggest positive coefficients.

## Key findings

- Hours studied is the strongest single predictor of exam performance
- Attendance is second
- Previous scores correlated less than expected — current habits matter more than past results
- Model explains roughly 73% of the variance in exam scores

## Next steps

- Add features the dataset doesn't have (study method, motivation, exam difficulty)
- Try Random Forests / boosted trees to catch the interactions linear regression misses
- More feature engineering

## Libraries

pandas, numpy, matplotlib, seaborn, scikit-learn

## Dataset

Student Performance Factors by Muhammad Ahmad — on Kaggle.