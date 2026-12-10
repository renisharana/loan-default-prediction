# Loan Default Prediction

Predicting which home equity loan applicants will default, so a bank can review risky applications before approving them.

Capstone project for the **Applied AI and Data Science Program, MIT Professional Education** (2026).

**[Explore the interactive walkthrough](https://loan-default-renisha.vercel.app)**: the problem, the data, the models, and a slider to choose the bank's risk cut-off on the real test set.

## The problem

Bad loans erode the interest income that most retail-bank profit comes from, and manual underwriting is slow. The goal was a model that flags likely defaulters at application time and shows which applicant characteristics drive the risk, while staying explainable enough to support lending decisions.

Missing a real defaulter costs the bank far more than sending a good applicant to manual review, so **recall on the default class** was the primary metric. Precision, F1 and ROC-AUC were tracked so the model would not simply flag everyone.

## Data

The HMEQ dataset: 5,960 home equity loans, 12 applicant features and a target `BAD` (1 = defaulted or seriously delinquent). About 20% of loans defaulted. Several columns have missing values, with debt-to-income ratio (`DEBTINC`) missing for 21% of applicants.

## Approach

1. **Exploratory analysis** of distributions, default rates by segment, and correlations.
2. **Outliers:** capped continuous variables with the IQR rule instead of dropping rows. Count variables like delinquencies were left uncapped, since high values carry real risk information.
3. **Missing values:** median imputation for skewed numeric columns, mode for categorical ones.
4. **Models:** logistic regression as an interpretable baseline, then a decision tree, random forest and gradient boosting. Each was tuned for recall with stratified cross-validation, and class weights handled the 80/20 imbalance.
5. **Selection** on a stratified 30% hold-out test set.

## Results

| Model (test set) | Recall | Precision | F1 | Accuracy | ROC-AUC |
|---|---|---|---|---|---|
| **Tuned gradient boosting** | **77.3%** | 63.6% | 69.8% | 86.6% | 92.7% |
| Tuned decision tree | 75.1% | 61.3% | 67.5% | 85.6% | 86.1% |
| Tuned random forest | 74.8% | 62.4% | 68.0% | 86.0% | 91.5% |
| Logistic regression | 64.2% | 44.9% | 52.8% | 77.1% | 80.3% |
| Decision tree | 61.1% | 69.2% | 64.9% | 86.8% | 77.1% |
| Random forest | 59.9% | 85.6% | 70.5% | 90.0% | 96.2% |

The **tuned gradient boosting model** was selected. It catches 276 of the 357 defaulters in the test set, the highest recall of any model, while keeping ROC-AUC above 92%. The untuned random forest ranks applicants best (highest ROC-AUC) but misses 40% of defaulters at its default threshold.

![Model comparison](images/model_comparison.png)

<img src="images/confusion_matrix_gradient_boosting.png" alt="Confusion matrix for tuned gradient boosting" width="420">

**What drives default risk** (gradient boosting feature importance): debt-to-income ratio dominates (61%), followed by delinquent credit lines (13%), age of the oldest credit line (7%) and derogatory reports (4%). Loan amount on its own says little about risk.

## Recommendations

- Use the model as a **risk-screening layer**, not an automatic approve/reject engine. Send high-risk and borderline applicants to manual underwriting.
- Score applicants into risk bands using predicted probabilities, and set the cut-off with the credit-risk team based on the trade-off between losses and rejected good customers.
- Monitor recall, precision, approval rate and default rate over time, and review for fairness before deployment.

An illustrative estimate in the notebook (10,000 applications a year, 40% loss given default, $50 review cost) puts the net benefit at roughly **$2.8M a year**. That figure rests on stated assumptions and would need validating against a real portfolio.

## What I'd do next

- Add missing-value indicator features. `DEBTINC` is both the most important feature and the most often missing, so whether it was reported may itself be a signal.
- Tune the decision threshold and calibrate probabilities.
- Validate on more recent applications before any production use.

## Run it

```sh
pip install -r requirements.txt
jupyter notebook notebooks/loan_default_prediction.ipynb
```

Library versions are pinned so the results above reproduce exactly. Newer scikit-learn releases give slightly different random forest results.

## Repository

| Path | Contents |
|---|---|
| `notebooks/loan_default_prediction.ipynb` | Full analysis, models and write-up, with outputs |
| `data/hmeq.csv` | HMEQ home equity loan dataset |
| `images/` | Figures used in this README |
| `web/` | Interactive walkthrough (deployed on Vercel) |
| `scripts/export_web_data.py` | Re-runs the final model and writes `web/data.json` |

Data: the HMEQ dataset, from Baesens, Roesch & Scheule, *Credit Risk Analytics* (Wiley, 2016), used here for educational purposes.
