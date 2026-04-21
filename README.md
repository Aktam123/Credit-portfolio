# Credit-portfolio
Credit portfolio is created using ML algorithms  



# Credit Risk Analysis System (ML + XGBoost)

This project predicts whether a loan applicant will default using machine learning (XGBoost).

## Dataset
The dataset contains financial and personal information such as:
- Age
- Income
- Loan Amount
- Credit Score
- Employment details
- Debt-to-income ratio

Target:
- Default (0 = No default, 1 = Default)

- ## Data Preprocessing
- Dropped LoanID (not useful)
- Encoded categorical features using get_dummies()
- Normalized CreditScore (CreditScore / 850)

- ## Model
We used XGBoost Classifier because:
- Works well with tabular data
- Handles non-linear relationships
- Strong performance in financial prediction tasks

- ## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score

We focused on recall for Default class because missing risky clients is critical in banking.




