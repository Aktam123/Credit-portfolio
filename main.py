x = df.drop('Default', axis = 1)
y = df['Default']
from sklearn.model_selection 
import train_test_split X_train, X_test, y_train, y_test = train_test_split( x, y, test_size=0.2, random_state=42 )
X_train["CreditScore_norm"] = X_train["CreditScore"] / 850
X_test["CreditScore_norm"] = X_test["CreditScore"] / 850 
X_train = X_train.drop("CreditScore", axis=1)
X_test = X_test.drop("CreditScore", axis=1)
from xgboost import XGBClassifier 
xgb_model = XGBClassifier( n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42, use_label_encoder=False, eval_metric="logloss" ) 
xgb_model.fit(X_train, y_train) y_pred_xgb = xgb_model.predict(X_test)
from sklearn.metrics import accuracy_score, classification_report
print("XGBoost Accuracy:", accuracy_score(y_test, y_pred_xgb)) print(classification_report(y_test, y_pred_xgb))
















































