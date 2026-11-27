import pandas as pd # type: ignore
import numpy as np  # type: ignore
from catboost import CatBoostRegressor # type: ignore
from sklearn.model_selection import train_test_split # type: ignore

df = pd.read_csv("train.csv")
ex_col = ["project_id", "hours_spent", "log_hours", "hours_bucket"]

X = df.drop(columns=ex_col).copy();
y = df["hours_spent"]

cat_col = [ "commit_cadence", "author_account_age_years", "primary_language", "framework", "hosting_type", "project_category", "author_prior_projects"]

bool_col = X.select_dtypes(include=["bool"]).columns
X[bool_col] = X[bool_col].astype("int8")

boolobj_col = ["has_custom_art", "is_mobile_responsive", "is_multiplayer", "mentions_ai_api", "is_clone_or_tutorial"]

for col in boolobj_col : X[col] = X[col].map({
    True : 1,
    False : 0,
    "True" : 1,
    "False" : 0
})

for col in cat_col: X[col] = X[col].fillna("Unknown").astype(str)

X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)

y_train_log = np.log1p(y_train)
y_valid_log = np.log1p(y_valid)

model = CatBoostRegressor(
    iterations = 1500,
    depth=7,
    learning_rate=0.06,
    loss_function="RMSE",
    random_strength = 1,
    eval_metric="RMSE",
    random_seed=42,
    verbose=100
)

model.fit(
    X_train,
    y_train_log,
    cat_features=cat_col,
    eval_set=(X_valid, y_valid_log),
    early_stopping_rounds=150
)

importance = model.get_feature_importance()

importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": importance
    })

importance_df = importance_df.sort_values(
    by = "importance",
    ascending = False
)

print("\nImportance of 20 columns")
print(importance_df.head(20).to_string(index=False))

pred_log=model.predict(X_valid)
predictions = np.expm1(pred_log)
predictions = np.clip(predictions,0,None)

rsmle = np.sqrt(np.mean((np.log1p(predictions)-np.log1p(y_valid))**2))

print("\nRSMLE :", round(rsmle, 5))
print("\nBest iteration:", model.best_iteration_)