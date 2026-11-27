import pandas as pd # type: ignore
import numpy as np  # type: ignore
from catboost import CatBoostRegressor # type: ignore
from sklearn.model_selection import train_test_split # type: ignore

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

test_ids = test_df["project_id"].copy()
y = np.log1p(train_df["hours_spent"])

ex_col = ["project_id", "hours_spent", "log_hours", "hours_bucket"]

X_train = train_df.drop(columns=ex_col).copy()
X_test = test_df.drop(columns=ex_col, errors="ignore").copy()
X_test = X_test[X_train.columns]

cat_col = [ "commit_cadence", "author_account_age_years", "primary_language", "framework", "hosting_type", "project_category", "author_prior_projects"]

bool_cols = X_train.select_dtypes(include=["bool"]).columns.tolist()
for col in bool_cols:
    X_train[col] = X_train[col].astype("int8")
    X_test[col] = X_test[col].astype("int8")

boolobj_col = ["has_custom_art", "is_mobile_responsive", "is_multiplayer", "mentions_ai_api", "is_clone_or_tutorial"]

for col in boolobj_col : 
    mapping = {
        True: 1,
        False: 0,
        "True": 1,
        "False": 0
    }

    X_train[col] = X_train[col].map(mapping)
    X_test[col] = X_test[col].map(mapping)

for col in cat_col:
    X_train[col] = X_train[col].fillna("Unknown").astype(str)
    X_test[col] = X_test[col].fillna("Unknown").astype(str)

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
    y,
    cat_features=cat_col
)

pred_log = model.predict(X_test)
predictions = np.expm1(pred_log)
predictions = np.clip(predictions, 0, None)

submission = pd.DataFrame({
    "project_id": test_ids,
    "hours_spent": predictions
})

submission.to_csv("predictions.csv", index=False)

print("predictions.csv created successfully!")
print(submission.head())
print("Number of predictions:", len(submission))