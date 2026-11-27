import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split

df = pd.read_csv("train.csv")
ex_col = ["project_id", "hours_spent", "log_hours", "hours_bucket"]
X = df.drop(columns=ex_col).copy();
y = df["hours_spent"]
cat_col = [ "primary_language", "framework", "hosting_type", "project_category", "author_prior_projects"]
bool_col = X.select_dtypes(include=["bool"]).columns
X[bool_col] = X[bool_col].astype("int8")

boolobj_col = ["has_custom_art", "is_mobile_responisve", "is_multiplayer", "mentions_ai_api", "is_clone_or_tutorial"]