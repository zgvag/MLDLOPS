import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression

def prepare_data(df):
    X = df.drop(columns=["price", "listing_id", "snapshot_date"])
    y = df["price"]
    return train_test_split(X, y, test_size=0.2, random_state=42)

def create_pipeline(X):
    num_features = X.select_dtypes(include=np.number).columns.tolist()
    cat_features = X.select_dtypes(exclude=np.number).columns.tolist()
    num_transformer = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_transformer = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    preprocessor = ColumnTransformer([("num", num_transformer, num_features), ("cat", cat_transformer, cat_features)])
    return Pipeline([("preprocessor", preprocessor), ("model", LinearRegression())])