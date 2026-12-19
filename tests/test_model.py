
import pandas as pd
import pickle
from src.model import prepare_data, create_pipeline

def test_prepare_data():
    df = pd.DataFrame({"listing_id": range(20), "snapshot_date": ["2025-01-01"] * 20, "latitude": range(20), "longitude": range(20), "accommodates": range(1, 21), "room_type": ["Private room", "Entire home"] * 10, "price": range(100, 120)})
    X_train, X_test, y_train, y_test = prepare_data(df)
    assert len(X_train) == 16
    assert len(X_test) == 4
    assert "price" not in X_train.columns
    assert len(y_train) == 16
    assert len(y_test) == 4

def test_pipeline_predictions():
    df = pd.DataFrame({"latitude": range(20), "longitude": range(20), "accommodates": range(1, 21), "room_type": ["Private room", "Entire home"] * 10, "price": range(100, 120)})
    X = df.drop(columns=["price"])
    y = df["price"]
    pipeline = create_pipeline(X)
    pipeline.fit(X, y)
    predictions = pipeline.predict(X)
    assert len(predictions) == len(X)
    assert all(pd.notna(predictions))

def test_pipeline_save_load(tmp_path):
    df = pd.DataFrame({"latitude": range(20), "longitude": range(20), "accommodates": range(1, 21), "room_type": ["Private room", "Entire home"] * 10, "price": range(100, 120)})
    X = df.drop(columns=["price"])
    y = df["price"]
    pipeline = create_pipeline(X)
    pipeline.fit(X, y)
    original_predictions = pipeline.predict(X)
    model_path = tmp_path / "model.pkl"
    with open(model_path, "wb") as file:
        pickle.dump(pipeline, file)
    with open(model_path, "rb") as file:
        loaded_pipeline = pickle.load(file)
    loaded_predictions = loaded_pipeline.predict(X)
    assert (original_predictions == loaded_predictions).all()
