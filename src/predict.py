import pandas as pd, joblib
from data_preprocessing import prepare_data

if __name__ == "__main__":
    model = joblib.load("models/demand_model.joblib")
    df = pd.read_csv("data/sample_demand.csv")
    X, _, _ = prepare_data(df)
    pred = model.predict(X.tail(1))
    print("Next day forecast:", round(float(pred[0]),2))
