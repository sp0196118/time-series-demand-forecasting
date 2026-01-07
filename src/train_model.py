from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error
import joblib

from utils import load_data
from data_preprocessing import prepare_data

def smape(y_true, y_pred):
    return (100/len(y_true))*((abs(y_pred-y_true))/((abs(y_true)+abs(y_pred))/2)).sum()

if __name__ == "__main__":
    df = load_data("data/sample_demand.csv")
    X, y, _ = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("MAPE:", round(mean_absolute_percentage_error(y_test, preds)*100,2))
    print("SMAPE:", round(smape(y_test.values, preds),2))

    joblib.dump(model, "models/demand_model.joblib")
