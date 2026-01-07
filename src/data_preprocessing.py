import pandas as pd

def prepare_data(df):
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')

    df['lag_1'] = df['demand'].shift(1)
    df['lag_7'] = df['demand'].shift(7)
    df['rolling_7'] = df['demand'].rolling(7).mean()

    df = df.dropna()
    X = df[['lag_1','lag_7','rolling_7']]
    y = df['demand']
    return X, y, df
