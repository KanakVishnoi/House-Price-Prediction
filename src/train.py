from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

from src.preprocessing import load_and_preprocess

def train_model():
    df = load_and_preprocess()

    X = df.drop("Price", axis=1)
    y = df["Price"]

     # ✅ Save feature names HERE
    import pickle
    with open("model/features.pkl", "wb") as f:
        pickle.dump(X.columns.tolist(), f)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("MSE:", mean_squared_error(y_test, y_pred))
    print("R2:", r2_score(y_test, y_pred))

    return model

import pickle

def save_model(model):
    with open("model/model.pkl", "wb") as f:
        pickle.dump(model, f)