import pickle
import numpy as np

def load_model():
    with open("model/model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

def predict_price(features):
    model = load_model()
    features = np.array(features).reshape(1, -1)
    prediction = model.predict(features)
    return prediction[0]


if __name__ == "__main__":
    # Example input (order must match training features)
    sample = [79545, 5.6, 7.0, 4, 23000]

    result = predict_price(sample)
    print("Predicted House Price:", result)