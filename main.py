import pandas as pd

df = pd.read_csv("data/Housing.csv")

print(df.head())
print(df.info())
print(df.columns)
print(df.isnull().sum())

from src.train import train_model, save_model

model = train_model()
save_model(model)

print("Model trained and saved successfully 🚀")