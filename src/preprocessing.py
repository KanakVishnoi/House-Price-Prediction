
import pandas as pd

def load_and_preprocess():
    df = pd.read_csv("data/Housing.csv")

    # ❌ Drop Address completely (VERY IMPORTANT)
    df = df.drop("Address", axis=1)

    # ❗ No need for get_dummies (all columns are numeric now)
    # df = pd.get_dummies(df, drop_first=True) ❌ REMOVE THIS

    return df