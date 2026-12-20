import pandas as pd


def median_frequency(numbers: pd.DataFrame) -> pd.DataFrame:
    data = numbers.loc[numbers["frequency"] > 0].sort_values("num")
    hi = data["frequency"].cumsum()
    total = data["frequency"].sum()
    middle = data.loc[
        (hi >= (total + 1) // 2) & (hi - data["frequency"] < (total + 2) // 2), "num"
    ]
    return pd.DataFrame({"median": [round(middle.mean(), 1)]})
