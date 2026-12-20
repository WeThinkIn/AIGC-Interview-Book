import pandas as pd


def consecutive_numbers(logs: pd.DataFrame) -> pd.DataFrame:
    s = logs.sort_values("id")["num"]
    v = s[(s == s.shift(1)) & (s == s.shift(-1))]
    return v.drop_duplicates().to_frame("ConsecutiveNums")
