import pandas as pd


def second_highest_salary(employee: pd.DataFrame) -> pd.DataFrame:
    s = employee["salary"]
    lower = s[s < s.max()]
    return pd.DataFrame({"SecondHighestSalary": [lower.max() if len(lower) else None]})
