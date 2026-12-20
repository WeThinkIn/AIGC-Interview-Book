import pandas as pd


def nth_highest_salary(employee: pd.DataFrame, N: int) -> pd.DataFrame:
    values = employee["salary"].dropna().unique()
    values.sort()
    v = values[-N] if 1 <= N <= len(values) else None
    return pd.DataFrame({f"getNthHighestSalary({N})": [v]})
