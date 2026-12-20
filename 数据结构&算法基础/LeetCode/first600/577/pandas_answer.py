import pandas as pd


def employee_bonus(employee: pd.DataFrame, bonus: pd.DataFrame) -> pd.DataFrame:
    data = employee[["empId", "name"]].merge(bonus, how="left", on="empId")
    return data.loc[data.bonus.isna() | (data.bonus < 1000), ["name", "bonus"]]
