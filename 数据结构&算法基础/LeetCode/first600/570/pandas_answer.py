import pandas as pd


def find_managers(employee: pd.DataFrame) -> pd.DataFrame:
    cnt = employee.managerId.value_counts()
    return employee.loc[employee.id.isin(cnt[cnt >= 5].index), ["name"]]
