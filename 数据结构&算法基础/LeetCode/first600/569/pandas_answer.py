import pandas as pd


def median_salary(employee: pd.DataFrame) -> pd.DataFrame:
    ordered = employee.sort_values(["company", "salary", "id"])
    group = ordered.groupby("company")
    size = group["id"].transform("size")
    pos = group.cumcount() + 1
    return ordered.loc[
        pos.between((size + 1) // 2, (size + 2) // 2), ["id", "company", "salary"]
    ]
