import pandas as pd


def cumulative_salary(employee: pd.DataFrame) -> pd.DataFrame:
    base = employee.set_index(["id", "month"])["salary"]
    out = employee.loc[
        employee["month"] != employee.groupby("id")["month"].transform("max")
    ].copy()
    for shift in (1, 2):
        index = pd.MultiIndex.from_arrays([out["id"], out["month"] - shift])
        out["salary"] += base.reindex(index, fill_value=0).to_numpy()
    return out[["id", "month", "salary"]].sort_values(
        ["id", "month"], ascending=[True, False]
    )
