import pandas as pd


def department_sizes(student: pd.DataFrame, department: pd.DataFrame) -> pd.DataFrame:
    out = department[["dept_name"]].copy()
    out["student_number"] = (
        department["dept_id"]
        .map(student["dept_id"].value_counts())
        .fillna(0)
        .astype(int)
    )
    return out.sort_values(["student_number", "dept_name"], ascending=[False, True])
