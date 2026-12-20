import pandas as pd


def top_three_salaries(
    employee: pd.DataFrame, department: pd.DataFrame
) -> pd.DataFrame:
    pos = employee.groupby("departmentId")["salary"].rank(
        method="dense", ascending=False
    )
    e = employee[pos <= 3]
    return pd.DataFrame(
        {
            "Department": e.departmentId.map(department.set_index("id").name),
            "Employee": e.name,
            "Salary": e.salary,
        }
    )
