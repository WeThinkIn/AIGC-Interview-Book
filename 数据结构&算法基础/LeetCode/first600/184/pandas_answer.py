import pandas as pd


def department_highest_salary(
    employee: pd.DataFrame, department: pd.DataFrame
) -> pd.DataFrame:
    top = employee.groupby("departmentId")["salary"].transform("max")
    e = employee[employee.salary == top]
    return pd.DataFrame(
        {
            "Department": e.departmentId.map(department.set_index("id").name),
            "Employee": e.name,
            "Salary": e.salary,
        }
    )
