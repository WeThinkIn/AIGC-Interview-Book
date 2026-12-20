import pandas as pd


def find_employees(employee: pd.DataFrame) -> pd.DataFrame:
    salary = employee.set_index("id")["salary"]
    higher = employee["salary"] > employee["managerId"].map(salary)
    return employee.loc[higher, "name"].to_frame("Employee")
