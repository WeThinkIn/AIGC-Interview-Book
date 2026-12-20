import pandas as pd


def find_customers(customers: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    unused = ~customers["id"].isin(orders["customerId"])
    return customers.loc[unused, "name"].to_frame("Customers")
