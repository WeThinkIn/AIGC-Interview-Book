import pandas as pd


def largest_orders(orders: pd.DataFrame) -> pd.DataFrame:
    c = orders.customer_number.value_counts(sort=False)
    return pd.DataFrame({"customer_number": [c.idxmax()]})
