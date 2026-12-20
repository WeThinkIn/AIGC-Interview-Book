import pandas as pd


def trips_and_users(trips: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    allowed = users.loc[users.banned == "No", "users_id"]
    day = trips["request_at"]
    valid = (
        trips.client_id.isin(allowed)
        & trips.driver_id.isin(allowed)
        & day.between("2013-10-01", "2013-10-03")
    )
    t = trips[valid]
    g = t["status"].ne("completed").groupby(t["request_at"])
    s, c = g.sum(), g.size()
    rate = ((200 * s + c) // (2 * c)) / 100
    return rate.rename("Cancellation Rate").rename_axis("Day").reset_index()
