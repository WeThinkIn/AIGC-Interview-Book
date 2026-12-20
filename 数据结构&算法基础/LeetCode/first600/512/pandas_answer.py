import pandas as pd


def first_device(activity: pd.DataFrame) -> pd.DataFrame:
    ordered = activity.sort_values("event_date")
    return ordered.drop_duplicates("player_id")[["player_id", "device_id"]]
