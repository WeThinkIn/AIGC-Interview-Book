import pandas as pd


def gameplay_analysis(activity: pd.DataFrame) -> pd.DataFrame:
    day = pd.to_datetime(activity.event_date)
    first = day.groupby(activity.player_id).transform("min")
    total = activity.player_id.nunique()
    hit = int((day == first + pd.Timedelta(days=1)).sum())
    return pd.DataFrame(
        {"fraction": [((200 * hit + total) // (2 * total)) / 100 if total else None]}
    )
