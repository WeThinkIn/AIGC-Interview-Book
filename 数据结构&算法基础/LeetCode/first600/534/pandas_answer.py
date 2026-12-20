import pandas as pd


def running_games(activity: pd.DataFrame) -> pd.DataFrame:
    out = activity.sort_values(["player_id", "event_date"]).copy()
    out["games_played_so_far"] = out.groupby("player_id")["games_played"].cumsum()
    return out[["player_id", "event_date", "games_played_so_far"]]
