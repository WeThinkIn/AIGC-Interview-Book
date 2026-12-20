import pandas as pd


def rising_temperature(weather: pd.DataFrame) -> pd.DataFrame:
    dates = pd.to_datetime(weather["recordDate"])
    temp = pd.Series(weather.temperature.to_numpy(), index=dates)
    prev = (dates - pd.Timedelta(days=1)).map(temp)
    return weather.loc[weather.temperature > prev, ["id"]]
