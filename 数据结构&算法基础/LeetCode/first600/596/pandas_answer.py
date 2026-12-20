import pandas as pd


def find_classes(courses: pd.DataFrame) -> pd.DataFrame:
    cnt = courses["class"].value_counts(sort=False)
    return pd.DataFrame({"class": cnt[cnt >= 5].index})
