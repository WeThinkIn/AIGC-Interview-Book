import pandas as pd


def order_scores(scores: pd.DataFrame) -> pd.DataFrame:
    s = scores["score"].sort_values(ascending=False)
    return pd.DataFrame(
        {"score": s, "rank": s.rank(method="dense", ascending=False).astype(int)}
    )
