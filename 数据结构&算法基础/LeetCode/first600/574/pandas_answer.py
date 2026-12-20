import pandas as pd


def election_winner(candidate: pd.DataFrame, vote: pd.DataFrame) -> pd.DataFrame:
    winner = vote["candidateId"].value_counts().idxmax()
    return candidate.loc[candidate["id"] == winner, ["name"]]
