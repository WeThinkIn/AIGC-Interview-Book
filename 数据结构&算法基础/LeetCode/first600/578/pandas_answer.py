import pandas as pd


def highest_answer_rate(survey_log: pd.DataFrame) -> pd.DataFrame:
    counts = (
        survey_log.assign(
            shown=survey_log["action"].eq("show"),
            answered=survey_log["action"].eq("answer"),
        )
        .groupby("question_id")[["shown", "answered"]]
        .sum()
    )
    counts = counts[counts["shown"] > 0]
    rates = counts["answered"] / counts["shown"]
    return pd.DataFrame({"survey_log": rates.nlargest(1).index})
