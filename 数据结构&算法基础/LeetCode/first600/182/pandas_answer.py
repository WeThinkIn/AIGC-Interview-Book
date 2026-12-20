import pandas as pd


def duplicate_emails(person: pd.DataFrame) -> pd.DataFrame:
    emails = person["email"]
    return emails[emails.duplicated()].drop_duplicates().to_frame("Email")
