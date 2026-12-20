import pandas as pd


def overall_acceptance(
    friend_request: pd.DataFrame, request_accepted: pd.DataFrame
) -> pd.DataFrame:
    from decimal import Decimal, ROUND_HALF_UP

    sent = len(friend_request.drop_duplicates(["sender_id", "send_to_id"]))
    accepted = len(request_accepted.drop_duplicates(["requester_id", "accepter_id"]))
    rate = (
        (Decimal(accepted) / sent).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if sent
        else 0
    )
    return pd.DataFrame({"accept_rate": [float(rate)]})
