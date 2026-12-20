import pandas as pd


def find_investments(insurance: pd.DataFrame) -> pd.DataFrame:
    from decimal import Decimal, ROUND_HALF_UP

    ok = insurance.duplicated("tiv_2015", keep=False) & ~insurance.duplicated(
        ["lat", "lon"], keep=False
    )
    v = insurance.loc[ok, "tiv_2016"]
    value = (
        sum((Decimal(str(x)) for x in v), Decimal("0")).quantize(
            Decimal(".01"), rounding=ROUND_HALF_UP
        )
        if len(v)
        else None
    )
    return pd.DataFrame({"tiv_2016": [float(value) if value is not None else None]})
