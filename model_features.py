import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar


def split_date_into_parts(X, first_date):
    X = X.copy()
    X = X.drop(columns=["year", "month"], errors="ignore")
    date = pd.to_datetime(X.pop("date"), errors="raise")
    X["day"] = date.dt.day
    day_of_week = date.dt.dayofweek
    day_of_week_angle = 2 * np.pi * day_of_week / 7
    X["day_of_week_sin"] = np.sin(day_of_week_angle)
    X["day_of_week_cos"] = np.cos(day_of_week_angle)
    X["is_weekend"] = day_of_week.isin([5, 6]).astype(int)

    holidays = USFederalHolidayCalendar().holidays(
        start=date.min().normalize(),
        end=date.max().normalize() + pd.DateOffset(years=1),
    )
    X["is_holiday"] = date.dt.normalize().isin(holidays).astype(int)
    next_holiday_idx = holidays.searchsorted(date)
    X["days_to_next_holiday"] = (
        holidays.take(next_holiday_idx).to_numpy() - date.to_numpy()
    ).astype("timedelta64[D]").astype(int)
    X["days_since_first_date"] = (date - first_date).dt.days
    return X
