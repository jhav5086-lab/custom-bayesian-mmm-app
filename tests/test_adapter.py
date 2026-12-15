"""Fast checks for column detection and data validation. Run with:  python -m pytest tests -q"""
import io
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adapter import adapt, guess_config, num, sample_data  # noqa: E402


def csv_of(df):
    return io.StringIO(df.to_csv(index=False))


def test_sample_file_is_accepted():
    df = sample_data()
    cfg = guess_config(list(df.columns))
    d = adapt(csv_of(df), cfg)
    assert len(d) == 800
    assert [c['name'] for c in cfg['channels'] if c['commission']] == ['affiliate']


@pytest.mark.parametrize("columns,date,revenue,channels", [
    (['Date', 'Revenue', 'Google Ads Spend', 'Meta Spend'], 'Date', 'Revenue', ['Google Ads', 'Meta']),
    (['Date', 'Total Revenue', 'Paid Search Spend', 'Paid Social Spend'], 'Date', 'Total Revenue', ['Paid Search', 'Paid Social']),
    (['Holiday', 'Date', 'Revenue', 'TV Spend', 'Radio Cost'], 'Date', 'Revenue', ['TV', 'Radio']),
    (['date', 'search_revenue', 'search_spend', 'social_spend', 'revenue'], 'date', 'revenue', ['search', 'social']),
    (['last_updated', 'date', 'revenue', 'a_spend', 'b_spend'], 'date', 'revenue', ['a', 'b']),
    (['Date', 'DAY TYPE', 'Descriptor', 'Holiday', 'Total_Revenue', 'P_SEA_NetSpend', 'P_SEA_Revenue'], 'Date', 'Total_Revenue', ['SEA']),
])
def test_guess_config(columns, date, revenue, channels):
    g = guess_config(columns)
    assert g['date'] == date and g['revenue'] == revenue
    assert [c['name'] for c in g['channels']] == channels


def test_platform_revenue_is_not_chosen_as_total_revenue():
    g = guess_config(['date', 'P_SEA_Revenue', 'P_SEA_NetSpend', 'Total_Revenue'])
    assert g['revenue'] == 'Total_Revenue'
    assert g['channels'][0]['platform_revenue'] == 'P_SEA_Revenue'


def test_number_parsing():
    assert num(pd.Series(['$1,000', 'Rs 500', '₹20', '£2.50', '-5'])).tolist() == [1000, 500, 20, 2.5, -5]
    assert num(pd.Series([1e16, 2.5])).tolist() == [1e16, 2.5]


def _bad(df, fragment):
    with pytest.raises(ValueError, match=fragment):
        adapt(csv_of(df), guess_config(list(df.columns)))


def test_clear_errors():
    base = sample_data()
    _bad(base.rename(columns={'date': 'period'}), "Choose the date column")
    _bad(base.assign(date=pd.to_datetime(base.date).dt.strftime('%d/%m/%Y')), "day-first")
    _bad(base.assign(revenue=base.revenue.where(base.index != 5, 0)), "1 day")
    _bad(base.assign(search_spend=base.search_spend.where(base.index != 5)), "1 blank")
    _bad(base.iloc[:300], "450")
    _bad(base.drop(index=10), "gap")
