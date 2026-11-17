"""pdtoolkit 单元测试."""

import numpy as np
import pandas as pd
import pytest

from pdtoolkit import cleaning, grouping, pivot, timeseries, utils


@pytest.fixture
def sales():
    return utils.generate_sales_data(n=60, seed=0)


# ---------------- cleaning ----------------
def test_normalize_columns():
    df = pd.DataFrame({"  Sales Amount ": [1], "Product-Name": ["a"], "中文 列": [2]})
    out = cleaning.normalize_columns(df)
    assert list(out.columns) == ["sales_amount", "product_name", "中文_列"]
    assert "  Sales Amount " in df.columns  # 原表不变


def test_normalize_columns_duplicate():
    df = pd.DataFrame({"A B": [1], "A-B": [2]})
    out = cleaning.normalize_columns(df)
    assert out.columns.tolist() == ["a_b", "a_b_1"]


def test_handle_missing_auto(sales):
    out = cleaning.handle_missing(sales, strategy="auto")
    assert out.isna().sum().sum() == 0


def test_handle_missing_drop(sales):
    out = cleaning.handle_missing(sales, strategy="drop")
    assert out.isna().sum().sum() == 0
    assert len(out) < len(sales)


def test_handle_missing_constant():
    df = pd.DataFrame({"a": [1, None, 3]})
    out = cleaning.handle_missing(df, strategy="constant", fill_value=-1)
    assert out["a"].tolist() == [1, -1, 3]


def test_invalid_strategy():
    with pytest.raises(ValueError):
        cleaning.handle_missing(pd.DataFrame({"a": [1]}), strategy="bogus")


def test_remove_duplicates(sales):
    out = cleaning.remove_duplicates(sales)
    assert not out.duplicated().any()
    assert len(out) < len(sales)


def test_clean_strings():
    df = pd.DataFrame({"name": ["  alice  ", "bob   smith", ""]})
    out = cleaning.clean_strings(df)
    assert out["name"].iloc[0] == "alice"
    assert out["name"].iloc[1] == "bob smith"
    assert pd.isna(out["name"].iloc[2])


def test_fix_dtypes():
    df = pd.DataFrame({"num": ["1", "2", "3"], "cat": ["a", "a", "a"]})
    out = cleaning.fix_dtypes(df)
    assert pd.api.types.is_numeric_dtype(out["num"])


def test_cap_outliers_iqr():
    df = pd.DataFrame({"x": [10, 11, 12, 11, 10, 1000]})
    out = cleaning.cap_outliers(df, columns=["x"], method="iqr")
    assert out["x"].max() < 1000


def test_drop_empty():
    df = pd.DataFrame({"a": [1, 2], "b": [None, None]})
    out = cleaning.drop_empty(df, threshold=0.9, axis=1)
    assert "b" not in out.columns


def test_quick_clean(sales):
    out, report = cleaning.quick_clean(sales)
    assert report["missing_after"] == 0
    assert not out.duplicated().any()
    assert report["rows_removed"] >= 0


# ---------------- pivot ----------------
def test_pivot_report(sales):
    pt = pivot.pivot_report(sales, index="region", columns="product", values="sales")
    assert pt.loc["华东", "Widget-A"] > 0


def test_pivot_no_margins(sales):
    pt = pivot.pivot_report(sales, "region", "product", "sales", margins=False)
    assert "All" not in pt.index


def test_crosstab_pct(sales):
    ct = pivot.crosstab_pct(sales, row="region", col="product", normalize="all")
    assert round(ct.values.sum(), 0) == 100


def test_to_long(sales):
    long = pivot.to_long(sales, id_cols="order_id", value_cols=["sales", "quantity"])
    assert set(long["variable"]) == {"sales", "quantity"}
    assert len(long) == 2 * len(sales)


def test_topn_pivot(sales):
    pt = pivot.topn_pivot(sales, "region", "product", "sales", top_n=2)
    assert pt.shape[1] <= 4


# ---------------- grouping ----------------
def test_group_agg(sales):
    out = grouping.group_agg(sales, by="region", aggs={"sales": ["sum", "mean"], "quantity": "max"})
    assert "sales_sum" in out.columns
    assert "sales_mean" in out.columns
    assert "quantity_max" in out.columns


def test_group_topn(sales):
    out = grouping.group_topn(sales, by="region", value_col="sales", n=2)
    assert out.groupby("region").size().max() <= 2


def test_group_share(sales):
    out = grouping.group_share(sales, by="region", value_col="sales")
    totals = out.groupby("region")["sales_pct"].sum()
    assert (totals.round(0) == 100).all()


def test_group_cumulative():
    df = pd.DataFrame({"g": ["a", "a", "a"], "t": [1, 2, 3], "v": [1, 2, 3]})
    out = grouping.group_cumulative(df, by="g", value_col="v", sort_by="t")
    assert out["v_cumsum"].tolist() == [1, 3, 6]


def test_group_summary(sales):
    out = grouping.group_summary(sales, by="region", numeric_cols=["sales"])
    assert "sales_count" in out.columns
    assert "sales_max" in out.columns


# ---------------- timeseries ----------------
def test_to_datetime_safe():
    df = pd.DataFrame({"t": ["2024-01-01", "2024-01-02", "bad"]})
    out = timeseries.to_datetime_safe(df, "t")
    assert pd.isna(out["t"].iloc[2])
    assert pd.api.types.is_datetime64_any_dtype(out["t"])


def test_resample():
    df = pd.DataFrame({
        "t": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-02-01"]),
        "v": [1, 2, 3],
    })
    out = timeseries.resample(df, "t", freq="M", aggs={"v": "sum"})
    assert out["v"].tolist() == [3, 3]


def test_add_rolling():
    df = pd.DataFrame({"v": [1, 2, 3, 4]})
    out = timeseries.add_rolling(df, "v", windows=[2], stats=["mean"])
    assert "v_roll2_mean" in out.columns
    assert out["v_roll2_mean"].iloc[1] == 1.5


def test_add_lag():
    df = pd.DataFrame({"v": [1, 2, 3]})
    out = timeseries.add_lag(df, "v", lags=[1])
    assert pd.isna(out["v_lag1"].iloc[0])
    assert out["v_lag1"].iloc[1] == 1


def test_add_diff():
    df = pd.DataFrame({"v": [1, 3, 6]})
    out = timeseries.add_diff(df, "v")
    assert out["v_diff1"].tolist()[1:] == [2.0, 3.0]


def test_add_time_features():
    df = pd.DataFrame({"t": pd.to_datetime(["2024-01-06", "2024-02-01"])})
    out = timeseries.add_time_features(df, "t")
    assert out["t_year"].iloc[0] == 2024
    assert out["t_month"].iloc[1] == 2
    assert out["t_is_weekend"].iloc[0]  # 2024-01-06 是周六


def test_fill_time_gaps():
    df = pd.DataFrame({
        "t": pd.to_datetime(["2024-01-01", "2024-01-03"]),
        "v": [10, 30],
    })
    out = timeseries.fill_time_gaps(df, "t", freq="D", method="ffill")
    assert len(out) == 3
    assert out["v"].iloc[1] == 10
