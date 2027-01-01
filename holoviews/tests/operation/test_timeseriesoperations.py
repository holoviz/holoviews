from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import holoviews as hv
from holoviews.operation.timeseries import resample, rolling, rolling_outlier_std
from holoviews.testing import assert_element_equal

from .._deps import scipy_skip, xr, xr_skip


class TimeseriesOperationTests:
    """
    Tests for the various timeseries operations including rolling,
    resample and rolling_outliers_std.
    """

    def setup_method(self):
        self.dates = pd.date_range("2016-01-01", "2016-01-07", freq="D")
        self.values = [1, 2, 3, 4, 5, 6, 7]
        self.outliers = [1, 2, 1, 2, 10.0, 2, 1]
        self.date_curve = hv.Curve((self.dates, self.values))
        self.int_curve = hv.Curve(self.values)
        self.date_outliers = hv.Curve((self.dates, self.outliers))
        self.int_outliers = hv.Curve(self.outliers)

    def test_roll_dates(self):
        rolled = rolling(self.date_curve, rolling_window=2)
        rolled_vals = [np.nan, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5]
        assert_element_equal(rolled, hv.Curve((self.dates, rolled_vals)))

    def test_roll_ints(self):
        rolled = rolling(self.int_curve, rolling_window=2)
        rolled_vals = [np.nan, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5]
        assert_element_equal(rolled, hv.Curve(rolled_vals))

    def test_roll_with_nan_and_min_periods(self):
        curve = hv.Curve([1, np.nan, 3, 4])
        rolled = rolling(curve, rolling_window=2, min_periods=1, center=False)
        assert_element_equal(rolled, hv.Curve([1, np.nan, np.nan, 3.5]))

    def test_roll_with_std_function(self):
        rolled = rolling(self.int_curve, rolling_window=3, function=np.std, center=False)
        std = np.std([1, 2, 3])
        assert_element_equal(rolled, hv.Curve([np.nan, np.nan, std, std, std, std, std]))

    @pytest.mark.parametrize(
        "function",
        [np.sum, np.mean, np.nanmean, np.median, np.max, np.min, np.std, np.var, max],
    )
    def test_roll_function_with_nan(self, function):
        values = [1, 4, 2, np.nan, 5, 3, 8, 6]
        rolled = rolling(hv.Curve(values), rolling_window=3, function=function, center=False)
        windows = [values[i - 2 : i + 1] for i in range(2, len(values))]
        expected = [np.nan, np.nan] + [
            np.nan if np.isnan(w).any() else function(np.array(w)) for w in windows
        ]
        assert_element_equal(rolled, hv.Curve(expected))

    @scipy_skip
    def test_roll_ints_with_window_type_unsupported_function(self):
        with pytest.raises(ValueError, match="only supports mean and sum"):
            rolling(self.int_curve, rolling_window=3, window_type="triang", function=np.std)

    @scipy_skip
    def test_roll_date_with_window_type(self):
        rolled = rolling(self.date_curve, rolling_window=3, window_type="triang")
        rolled_vals = [np.nan, 2, 3, 4, 5, 6, np.nan]
        assert_element_equal(rolled, hv.Curve((self.dates, rolled_vals)))

    @scipy_skip
    def test_roll_ints_with_window_type(self):
        rolled = rolling(self.int_curve, rolling_window=3, window_type="triang")
        rolled_vals = [np.nan, 2, 3, 4, 5, 6, np.nan]
        assert_element_equal(rolled, hv.Curve(rolled_vals))

    def test_resample_weekly(self):
        resampled = resample(self.date_curve, rule="W")
        dates = list(map(pd.Timestamp, ["2016-01-03", "2016-01-10"]))
        vals = [2, 5.5]
        assert_element_equal(resampled, hv.Curve((dates, vals)))

    def test_resample_weekly_closed_left(self):
        resampled = resample(self.date_curve, rule="W", closed="left")
        dates = list(map(pd.Timestamp, ["2016-01-03", "2016-01-10"]))
        vals = [1.5, 5]
        assert_element_equal(resampled, hv.Curve((dates, vals)))

    def test_resample_weekly_label_left(self):
        resampled = resample(self.date_curve, rule="W", label="left")
        dates = list(map(pd.Timestamp, ["2015-12-27", "2016-01-03"]))
        vals = [2, 5.5]
        assert_element_equal(resampled, hv.Curve((dates, vals)))

    def test_rolling_outliers_std_ints(self):
        outliers = rolling_outlier_std(self.int_outliers, rolling_window=2, sigma=1)
        assert_element_equal(outliers, hv.Scatter([(4, 10)]))

    def test_rolling_outliers_std_dates(self):
        outliers = rolling_outlier_std(self.date_outliers, rolling_window=2, sigma=1)
        assert_element_equal(outliers, hv.Scatter([(pd.Timestamp("2016-01-05"), 10)]))

    @xr_skip
    def test_rolling_outliers_std_dataset(self):
        # create Dataset explicitly
        ds = xr.Dataset(data_vars={"y": ("x", self.outliers)}, coords={"x": self.dates})
        curve = hv.Curve(ds, ["x"], ["y"])
        outliers = rolling_outlier_std(curve, rolling_window=2, sigma=1)
        expected = hv.Scatter([(pd.Timestamp("2016-01-05"), 10)])
        assert_element_equal(outliers, expected)

    @pytest.mark.parametrize("dynamic", [False, True])
    def test_roll_object_groupby(self, dynamic):
        df = pd.DataFrame(
            {
                "time": self.dates,
                "air": np.array(self.values, dtype=float),
                "year": pd.Series(["Jan 2016"] * len(self.dates), dtype=object),
            }
        )
        grouped = hv.Dataset(df, ["time", "year"], "air").to(
            hv.Curve, "time", "air", groupby="year", dynamic=dynamic
        )
        rolled = rolling(grouped, rolling_window=2)
        expected = hv.Curve((self.dates, [np.nan, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5]), "time", "air")
        assert_element_equal(rolled["Jan 2016"], expected)

    def test_roll_dataframe_with_extra_non_numeric_column(self):
        df = pd.DataFrame(
            {
                "time": self.dates,
                "air": np.array(self.values, dtype=float),
                "label": [f"day-{i}" for i in range(len(self.dates))],
            }
        )
        curve = hv.Curve(df, "time", "air")
        rolled = rolling(curve, rolling_window=2, min_periods=1, center=False)
        expected = hv.Curve((self.dates, [1.0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5]), "time", "air")
        assert_element_equal(rolled, expected)

    def test_resample_object_groupby(self):
        df = pd.DataFrame(
            {
                "time": self.dates,
                "air": np.array(self.values, dtype=float),
                "year": pd.Series(["Jan 2016"] * len(self.dates), dtype=object),
            }
        )
        grouped = hv.Dataset(df, ["time", "year"], "air").to(
            hv.Curve, "time", "air", groupby="year"
        )
        resampled = resample(grouped, rule="W")
        dates = list(map(pd.Timestamp, ["2016-01-03", "2016-01-10"]))
        expected = hv.Curve((dates, [2.0, 5.5]), "time", "air")
        assert_element_equal(resampled["Jan 2016"], expected)
