from __future__ import annotations

import datetime as dt
import logging
from contextlib import suppress

import colorcet as cc
import numpy as np
import pandas as pd
import pytest

import holoviews as hv
from holoviews.core.data.xarray import XARRAY_GE_2023_12_0
from holoviews.core.util.dependencies import PANDAS_GE_3_0_0
from holoviews.operation import apply_when
from holoviews.streams import RangeXY, Tap
from holoviews.testing import assert_data_equal, assert_element_equal

from .._deps import dd, dd_skip, ds, pa_skip, pl, pl_skip, spd, spd_skip, xr

if not ds:
    pytest.skip("datashader not installed", allow_module_level=True)

from holoviews.operation.datashader import (
    DATASHADER_VERSION,
    AggregationOperation,
    aggregate,
    datashade,
    dynspread,
    inspect,
    inspect_points,
    inspect_polygons,
    rasterize,
    regrid,
    shade,
    spread,
    stack,
)

numba_logger = logging.getLogger("numba")
numba_logger.setLevel(logging.WARNING)

AggregationOperation.vdim_prefix = ""


@pytest.fixture
def point_data(rng):
    num = 100

    dists = {
        cat: pd.DataFrame(
            {
                "x": rng.normal(x, s, num),
                "y": rng.normal(y, s, num),
                "s": s,
                "val": val,
                "cat": cat,
            }
        )
        for x, y, s, val, cat in [
            (2, 2, 0.03, 0, "d1"),
            (2, -2, 0.10, 1, "d2"),
            (-2, -2, 0.50, 2, "d3"),
            (-2, 2, 1.00, 3, "d4"),
            (0, 0, 3.00, 4, "d5"),
        ]
    }
    df = pd.concat(dists, ignore_index=True)
    return df


@pytest.fixture
def point_plot(point_data):
    return hv.Points(point_data)


class DatashaderAggregateTests:
    """
    Tests for datashader aggregation
    """

    def test_aggregate_points(self):
        points = hv.Points([(0.2, 0.3), (0.4, 0.7), (0, 0.99)])
        img = aggregate(points, dynamic=False, x_range=(0, 1), y_range=(0, 1), width=2, height=2)
        expected = hv.Image(
            ([0.25, 0.75], [0.25, 0.75], [[1, 0], [2, 0]]), vdims=[hv.Dimension("Count", nodata=0)]
        )
        assert_element_equal(img, expected)

    def test_aggregate_points_empty(self):
        points = hv.Points([])
        img = aggregate(
            points, dynamic=False, x_range=(0, 1), y_range=(0, 1), width=2, height=2, pixel_ratio=1
        )
        expected = hv.Image(
            ([0.25, 0.75], [0.25, 0.75], [[0, 0], [0, 0]]), vdims=[hv.Dimension("Count", nodata=0)]
        )
        assert_element_equal(img, expected)

    def test_aggregate_points_empty_with_pixel_ratio(self):
        points = hv.Points([])
        img = aggregate(
            points, dynamic=False, x_range=(0, 1), y_range=(0, 1), width=2, height=2, pixel_ratio=2
        )
        expected = hv.Image(
            (
                [0.125, 0.375, 0.625, 0.875],
                [0.125, 0.375, 0.625, 0.875],
                [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            ),
            vdims=[hv.Dimension("Count", nodata=0)],
        )
        assert_element_equal(img, expected)

    def test_aggregate_points_count_column(self):
        points = hv.Points([(0.2, 0.3, np.nan), (0.4, 0.7, 22), (0, 0.99, np.nan)], vdims="z")
        img = aggregate(
            points,
            dynamic=False,
            x_range=(0, 1),
            y_range=(0, 1),
            width=2,
            height=2,
            aggregator=ds.count("z"),
        )
        expected = hv.Image(
            ([0.25, 0.75], [0.25, 0.75], [[0, 0], [1, 0]]),
            vdims=[hv.Dimension("z Count", nodata=0)],
        )
        assert_element_equal(img, expected)

    def test_aggregate_points_count_column_by_label(self):
        points = hv.Points(
            [(0.2, 0.3, np.nan), (0.4, 0.7, 22), (0, 0.99, np.nan)], vdims=("z", "Value")
        )
        img = aggregate(
            points,
            dynamic=False,
            x_range=(0, 1),
            y_range=(0, 1),
            width=2,
            height=2,
            aggregator=ds.count("Value"),
        )
        expected = hv.Image(
            ([0.25, 0.75], [0.25, 0.75], [[0, 0], [1, 0]]),
            vdims=[hv.Dimension("z Count", nodata=0)],
        )
        assert_element_equal(img, expected)

    @pytest.mark.gpu
    def test_aggregate_points_cudf(self):
        import cudf
        import cupy

        points = hv.Points([(0.2, 0.3), (0.4, 0.7), (0, 0.99)], datatype=["cuDF"])
        assert isinstance(points.data, cudf.DataFrame)
        img = aggregate(points, dynamic=False, x_range=(0, 1), y_range=(0, 1), width=2, height=2)
        expected = hv.Image(
            ([0.25, 0.75], [0.25, 0.75], [[1, 0], [2, 0]]), vdims=[hv.Dimension("Count", nodata=0)]
        )
        assert isinstance(img.data.Count.data, cupy.ndarray)
        assert_element_equal(img, expected)

    def test_aggregate_zero_range_points(self):
        p = hv.Points([(0, 0), (1, 1)])
        agg = rasterize(
            p, x_range=(0, 0), y_range=(0, 1), expand=False, dynamic=False, width=2, height=2
        )
        img = hv.Image(
            ([], [0.25, 0.75], np.zeros((2, 0))),
            bounds=(0, 0, 0, 1),
            xdensity=1,
            vdims=[hv.Dimension("Count", nodata=0)],
        )
        assert_element_equal(agg, img)

    def test_aggregate_points_target(self):
        points = hv.Points([(0.2, 0.3), (0.4, 0.7), (0, 0.99)])
        expected = hv.Image(
            ([0.25, 0.75], [0.25, 0.75], [[1, 0], [2, 0]]), vdims=[hv.Dimension("Count", nodata=0)]
        )
        img = aggregate(points, dynamic=False, target=expected)
        assert_element_equal(img, expected)

    def test_aggregate_points_sampling(self):
        points = hv.Points([(0.2, 0.3), (0.4, 0.7), (0, 0.99)])
        expected = hv.Image(
            ([0.25, 0.75], [0.25, 0.75], [[1, 0], [2, 0]]), vdims=[hv.Dimension("Count", nodata=0)]
        )
        img = aggregate(
            points, dynamic=False, x_range=(0, 1), y_range=(0, 1), x_sampling=0.5, y_sampling=0.5
        )
        assert_element_equal(img, expected)

    def test_aggregate_points_categorical(self):
        points = hv.Points([(0.2, 0.3, "A"), (0.4, 0.7, "B"), (0, 0.99, "C")], vdims="z")
        img = aggregate(
            points,
            dynamic=False,
            x_range=(0, 1),
            y_range=(0, 1),
            width=2,
            height=2,
            aggregator=ds.count_cat("z"),
        )
        x = np.array([0.25, 0.75])
        y = np.array([0.25, 0.75])
        a = np.array([[1, 0], [0, 0]])
        b = np.array([[0, 1], [0, 0]])
        c = np.array([[0, 1], [0, 0]])
        xrds = xr.Dataset(
            coords={"x": x, "y": y},
            data_vars={"a": (("x", "y"), a), "b": (("x", "y"), b), "c": (("x", "y"), c)},
        )
        expected = hv.ImageStack(xrds, kdims=["x", "y"], vdims=["a", "b", "c"])
        actual = img.data
        expected_da = (
            expected.data.to_dataarray("z") if XARRAY_GE_2023_12_0 else expected.data.to_array("z")
        )
        assert (expected_da.values == actual.T.values).all()

    def test_aggregate_points_categorical_zero_range(self):
        points = hv.Points([(0.2, 0.3, "A"), (0.4, 0.7, "B"), (0, 0.99, "C")], vdims="z")
        img = aggregate(
            points,
            dynamic=False,
            x_range=(0, 0),
            y_range=(0, 1),
            aggregator=ds.count_cat("z"),
            height=2,
        )
        expected = hv.ImageStack(
            xr.Dataset(
                {"z Count": (("y", "x"), [[], []])},
                coords={"x": [], "y": [0.25, 0.75]},
            ),
            vdims=hv.Dimension("z Count", nodata=0),
            bounds=(0, 0, 0, 1),
            xdensity=1,
        )
        assert_element_equal(img, expected)

    def test_aggregate_curve(self):
        curve = hv.Curve([(0.2, 0.3), (0.4, 0.7), (0.8, 0.99)])
        expected = hv.Image(
            ([0.25, 0.75], [0.25, 0.75], [[1, 0], [1, 1]]), vdims=[hv.Dimension("Count", nodata=0)]
        )
        img = aggregate(curve, dynamic=False, x_range=(0, 1), y_range=(0, 1), width=2, height=2)
        assert_element_equal(img, expected)

    def test_aggregate_curve_datetimes(self):
        dates = pd.date_range(start="2016-01-01", end="2016-01-03", freq="1D")
        curve = hv.Curve((dates, [1, 2, 3]))
        img = aggregate(curve, width=2, height=2, dynamic=False)
        bounds = (
            np.datetime64("2016-01-01T00:00:00.000000"),
            1.0,
            np.datetime64("2016-01-03T00:00:00.000000"),
            3.0,
        )
        dates = [
            np.datetime64("2016-01-01T12:00:00.000000000"),
            np.datetime64("2016-01-02T12:00:00.000000000"),
        ]
        expected = hv.Image(
            (dates, [1.5, 2.5], [[1, 0], [0, 2]]),
            datatype=["xarray"],
            bounds=bounds,
            vdims=hv.Dimension("Count", nodata=0),
        )
        assert_element_equal(img, expected)

    @dd_skip
    def test_aggregate_curve_datetimes_dask(self):
        df = pd.DataFrame(
            data=np.arange(1000),
            columns=["a"],
            index=pd.date_range("2019-01-01", freq="1min", periods=1000),
        )
        ddf = dd.from_pandas(df, npartitions=4)
        curve = hv.Curve(ddf, kdims=["index"], vdims=["a"])
        img = aggregate(curve, width=2, height=3, dynamic=False)
        bounds = (
            np.datetime64("2019-01-01T00:00:00.000000"),
            0.0,
            np.datetime64("2019-01-01T16:39:00.000000"),
            999.0,
        )
        dates = [
            np.datetime64("2019-01-01T04:09:45.000000000"),
            np.datetime64("2019-01-01T12:29:15.000000000"),
        ]
        expected = hv.Image(
            (dates, [166.5, 499.5, 832.5], [[332, 0], [167, 166], [0, 334]]),
            kdims=["index", "a"],
            vdims=hv.Dimension("Count", nodata=0),
            datatype=["xarray"],
            bounds=bounds,
        )
        assert_element_equal(img, expected)

    def test_aggregate_curve_datetimes_microsecond_timebase(self):
        dates = pd.date_range(start="2016-01-01", end="2016-01-03", freq="1D")
        xstart = np.datetime64("2015-12-31T23:59:59.723518000", "us")
        xend = np.datetime64("2016-01-03T00:00:00.276482000", "us")
        curve = hv.Curve((dates, [1, 2, 3]))
        img = aggregate(curve, width=2, height=2, x_range=(xstart, xend), dynamic=False)
        bounds = (
            np.datetime64("2015-12-31T23:59:59.723517952"),
            1.0,
            np.datetime64("2016-01-03T00:00:00.276482048"),
            3.0,
        )
        dates = [
            np.datetime64(
                "2016-01-01T11:59:59.861758976",
            ),
            np.datetime64("2016-01-02T12:00:00.138241024"),
        ]
        expected = hv.Image(
            (dates, [1.5, 2.5], [[1, 0], [0, 2]]),
            datatype=["xarray"],
            bounds=bounds,
            vdims=hv.Dimension("Count", nodata=0),
        )
        assert_element_equal(img, expected)

    def test_aggregate_ndoverlay_count_cat_datetimes_microsecond_timebase(self):
        dates = pd.date_range(start="2016-01-01", end="2016-01-03", freq="1D")
        xstart = np.datetime64("2015-12-31T23:59:59.723518000", "us")
        xend = np.datetime64("2016-01-03T00:00:00.276482000", "us")
        curve = hv.Curve((dates, [1, 2, 3]))
        curve2 = hv.Curve((dates, [3, 2, 1]))
        ndoverlay = hv.NdOverlay({0: curve, 1: curve2}, "Cat")
        img = aggregate(
            ndoverlay,
            aggregator=ds.count_cat("Cat"),
            width=2,
            height=2,
            x_range=(xstart, xend),
            dynamic=False,
        )
        assert isinstance(img, hv.ImageStack)
        x = pd.date_range(xstart, xend, periods=4).to_numpy()
        y = np.array([1.25, 1.75, 2.25, 2.75])
        cat = np.array([0.0, 1.0])
        a = np.array(
            [
                [[1, 0], [0, 0], [0, 0], [0, 1]],
                [[0, 0], [1, 0], [0, 1], [0, 0]],
                [[0, 0], [0, 1], [1, 1], [0, 0]],
                [[0, 1], [0, 0], [0, 0], [1, 0]],
            ],
            dtype=np.uint32,
        )
        xrds = xr.DataArray(a, dims=("y", "x", "Cat"), coords={"y": y, "Cat": cat, "x": x})
        expected = hv.ImageStack(xrds, kdims=["x", "y"], vdims=["0.0", "1.0"])
        assert (expected.data == a).all()

    def test_aggregate_dt_xaxis_constant_yaxis(self):
        df = pd.DataFrame(
            {"y": np.ones(100)}, index=pd.date_range("1980-01-01", periods=100, freq="1min")
        )
        img = rasterize(hv.Curve(df), dynamic=False, width=3)
        xs = np.array(
            [
                "1980-01-01T00:16:30.000000",
                "1980-01-01T00:49:30.000000",
                "1980-01-01T01:22:30.000000",
            ],
            dtype="datetime64[us]",
        )
        ys = np.array([])
        bounds = (
            np.datetime64("1980-01-01T00:00:00.000000"),
            1.0,
            np.datetime64("1980-01-01T01:39:00.000000"),
            1.0,
        )
        expected = hv.Image(
            (xs, ys, np.empty((0, 3))),
            ["index", "y"],
            vdims=hv.Dimension("Count", nodata=0),
            xdensity=1,
            ydensity=1,
            bounds=bounds,
        )
        assert_element_equal(img, expected)

    def test_aggregate_ndoverlay(self):
        ds = hv.Dataset([(0.2, 0.3, 0), (0.4, 0.7, 1), (0, 0.99, 2)], kdims=["x", "y", "z"])
        ndoverlay = ds.to(hv.Points, ["x", "y"], [], "z").overlay()
        expected = hv.Image(
            ([0.25, 0.75], [0.25, 0.75], [[1, 0], [2, 0]]), vdims=[hv.Dimension("Count", nodata=0)]
        )
        img = aggregate(
            ndoverlay, dynamic=False, x_range=(0, 1), y_range=(0, 1), width=2, height=2
        )
        assert_element_equal(img, expected)

    def test_aggregate_path(self):
        path = hv.Path([[(0.2, 0.3), (0.4, 0.7)], [(0.4, 0.7), (0.8, 0.99)]])
        expected = hv.Image(
            ([0.25, 0.75], [0.25, 0.75], [[1, 0], [2, 1]]), vdims=[hv.Dimension("Count", nodata=0)]
        )
        img = aggregate(path, dynamic=False, x_range=(0, 1), y_range=(0, 1), width=2, height=2)
        assert_element_equal(img, expected)

    def test_aggregate_path_does_not_split(self, monkeypatch):
        # Splitting is very slow for many paths, e.g. Graph edgepaths
        def split(*args, **kwargs):
            raise AssertionError("Path should not be split")

        monkeypatch.setattr(hv.core.data.MultiInterface, "split", split)
        path = hv.Path([[(0.2, 0.3), (0.4, 0.7)], [(0.4, 0.7), (0.8, 0.99)]])
        expected = hv.Image(
            ([0.25, 0.75], [0.25, 0.75], [[1, 0], [2, 1]]), vdims=[hv.Dimension("Count", nodata=0)]
        )
        img = aggregate(path, dynamic=False, x_range=(0, 1), y_range=(0, 1), width=2, height=2)
        assert_element_equal(img, expected)

    def test_aggregate_contours_with_vdim(self):
        contours = hv.Contours(
            [[(0.2, 0.3, 1), (0.4, 0.7, 1)], [(0.4, 0.7, 2), (0.8, 0.99, 2)]], vdims="z"
        )
        img = rasterize(contours, dynamic=False)
        assert img.vdims == ["z"]

    def test_aggregate_contours_without_vdim(self):
        contours = hv.Contours([[(0.2, 0.3), (0.4, 0.7)], [(0.4, 0.7), (0.8, 0.99)]])
        img = rasterize(contours, dynamic=False)
        assert img.vdims == [hv.Dimension("Any", nodata=0)]

    def test_aggregate_dframe_nan_path(self):
        path = hv.Path([hv.Path([[(0.2, 0.3), (0.4, 0.7)], [(0.4, 0.7), (0.8, 0.99)]]).dframe()])
        expected = hv.Image(
            ([0.25, 0.75], [0.25, 0.75], [[1, 0], [2, 1]]), vdims=[hv.Dimension("Count", nodata=0)]
        )
        img = aggregate(path, dynamic=False, x_range=(0, 1), y_range=(0, 1), width=2, height=2)
        assert_element_equal(img, expected)

    def test_spikes_aggregate_count(self):
        spikes = hv.Spikes([1, 2, 3])
        agg = rasterize(spikes, width=5, dynamic=False, expand=False)
        expected = hv.Image(
            np.array([[1, 0, 1, 0, 1]]),
            vdims=hv.Dimension("Count", nodata=0),
            xdensity=2.5,
            ydensity=1,
            bounds=(1, 0, 3, 0.5),
        )
        assert_element_equal(agg, expected)

    @dd_skip
    def test_spikes_aggregate_count_dask(self):
        spikes = hv.Spikes([1, 2, 3], datatype=["dask"])
        agg = rasterize(spikes, width=5, dynamic=False, expand=False)
        expected = hv.Image(
            np.array([[1, 0, 1, 0, 1]]),
            vdims=hv.Dimension("Count", nodata=0),
            xdensity=2.5,
            ydensity=1,
            bounds=(1, 0, 3, 0.5),
        )
        assert_element_equal(agg, expected)

    def test_spikes_aggregate_dt_count(self):
        spikes = hv.Spikes(
            [dt.datetime(2016, 1, 1), dt.datetime(2016, 1, 2), dt.datetime(2016, 1, 3)]
        )
        agg = rasterize(spikes, width=5, dynamic=False, expand=False)
        bounds = (
            np.datetime64("2016-01-01T00:00:00.000000"),
            0,
            np.datetime64("2016-01-03T00:00:00.000000"),
            0.5,
        )
        expected = hv.Image(
            np.array([[1, 0, 1, 0, 1]]), vdims=hv.Dimension("Count", nodata=0), bounds=bounds
        )
        assert_element_equal(agg, expected)

    @dd_skip
    def test_spikes_aggregate_dt_count_dask(self):
        spikes = hv.Spikes(
            [dt.datetime(2016, 1, 1), dt.datetime(2016, 1, 2), dt.datetime(2016, 1, 3)],
            datatype=["dask"],
        )
        agg = rasterize(spikes, width=5, dynamic=False, expand=False)
        bounds = (
            np.datetime64("2016-01-01T00:00:00.000000"),
            0,
            np.datetime64("2016-01-03T00:00:00.000000"),
            0.5,
        )
        expected = hv.Image(
            np.array([[1, 0, 1, 0, 1]]), vdims=hv.Dimension("Count", nodata=0), bounds=bounds
        )
        assert_element_equal(agg, expected)

    def test_spikes_aggregate_spike_length(self):
        spikes = hv.Spikes([1, 2, 3])
        agg = rasterize(spikes, width=5, dynamic=False, expand=False, spike_length=7)
        expected = hv.Image(
            np.array([[1, 0, 1, 0, 1]]),
            vdims=hv.Dimension("Count", nodata=0),
            xdensity=2.5,
            ydensity=1,
            bounds=(1, 0, 3, 7.0),
        )
        assert_element_equal(agg, expected)

    def test_spikes_aggregate_with_height_count(self):
        spikes = hv.Spikes([(1, 0.2), (2, 0.8), (3, 0.4)], vdims="y")
        agg = rasterize(spikes, width=5, height=5, y_range=(0, 1), dynamic=False)
        xs = [1.2, 1.6, 2.0, 2.4, 2.8]
        ys = [0.1, 0.3, 0.5, 0.7, 0.9]
        arr = np.array(
            [[1, 0, 1, 0, 1], [1, 0, 1, 0, 1], [0, 0, 1, 0, 1], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0]]
        )
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    def test_spikes_aggregate_with_height_count_override(self):
        spikes = hv.Spikes([(1, 0.2), (2, 0.8), (3, 0.4)], vdims="y")
        agg = rasterize(spikes, width=5, height=5, y_range=(0, 1), spike_length=0.3, dynamic=False)
        xs = [1.2, 1.6, 2.0, 2.4, 2.8]
        ys = [0.1, 0.3, 0.5, 0.7, 0.9]
        arr = np.array(
            [[1, 0, 1, 0, 1], [1, 0, 1, 0, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
        )
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    def test_rasterize_regrid_and_spikes_overlay(self):
        img = hv.Image(([0.5, 1.5], [0.5, 1.5], [[0, 1], [2, 3]]))
        spikes = hv.Spikes(
            [
                (0.5, 0.2),
                (1.5, 0.8),
            ],
            vdims="y",
        )

        expected_regrid = hv.Image(
            (
                [0.25, 0.75, 1.25, 1.75],
                [0.25, 0.75, 1.25, 1.75],
                [[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 3, 3], [2, 2, 3, 3]],
            )
        )
        spikes_arr = np.array([[0, 1, 0, 1], [0, 1, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]])
        expected_spikes = hv.Image(
            ([0.25, 0.75, 1.25, 1.75], [0.25, 0.75, 1.25, 1.75], spikes_arr),
            vdims=hv.Dimension("Count", nodata=0),
        )
        overlay = img * spikes
        agg = rasterize(
            overlay,
            width=4,
            height=4,
            x_range=(0, 2),
            y_range=(0, 2),
            spike_length=0.5,
            upsample=True,
            dynamic=False,
        )
        assert_element_equal(agg.Image.I, expected_regrid)
        assert_element_equal(agg.Spikes.I, expected_spikes)

    @dd_skip
    def test_spikes_aggregate_with_height_count_dask(self):
        spikes = hv.Spikes([(1, 0.2), (2, 0.8), (3, 0.4)], vdims="y", datatype=["dask"])
        agg = rasterize(spikes, width=5, height=5, y_range=(0, 1), dynamic=False)
        xs = [1.2, 1.6, 2.0, 2.4, 2.8]
        ys = [0.1, 0.3, 0.5, 0.7, 0.9]
        arr = np.array(
            [[1, 0, 1, 0, 1], [1, 0, 1, 0, 1], [0, 0, 1, 0, 1], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0]]
        )
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    @dd_skip
    def test_spikes_aggregate_with_negative_height_count(self):
        spikes = hv.Spikes([(1, -0.2), (2, -0.8), (3, -0.4)], vdims="y", datatype=["dask"])
        agg = rasterize(spikes, width=5, height=5, y_range=(-1, 0), dynamic=False)
        xs = [1.2, 1.6, 2.0, 2.4, 2.8]
        ys = [-0.9, -0.7, -0.5, -0.3, -0.1]
        arr = np.array(
            [[0, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0], [0, 0, 1, 0, 1], [1, 0, 1, 0, 1]]
        )
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    @dd_skip
    def test_spikes_aggregate_with_positive_and_negative_height_count(self):
        spikes = hv.Spikes([(1, -0.2), (2, 0.8), (3, -0.4)], vdims="y", datatype=["dask"])
        agg = rasterize(spikes, width=5, height=5, y_range=(-1, 1), dynamic=False)
        xs = [1.2, 1.6, 2.0, 2.4, 2.8]
        ys = [-0.8, -0.4, 0.0, 0.4, 0.8]
        arr = np.array(
            [[0, 0, 0, 0, 0], [0, 0, 0, 0, 1], [1, 0, 1, 0, 1], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0]]
        )
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    def test_rectangles_aggregate_count(self):
        rects = hv.Rectangles([(0, 0, 1, 2), (1, 1, 3, 2)])
        agg = rasterize(rects, width=4, height=4, dynamic=False)
        xs = [0.375, 1.125, 1.875, 2.625]
        ys = [0.25, 0.75, 1.25, 1.75]
        arr = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [1, 2, 1, 1], [0, 0, 0, 0]])
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    def test_rectangles_aggregate_count_cat(self):
        rects = hv.Rectangles([(0, 0, 1, 2, "A"), (1, 1, 3, 2, "B")], vdims=["cat"])
        agg = rasterize(rects, width=4, height=4, aggregator=ds.count_cat("cat"), dynamic=False)
        xs = [0.375, 1.125, 1.875, 2.625]
        ys = [0.25, 0.75, 1.25, 1.75]
        arr1 = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]])
        arr2 = np.array(
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 1, 1, 1],
                [0, 0, 0, 0],
            ]
        )
        combined = np.stack([arr1.T, arr2.T], axis=2).astype(np.uint32)
        xrda = xr.DataArray(
            combined, coords={"x": xs, "y": ys, "cat": ["A", "B"]}, dims=["x", "y", "cat"]
        )
        expected = hv.ImageStack(xrda, kdims=["x", "y"], vdims=["A", "B"])
        assert_element_equal(agg, expected)

    def test_rectangles_aggregate_sum(self):
        rects = hv.Rectangles([(0, 0, 1, 2, 0.5), (1, 1, 3, 2, 1.5)], vdims=["value"])
        agg = rasterize(rects, width=4, height=4, aggregator="sum", dynamic=False)
        xs = [0.375, 1.125, 1.875, 2.625]
        ys = [0.25, 0.75, 1.25, 1.75]
        arr = np.array(
            [
                [0.5, 0.5, np.nan, np.nan],
                [0.5, 0.5, np.nan, np.nan],
                [0.5, 2.0, 1.5, 1.5],
                [np.nan, np.nan, np.nan, np.nan],
            ]
        )
        expected = hv.Image((xs, ys, arr), vdims="value")
        assert_element_equal(agg, expected)

    def test_rectangles_aggregate_dt_count(self):
        rects = hv.Rectangles(
            [
                (0, dt.datetime(2016, 1, 2), 4, dt.datetime(2016, 1, 3)),
                (1, dt.datetime(2016, 1, 1), 2, dt.datetime(2016, 1, 5)),
            ]
        )
        agg = rasterize(rects, width=4, height=4, dynamic=False)
        xs = [0.5, 1.5, 2.5, 3.5]
        ys = [
            np.datetime64("2016-01-01T12:00:00"),
            np.datetime64("2016-01-02T12:00:00"),
            np.datetime64("2016-01-03T12:00:00"),
            np.datetime64("2016-01-04T12:00:00"),
        ]
        arr = np.array([[0, 1, 1, 0], [1, 2, 2, 1], [0, 1, 1, 0], [0, 0, 0, 0]])
        bounds = (
            0.0,
            np.datetime64("2016-01-01T00:00:00"),
            4.0,
            np.datetime64("2016-01-05T00:00:00"),
        )
        expected = hv.Image((xs, ys, arr), bounds=bounds, vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    def test_segments_aggregate_count(self):
        segments = hv.Segments([(0, 1, 4, 1), (1, 0, 1, 4)])
        agg = rasterize(segments, width=4, height=4, dynamic=False)
        xs = [0.5, 1.5, 2.5, 3.5]
        ys = [0.5, 1.5, 2.5, 3.5]
        arr = np.array([[0, 1, 0, 0], [1, 2, 1, 1], [0, 1, 0, 0], [0, 1, 0, 0]])
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    def test_segments_aggregate_sum(self, instance=False):
        segments = hv.Segments([(0, 1, 4, 1, 2), (1, 0, 1, 4, 4)], vdims=["value"])
        if instance:
            agg = rasterize.instance(width=10, height=10, dynamic=False, aggregator="sum")(
                segments, width=4, height=4
            )
        else:
            agg = rasterize(segments, width=4, height=4, dynamic=False, aggregator="sum")
        xs = [0.5, 1.5, 2.5, 3.5]
        ys = [0.5, 1.5, 2.5, 3.5]
        na = np.nan
        arr = np.array([[na, 4, na, na], [2, 6, 2, 2], [na, 4, na, na], [na, 4, na, na]])
        expected = hv.Image((xs, ys, arr), vdims="value")
        assert_element_equal(agg, expected)

    def test_segments_aggregate_sum_instance(self):
        self.test_segments_aggregate_sum(instance=True)

    def test_segments_aggregate_dt_count(self):
        segments = hv.Segments(
            [
                (0, dt.datetime(2016, 1, 2), 4, dt.datetime(2016, 1, 2)),
                (1, dt.datetime(2016, 1, 1), 1, dt.datetime(2016, 1, 5)),
            ]
        )
        agg = rasterize(segments, width=4, height=4, dynamic=False)
        xs = [0.5, 1.5, 2.5, 3.5]
        ys = [
            np.datetime64("2016-01-01T12:00:00"),
            np.datetime64("2016-01-02T12:00:00"),
            np.datetime64("2016-01-03T12:00:00"),
            np.datetime64("2016-01-04T12:00:00"),
        ]
        arr = np.array([[0, 1, 0, 0], [1, 2, 1, 1], [0, 1, 0, 0], [0, 1, 0, 0]])
        bounds = (
            0.0,
            np.datetime64("2016-01-01T00:00:00"),
            4.0,
            np.datetime64("2016-01-05T00:00:00"),
        )
        expected = hv.Image((xs, ys, arr), bounds=bounds, vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    def test_area_aggregate_simple_count(self):
        area = hv.Area([1, 2, 1])
        agg = rasterize(area, width=4, height=4, y_range=(0, 3), dynamic=False)
        xs = [0.25, 0.75, 1.25, 1.75]
        ys = [0.375, 1.125, 1.875, 2.625]
        arr = np.array([[1, 1, 1, 1], [1, 1, 1, 1], [0, 1, 1, 0], [0, 0, 0, 0]])
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    def test_area_aggregate_negative_count(self):
        area = hv.Area([-1, -2, -3])
        agg = rasterize(area, width=4, height=4, y_range=(-3, 0), dynamic=False)
        xs = [0.25, 0.75, 1.25, 1.75]
        ys = [-2.625, -1.875, -1.125, -0.375]
        arr = np.array([[0, 0, 0, 1], [0, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]])
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    def test_area_aggregate_crossover_count(self):
        area = hv.Area([-1, 2, 3])
        agg = rasterize(area, width=4, height=4, y_range=(-3, 3), dynamic=False)
        xs = [0.25, 0.75, 1.25, 1.75]
        ys = [-2.25, -0.75, 0.75, 2.25]
        arr = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1], [0, 0, 1, 1]])
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    def test_spread_aggregate_symmetric_count(self):
        spread = hv.Spread([(0, 1, 0.8), (1, 2, 0.3), (2, 3, 0.8)])
        agg = rasterize(spread, width=4, height=4, dynamic=False)
        xs = [0.25, 0.75, 1.25, 1.75]
        ys = [0.65, 1.55, 2.45, 3.35]
        arr = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]])
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    def test_spread_aggregate_asymmetric_count(self):
        spread = hv.Spread(
            [(0, 1, 0.4, 0.8), (1, 2, 0.8, 0.4), (2, 3, 0.5, 1)], vdims=["y", "pos", "neg"]
        )
        agg = rasterize(spread, width=4, height=4, dynamic=False)
        xs = [0.25, 0.75, 1.25, 1.75]
        ys = [1.025, 1.875, 2.725, 3.575]
        arr = np.array([[0, 0, 0, 0], [1, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 1]])
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    def test_rgb_regrid_packed(self):
        coords = {"x": [1, 2], "y": [1, 2], "band": [0, 1, 2]}
        arr = np.array(
            [
                [[255, 10], [0, 30]],
                [[1, 0], [0, 0]],
                [[127, 0], [0, 68]],
            ]
        ).T
        da = xr.DataArray(data=arr, dims=("x", "y", "band"), coords=coords)
        im = hv.RGB(da, ["x", "y"])
        agg = rasterize(im, width=3, height=3, dynamic=False, upsample=True)
        xs = [0.8333333, 1.5, 2.166666]
        ys = [0.8333333, 1.5, 2.166666]
        arr = np.array(
            [
                [[255, 255, 10], [255, 255, 10], [0, 0, 30]],
                [[1, 1, 0], [1, 1, 0], [0, 0, 0]],
                [[127, 127, 0], [127, 127, 0], [0, 0, 68]],
            ]
        ).transpose((1, 2, 0))
        expected = hv.RGB((xs, ys, arr))
        assert_element_equal(agg, expected)

    @spd_skip
    def test_line_rasterize(self):
        path = hv.Path([[(0, 0), (1, 1), (2, 0)], [(0, 0), (0, 1)]], datatype=["spatialpandas"])
        agg = rasterize(path, width=4, height=4, dynamic=False)
        xs = [0.25, 0.75, 1.25, 1.75]
        ys = [0.125, 0.375, 0.625, 0.875]
        arr = np.array([[2, 0, 0, 1], [1, 1, 0, 1], [1, 1, 1, 0], [1, 0, 1, 0]])
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    @spd_skip
    def test_multi_line_rasterize(self):
        path = hv.Path(
            [{"x": [0, 1, 2, np.nan, 0, 0], "y": [0, 1, 0, np.nan, 0, 1]}],
            datatype=["spatialpandas"],
        )
        agg = rasterize(path, width=4, height=4, dynamic=False)
        xs = [0.25, 0.75, 1.25, 1.75]
        ys = [0.125, 0.375, 0.625, 0.875]
        arr = np.array([[2, 0, 0, 1], [1, 1, 0, 1], [1, 1, 1, 0], [1, 0, 1, 0]])
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    @spd_skip
    def test_ring_rasterize(self):
        path = hv.Path(
            [{"x": [0, 1, 2], "y": [0, 1, 0], "geom_type": "Ring"}], datatype=["spatialpandas"]
        )
        agg = rasterize(path, width=4, height=4, dynamic=False)
        xs = [0.25, 0.75, 1.25, 1.75]
        ys = [0.125, 0.375, 0.625, 0.875]
        arr = np.array([[1, 1, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0], [0, 0, 1, 0]])
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    @spd_skip
    def test_polygon_rasterize(self):
        poly = hv.Polygons(
            [{"x": [0, 1, 2], "y": [0, 1, 0], "holes": [[[(1.6, 0.2), (1, 0.8), (0.4, 0.2)]]]}]
        )
        agg = rasterize(poly, width=6, height=6, dynamic=False)
        xs = [0.166667, 0.5, 0.833333, 1.166667, 1.5, 1.833333]
        ys = [0.083333, 0.25, 0.416667, 0.583333, 0.75, 0.916667]
        arr = np.array(
            [
                [1, 1, 1, 1, 1, 1],
                [0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ]
        )
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)

    @spd_skip
    def test_polygon_rasterize_mean_agg(self):
        poly = hv.Polygons(
            [
                {"x": [0, 1, 2], "y": [0, 1, 0], "z": 2.4},
                {"x": [0, 0, 1], "y": [0, 1, 1], "z": 3.6},
            ],
            vdims="z",
        )
        agg = rasterize(poly, width=4, height=4, dynamic=False, aggregator="mean")
        xs = [0.25, 0.75, 1.25, 1.75]
        ys = [0.125, 0.375, 0.625, 0.875]
        arr = np.array(
            [
                [2.4, 2.4, 2.4, 2.4],
                [3.6, 2.4, 2.4, np.nan],
                [3.6, 2.4, 2.4, np.nan],
                [3.6, 3.6, np.nan, np.nan],
            ]
        )
        expected = hv.Image((xs, ys, arr), vdims="z")
        assert_element_equal(agg, expected)

    @spd_skip
    def test_multi_poly_rasterize(self):
        poly = hv.Polygons(
            [{"x": [0, 1, 2, np.nan, 0, 0, 1], "y": [0, 1, 0, np.nan, 0, 1, 1]}],
            datatype=["spatialpandas"],
        )
        agg = rasterize(poly, width=4, height=4, dynamic=False)
        xs = [0.25, 0.75, 1.25, 1.75]
        ys = [0.125, 0.375, 0.625, 0.875]
        arr = np.array([[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 0, 0]])
        expected = hv.Image((xs, ys, arr), vdims=hv.Dimension("Count", nodata=0))
        assert_element_equal(agg, expected)


class DatashaderCatAggregateTests:
    def setup_method(self):
        if DATASHADER_VERSION < (0, 11, 0):
            pytest.skip("Regridding operations require datashader>=0.11.0")

    def test_aggregate_points_categorical(self):
        points = hv.Points([(0.2, 0.3, "A"), (0.4, 0.7, "B"), (0, 0.99, "C")], vdims="z")
        img = aggregate(
            points,
            dynamic=False,
            x_range=(0, 1),
            y_range=(0, 1),
            width=2,
            height=2,
            aggregator=ds.by("z", ds.count()),
        )
        x = np.array([0.25, 0.75])
        y = np.array([0.25, 0.75])
        a = np.array([[1, 0], [0, 0]])
        b = np.array([[0, 1], [0, 0]])
        c = np.array([[0, 1], [0, 0]])
        xrds = xr.Dataset(
            coords={"x": x, "y": y},
            data_vars={"a": (("x", "y"), a), "b": (("x", "y"), b), "c": (("x", "y"), c)},
        )
        expected = hv.ImageStack(xrds, kdims=["x", "y"], vdims=["a", "b", "c"])
        actual = img.data
        expected_da = (
            expected.data.to_dataarray("z") if XARRAY_GE_2023_12_0 else expected.data.to_array("z")
        )
        assert (expected_da.values == actual.T.values).all()

    def test_aggregate_points_categorical_one_category(self):
        points = hv.Points([(0.2, 0.3, "A"), (0.4, 0.7, "A"), (0, 0.99, "A")], vdims="z")
        img = aggregate(
            points,
            dynamic=False,
            x_range=(0, 1),
            y_range=(0, 1),
            width=2,
            height=2,
            aggregator=ds.by("z", ds.count()),
        )
        x = np.array([0.25, 0.75])
        y = np.array([0.25, 0.75])
        a = np.array([[1, 2], [0, 0]])
        xrds = xr.DataArray(a, dims=("x", "y"), coords={"x": x, "y": y})
        expected = hv.ImageStack(xrds, kdims=["x", "y"], vdims=["a"])
        actual = img.data
        expected_da = (
            expected.data.to_dataarray("z") if XARRAY_GE_2023_12_0 else expected.data.to_array("z")
        )
        assert (expected_da.values == actual.T.values).all()

    def test_aggregate_points_categorical_mean(self):
        points = hv.Points(
            [(0.2, 0.3, "A", 0.1), (0.4, 0.7, "B", 0.2), (0, 0.99, "C", 0.3)], vdims=["cat", "z"]
        )
        img = aggregate(
            points,
            dynamic=False,
            x_range=(0, 1),
            y_range=(0, 1),
            width=2,
            height=2,
            aggregator=ds.by("cat", ds.mean("z")),
        )
        x = np.array([0.25, 0.75])
        y = np.array([0.25, 0.75])
        a = np.array([[0.1, np.nan], [np.nan, np.nan]])
        b = np.array([[np.nan, 0.2], [np.nan, np.nan]])
        c = np.array([[np.nan, 0.3], [np.nan, np.nan]])
        xrds = xr.Dataset(
            coords={"x": x, "y": y},
            data_vars={"a": (("x", "y"), a), "b": (("x", "y"), b), "c": (("x", "y"), c)},
        )
        expected = hv.ImageStack(xrds, kdims=["x", "y"], vdims=["a", "b", "c"])
        actual = img.data
        expected_da = (
            expected.data.to_dataarray("z") if XARRAY_GE_2023_12_0 else expected.data.to_array("z")
        )
        np.testing.assert_equal(expected_da.values, actual.T.values)


class DatashaderShadeTests:
    def test_shade_categorical_images_xarray(self):
        xs, ys = [0.25, 0.75], [0.25, 0.75]
        data = hv.NdOverlay(
            {
                "A": hv.Image(
                    (xs, ys, np.array([[1, 0], [0, 0]], dtype="u4")),
                    datatype=["xarray"],
                    vdims=hv.Dimension("z Count", nodata=0),
                ),
                "B": hv.Image(
                    (xs, ys, np.array([[0, 0], [1, 0]], dtype="u4")),
                    datatype=["xarray"],
                    vdims=hv.Dimension("z Count", nodata=0),
                ),
                "C": hv.Image(
                    (xs, ys, np.array([[0, 0], [1, 0]], dtype="u4")),
                    datatype=["xarray"],
                    vdims=hv.Dimension("z Count", nodata=0),
                ),
            },
            kdims=["z"],
        )
        shaded = shade(data, rescale_discrete_levels=False)
        r = [[228, 0], [66, 0]]
        g = [[26, 0], [150, 0]]
        b = [[28, 0], [129, 0]]
        a = [[40, 0], [255, 0]]
        expected = hv.RGB(
            (xs, ys, r, g, b, a),
            datatype=["grid"],
            vdims=[*hv.RGB.vdims, hv.Dimension("A", range=(0, 1))],
        )
        assert_element_equal(shaded, expected)

    def test_shade_categorical_images_grid(self):
        xs, ys = [0.25, 0.75], [0.25, 0.75]
        data = hv.NdOverlay(
            {
                "A": hv.Image(
                    (xs, ys, np.array([[1, 0], [0, 0]], dtype="u4")),
                    datatype=["grid"],
                    vdims=hv.Dimension("z Count", nodata=0),
                ),
                "B": hv.Image(
                    (xs, ys, np.array([[0, 0], [1, 0]], dtype="u4")),
                    datatype=["grid"],
                    vdims=hv.Dimension("z Count", nodata=0),
                ),
                "C": hv.Image(
                    (xs, ys, np.array([[0, 0], [1, 0]], dtype="u4")),
                    datatype=["grid"],
                    vdims=hv.Dimension("z Count", nodata=0),
                ),
            },
            kdims=["z"],
        )
        shaded = shade(data, rescale_discrete_levels=False)
        r = [[228, 0], [66, 0]]
        g = [[26, 0], [150, 0]]
        b = [[28, 0], [129, 0]]
        a = [[40, 0], [255, 0]]
        expected = hv.RGB(
            (xs, ys, r, g, b, a),
            datatype=["grid"],
            vdims=[*hv.RGB.vdims, hv.Dimension("A", range=(0, 1))],
        )
        assert_element_equal(shaded, expected)

    def test_shade_imagestack_all_nodata_transparent(self):
        xs, ys = [0.25, 0.75], [0.25, 0.75]
        img_stack = hv.ImageStack(
            (xs, ys, np.zeros((2, 2)), np.full((2, 2), -1)),
            vdims=[hv.Dimension("a", nodata=0), hv.Dimension("b", nodata=-1)],
        )
        shaded = shade(img_stack)
        assert (shaded.dimension_values("A") == 0).all()

    @pytest.mark.parametrize("aggregator", list(AggregationOperation._agg_methods))
    def test_datashade_empty_points_transparent(self, aggregator):
        points = hv.Points([], vdims="val")
        img = datashade(
            points,
            dynamic=False,
            x_range=(0, 1),
            y_range=(0, 1),
            width=2,
            height=2,
            aggregator=aggregator,
        )
        assert (img.dimension_values("A") == 0).all()

    def test_shade_dt_xaxis_constant_yaxis(self):
        df = pd.DataFrame(
            {"y": np.ones(100)}, index=pd.date_range("1980-01-01", periods=100, freq="1min")
        )
        rgb = shade(rasterize(hv.Curve(df), dynamic=False, width=3))
        xs = np.array(
            [
                "1980-01-01T00:16:30.000000",
                "1980-01-01T00:49:30.000000",
                "1980-01-01T01:22:30.000000",
            ],
            dtype="datetime64[us]",
        )
        ys = np.array([])
        bounds = (
            np.datetime64("1980-01-01T00:00:00.000000"),
            1.0,
            np.datetime64("1980-01-01T01:39:00.000000"),
            1.0,
        )
        expected = hv.RGB(
            (xs, ys, np.empty((0, 3, 4))), ["index", "y"], xdensity=1, ydensity=1, bounds=bounds
        )
        assert_element_equal(rgb, expected)


class DatashaderRegridTests:
    """
    Tests for datashader aggregation
    """

    def test_regrid_mean(self):
        img = hv.Image((range(10), range(5), np.arange(10) * np.arange(5)[np.newaxis].T))
        regridded = regrid(img, width=2, height=2, dynamic=False)
        expected = hv.Image(([2.0, 7.0], [0.75, 3.25], [[1, 5], [6, 22]]))
        assert_element_equal(regridded, expected)

    def test_regrid_mean_xarray_transposed(self):
        img = hv.Image(
            (range(10), range(5), np.arange(10) * np.arange(5)[np.newaxis].T), datatype=["xarray"]
        )
        img.data = img.data.transpose()
        regridded = regrid(img, width=2, height=2, dynamic=False)
        expected = hv.Image(([2.0, 7.0], [0.75, 3.25], [[1, 5], [6, 22]]))
        assert_element_equal(regridded, expected)

    def test_regrid_rgb_mean(self):
        arr = (np.arange(10) * np.arange(5)[np.newaxis].T).astype("float64")
        rgb = hv.RGB((range(10), range(5), arr, arr * 2, arr * 2))
        regridded = regrid(rgb, width=2, height=2, dynamic=False)
        new_arr = np.array([[1.6, 5.6], [6.4, 22.4]])
        expected = hv.RGB(
            ([2.0, 7.0], [0.75, 3.25], new_arr, new_arr * 2, new_arr * 2), datatype=["xarray"]
        )
        assert_element_equal(regridded, expected)

    def test_regrid_max(self):
        img = hv.Image((range(10), range(5), np.arange(10) * np.arange(5)[np.newaxis].T))
        regridded = regrid(img, aggregator="max", width=2, height=2, dynamic=False)
        expected = hv.Image(([2.0, 7.0], [0.75, 3.25], [[8, 18], [16, 36]]))
        assert_element_equal(regridded, expected)

    def test_regrid_upsampling(self):
        img = hv.Image(([0.5, 1.5], [0.5, 1.5], [[0, 1], [2, 3]]))
        regridded = regrid(img, width=4, height=4, upsample=True, dynamic=False)
        expected = hv.Image(
            (
                [0.25, 0.75, 1.25, 1.75],
                [0.25, 0.75, 1.25, 1.75],
                [[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 3, 3], [2, 2, 3, 3]],
            )
        )
        assert_element_equal(regridded, expected)

    def test_regrid_upsampling_linear(self):
        img = hv.Image(([0.5, 1.5], [0.5, 1.5], [[0, 1], [2, 3]]))
        regridded = regrid(
            img, width=4, height=4, upsample=True, interpolation="linear", dynamic=False
        )
        expected = hv.Image(
            (
                [0.25, 0.75, 1.25, 1.75],
                [0.25, 0.75, 1.25, 1.75],
                [[0, 0, 0, 1], [0, 1, 1, 1], [1, 1, 2, 2], [2, 2, 2, 3]],
            )
        )
        assert_element_equal(regridded, expected)

    def test_regrid_disabled_upsampling(self):
        img = hv.Image(([0.5, 1.5], [0.5, 1.5], [[0, 1], [2, 3]]))
        regridded = regrid(img, width=3, height=3, dynamic=False, upsample=False)
        assert_element_equal(regridded, img)

    def test_regrid_disabled_expand(self):
        img = hv.Image(([0.5, 1.5], [0.5, 1.5], [[0.0, 1.0], [2.0, 3.0]]))
        regridded = regrid(
            img, width=2, height=2, x_range=(-2, 4), y_range=(-2, 4), expand=False, dynamic=False
        )
        assert_element_equal(regridded, img)

    def test_regrid_zero_range(self):
        ls = np.linspace(0, 10, 200)
        xx, yy = np.meshgrid(ls, ls)
        img = hv.Image(np.sin(xx) * np.cos(yy), bounds=(0, 0, 1, 1))
        regridded = regrid(img, x_range=(-1, -0.5), y_range=(-1, -0.5), dynamic=False)
        expected = hv.Image(np.zeros((0, 0)), bounds=(0, 0, 0, 0), xdensity=1, ydensity=1)
        assert_element_equal(regridded, expected)


# None, False, and 'nearest' are expected to return the same Image values
@pytest.mark.parametrize("interpolation", [None, False, "nearest"])
def test_regrid_interpolation_nearest(interpolation):
    img = hv.Image(([0.5, 1.5], [0.5, 1.5], [[0, 1], [2, 3]]))
    regridded = regrid(
        img, width=4, height=4, upsample=True, interpolation=interpolation, dynamic=False
    )
    expected = hv.Image(
        (
            [0.25, 0.75, 1.25, 1.75],
            [0.25, 0.75, 1.25, 1.75],
            [[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 3, 3], [2, 2, 3, 3]],
        )
    )
    assert_element_equal(regridded, expected)


# 'bilinear' and 'linear' expected to return the same Image values
@pytest.mark.parametrize("interpolation", ["linear", "bilinear"])
def test_regrid_interpolation_linear(interpolation):
    img = hv.Image(([0.5, 1.5], [0.5, 1.5], [[0, 1], [2, 3]]))
    regridded = regrid(
        img, width=4, height=4, upsample=True, interpolation=interpolation, dynamic=False
    )
    expected = hv.Image(
        (
            [0.25, 0.75, 1.25, 1.75],
            [0.25, 0.75, 1.25, 1.75],
            [[0, 0, 0, 1], [0, 1, 1, 1], [1, 1, 2, 2], [2, 2, 2, 3]],
        )
    )
    assert_element_equal(regridded, expected)


@pytest.mark.parametrize("interpolation", [False, None])
def test_datashade_interpolation(interpolation):
    img = hv.Image((range(10), range(5), np.arange(10) * np.arange(5)[np.newaxis].T))
    shaded = datashade(img, interpolation=interpolation, dynamic=False, width=4, height=4)
    assert isinstance(shaded, hv.RGB)


class DatashaderRasterizeTests:
    """
    Tests for datashader aggregation
    """

    def setup_method(self):
        if DATASHADER_VERSION <= (0, 6, 4):
            pytest.skip("Regridding operations require datashader>=0.7.0")

        self.simplexes = [(0, 1, 2), (3, 2, 1)]
        self.vertices = [(0.0, 0.0), (0.0, 1.0), (1.0, 0), (1, 1)]
        self.simplexes_vdim = [(0, 1, 2, 0.5), (3, 2, 1, 1.5)]
        self.vertices_vdim = [(0.0, 0.0, 1), (0.0, 1.0, 2), (1.0, 0, 3), (1, 1, 4)]

    def test_rasterize_trimesh_no_vdims(self):
        trimesh = hv.TriMesh((self.simplexes, self.vertices))
        img = rasterize(trimesh, width=3, height=3, dynamic=False)
        image = hv.Image(
            np.array([[True, True, True], [True, True, True], [True, True, True]]),
            bounds=(0, 0, 1, 1),
            vdims=hv.Dimension("Any", nodata=0),
        )
        assert_element_equal(img, image)

    def test_rasterize_trimesh_no_vdims_zero_range(self):
        trimesh = hv.TriMesh((self.simplexes, self.vertices))
        img = rasterize(trimesh, height=2, x_range=(0, 0), dynamic=False)
        image = hv.Image(
            ([], [0.25, 0.75], np.zeros((2, 0))),
            bounds=(0, 0, 0, 1),
            xdensity=1,
            vdims=hv.Dimension("Any", nodata=0),
        )
        assert_element_equal(img, image)

    def test_rasterize_trimesh_with_vdims_as_wireframe(self):
        trimesh = hv.TriMesh((self.simplexes_vdim, self.vertices), vdims=["z"])
        img = rasterize(
            trimesh, width=3, height=3, aggregator="any", interpolation=None, dynamic=False
        )
        array = np.array([[True, True, True], [True, True, True], [True, True, True]])
        image = hv.Image(array, bounds=(0, 0, 1, 1), vdims=hv.Dimension("Any", nodata=0))
        assert_element_equal(img, image)

    def test_rasterize_trimesh(self):
        trimesh = hv.TriMesh((self.simplexes_vdim, self.vertices), vdims=["z"])
        img = rasterize(trimesh, width=3, height=3, dynamic=False)
        array = np.array([[0.5, 1.5, 1.5], [0.5, 0.5, 1.5], [0.5, 0.5, 0.5]])
        image = hv.Image(array, bounds=(0, 0, 1, 1))
        assert_element_equal(img, image)

    def test_rasterize_pandas_trimesh_implicit_nodes(self):
        simplex_df = pd.DataFrame(self.simplexes, columns=["v0", "v1", "v2"])
        vertex_df = pd.DataFrame(self.vertices_vdim, columns=["x", "y", "z"])

        trimesh = hv.TriMesh((simplex_df, vertex_df))
        img = rasterize(trimesh, width=3, height=3, dynamic=False)

        array = np.array(
            [[2.166667, 2.833333, 3.5], [1.833333, 2.5, 3.166667], [1.5, 2.166667, 2.833333]]
        )
        image = hv.Image(array, bounds=(0, 0, 1, 1))
        assert_element_equal(img, image)

    @dd_skip
    def test_rasterize_dask_trimesh_implicit_nodes(self):
        simplex_df = pd.DataFrame(self.simplexes, columns=["v0", "v1", "v2"])
        vertex_df = pd.DataFrame(self.vertices_vdim, columns=["x", "y", "z"])

        simplex_ddf = dd.from_pandas(simplex_df, npartitions=2)
        vertex_ddf = dd.from_pandas(vertex_df, npartitions=2)

        trimesh = hv.TriMesh((simplex_ddf, vertex_ddf))

        ri = rasterize.instance()
        img = ri(trimesh, width=3, height=3, dynamic=False, precompute=True)

        cache = ri._precomputed
        assert len(cache) == 1
        assert trimesh._plot_id in cache
        assert isinstance(cache[trimesh._plot_id]["mesh"], dd.DataFrame)

        array = np.array(
            [[2.166667, 2.833333, 3.5], [1.833333, 2.5, 3.166667], [1.5, 2.166667, 2.833333]]
        )
        image = hv.Image(array, bounds=(0, 0, 1, 1))
        assert_element_equal(img, image)

    @dd_skip
    def test_rasterize_dask_trimesh(self):
        simplex_df = pd.DataFrame(self.simplexes_vdim, columns=["v0", "v1", "v2", "z"])
        vertex_df = pd.DataFrame(self.vertices, columns=["x", "y"])

        simplex_ddf = dd.from_pandas(simplex_df, npartitions=2)
        vertex_ddf = dd.from_pandas(vertex_df, npartitions=2)

        tri_nodes = hv.Nodes(vertex_ddf, ["x", "y", "index"])
        trimesh = hv.TriMesh((simplex_ddf, tri_nodes), vdims=["z"])

        ri = rasterize.instance()
        img = ri(trimesh, width=3, height=3, dynamic=False, precompute=True)

        cache = ri._precomputed
        assert len(cache) == 1
        assert trimesh._plot_id in cache
        assert isinstance(cache[trimesh._plot_id]["mesh"], dd.DataFrame)

        array = np.array([[0.5, 1.5, 1.5], [0.5, 0.5, 1.5], [0.5, 0.5, 0.5]])
        image = hv.Image(array, bounds=(0, 0, 1, 1))
        assert_element_equal(img, image)

    @dd_skip
    def test_rasterize_dask_trimesh_with_node_vdims(self):
        simplex_df = pd.DataFrame(self.simplexes, columns=["v0", "v1", "v2"])
        vertex_df = pd.DataFrame(self.vertices_vdim, columns=["x", "y", "z"])

        simplex_ddf = dd.from_pandas(simplex_df, npartitions=2)
        vertex_ddf = dd.from_pandas(vertex_df, npartitions=2)

        tri_nodes = hv.Nodes(vertex_ddf, ["x", "y", "index"], ["z"])
        trimesh = hv.TriMesh((simplex_ddf, tri_nodes))

        ri = rasterize.instance()
        img = ri(trimesh, width=3, height=3, dynamic=False, precompute=True)

        cache = ri._precomputed
        assert len(cache) == 1
        assert trimesh._plot_id in cache
        assert isinstance(cache[trimesh._plot_id]["mesh"], dd.DataFrame)

        array = np.array(
            [[2.166667, 2.833333, 3.5], [1.833333, 2.5, 3.166667], [1.5, 2.166667, 2.833333]]
        )
        image = hv.Image(array, bounds=(0, 0, 1, 1))
        assert_element_equal(img, image)

    def test_rasterize_trimesh_node_vdim_precedence(self):
        nodes = hv.Points(self.vertices_vdim, vdims=["node_z"])
        trimesh = hv.TriMesh((self.simplexes_vdim, nodes), vdims=["z"])
        img = rasterize(trimesh, width=3, height=3, dynamic=False)

        array = np.array(
            [[2.166667, 2.833333, 3.5], [1.833333, 2.5, 3.166667], [1.5, 2.166667, 2.833333]]
        )
        image = hv.Image(array, bounds=(0, 0, 1, 1), vdims="node_z")
        assert_element_equal(img, image)

    def test_rasterize_trimesh_node_explicit_vdim(self):
        nodes = hv.Points(self.vertices_vdim, vdims=["node_z"])
        trimesh = hv.TriMesh((self.simplexes_vdim, nodes), vdims=["z"])
        img = rasterize(trimesh, width=3, height=3, dynamic=False, aggregator=ds.mean("z"))

        array = np.array([[0.5, 1.5, 1.5], [0.5, 0.5, 1.5], [0.5, 0.5, 0.5]])
        image = hv.Image(array, bounds=(0, 0, 1, 1))
        assert_element_equal(img, image)

    def test_rasterize_trimesh_zero_range(self):
        trimesh = hv.TriMesh((self.simplexes_vdim, self.vertices), vdims=["z"])
        img = rasterize(trimesh, x_range=(0, 0), height=2, dynamic=False)
        image = hv.Image(([], [0.25, 0.75], np.zeros((2, 0))), bounds=(0, 0, 0, 1), xdensity=1)
        assert_element_equal(img, image)

    def test_rasterize_trimesh_vertex_vdims(self):
        simplices = [(0, 1, 2), (3, 2, 1)]
        vertices = [(0.0, 0.0, 1), (0.0, 1.0, 2), (1.0, 0.0, 3), (1.0, 1.0, 4)]
        trimesh = hv.TriMesh((simplices, hv.Points(vertices, vdims="z")))
        img = rasterize(trimesh, width=3, height=3, dynamic=False)

        array = np.array(
            [[2.166667, 2.833333, 3.5], [1.833333, 2.5, 3.166667], [1.5, 2.166667, 2.833333]]
        )
        image = hv.Image(array, bounds=(0, 0, 1, 1), vdims="z")
        assert_element_equal(img, image)

    def test_rasterize_trimesh_ds_aggregator(self):
        trimesh = hv.TriMesh((self.simplexes_vdim, self.vertices), vdims=["z"])
        img = rasterize(trimesh, width=3, height=3, dynamic=False, aggregator=ds.mean("z"))
        array = np.array([[0.5, 1.5, 1.5], [0.5, 0.5, 1.5], [0.5, 0.5, 0.5]])
        image = hv.Image(array, bounds=(0, 0, 1, 1))
        assert_element_equal(img, image)

    def test_rasterize_trimesh_string_aggregator(self):
        trimesh = hv.TriMesh((self.simplexes_vdim, self.vertices), vdims=["z"])
        img = rasterize(trimesh, width=3, height=3, dynamic=False, aggregator="mean")
        array = np.array([[0.5, 1.5, 1.5], [0.5, 0.5, 1.5], [0.5, 0.5, 0.5]])
        image = hv.Image(array, bounds=(0, 0, 1, 1))
        assert_element_equal(img, image)

    def test_rasterize_quadmesh(self):
        qmesh = hv.QuadMesh(([0, 1], [0, 1], np.array([[0, 1], [2, 3]])))
        img = rasterize(qmesh, width=3, height=3, dynamic=False, aggregator=ds.mean("z"))
        image = hv.Image(
            np.array([[2, 3, 3], [2, 3, 3], [0, 1, 1]]), bounds=(-0.5, -0.5, 1.5, 1.5)
        )
        assert_element_equal(img, image)

    def test_rasterize_quadmesh_string_aggregator(self):
        qmesh = hv.QuadMesh(([0, 1], [0, 1], np.array([[0, 1], [2, 3]])))
        img = rasterize(qmesh, width=3, height=3, dynamic=False, aggregator="mean")
        image = hv.Image(
            np.array([[2, 3, 3], [2, 3, 3], [0, 1, 1]]), bounds=(-0.5, -0.5, 1.5, 1.5)
        )
        assert_element_equal(img, image)

    def test_rasterize_points(self):
        points = hv.Points([(0.2, 0.3), (0.4, 0.7), (0, 0.99)])
        img = rasterize(points, dynamic=False, x_range=(0, 1), y_range=(0, 1), width=2, height=2)
        expected = hv.Image(
            ([0.25, 0.75], [0.25, 0.75], [[1, 0], [2, 0]]), vdims=[hv.Dimension("Count", nodata=0)]
        )
        assert_element_equal(img, expected)

    def test_rasterize_curve(self):
        curve = hv.Curve([(0.2, 0.3), (0.4, 0.7), (0.8, 0.99)])
        expected = hv.Image(
            ([0.25, 0.75], [0.25, 0.75], [[1, 0], [1, 1]]), vdims=[hv.Dimension("Count", nodata=0)]
        )
        img = rasterize(curve, dynamic=False, x_range=(0, 1), y_range=(0, 1), width=2, height=2)
        assert_element_equal(img, expected)

    def test_rasterize_ndoverlay(self):
        ds = hv.Dataset([(0.2, 0.3, 0), (0.4, 0.7, 1), (0, 0.99, 2)], kdims=["x", "y", "z"])
        ndoverlay = ds.to(hv.Points, ["x", "y"], [], "z").overlay()
        expected = hv.Image(
            ([0.25, 0.75], [0.25, 0.75], [[1, 0], [2, 0]]), vdims=[hv.Dimension("Count", nodata=0)]
        )
        img = rasterize(
            ndoverlay, dynamic=False, x_range=(0, 1), y_range=(0, 1), width=2, height=2
        )
        assert_element_equal(img, expected)

    def test_rasterize_path(self):
        path = hv.Path([[(0.2, 0.3), (0.4, 0.7)], [(0.4, 0.7), (0.8, 0.99)]])
        expected = hv.Image(
            ([0.25, 0.75], [0.25, 0.75], [[1, 0], [2, 1]]), vdims=[hv.Dimension("Count", nodata=0)]
        )
        img = rasterize(path, dynamic=False, x_range=(0, 1), y_range=(0, 1), width=2, height=2)
        assert_element_equal(img, expected)

    def test_rasterize_image(self):
        img = hv.Image((range(10), range(5), np.arange(10) * np.arange(5)[np.newaxis].T))
        regridded = regrid(img, width=2, height=2, dynamic=False)
        expected = hv.Image(([2.0, 7.0], [0.75, 3.25], [[1, 5], [6, 22]]))
        assert_element_equal(regridded, expected)

    def test_rasterize_image_string_aggregator(self):
        img = hv.Image((range(10), range(5), np.arange(10) * np.arange(5)[np.newaxis].T))
        regridded = regrid(img, width=2, height=2, dynamic=False, aggregator="mean")
        expected = hv.Image(([2.0, 7.0], [0.75, 3.25], [[1, 5], [6, 22]]))
        assert_element_equal(regridded, expected)

    def test_rasterize_image_expand_default(self):
        # Should use expand=False by default
        assert not regrid.expand

        data = np.arange(100.0).reshape(10, 10)
        c = np.arange(10.0)
        da = xr.DataArray(data, coords=dict(x=c, y=c))
        rast_input = dict(x_range=(-1, 10), y_range=(-1, 10), precompute=True, dynamic=False)
        img = rasterize(hv.Image(da), **rast_input)
        output = img.data["z"].to_numpy()

        np.testing.assert_array_equal(output, data.T)
        assert not np.isnan(output).any()

        # Setting expand=True with the {x,y}_ranges will expand the data with nan's
        img = rasterize(hv.Image(da), expand=True, **rast_input)
        output = img.data["z"].to_numpy()
        assert np.isnan(output).any()

    def test_rasterize_apply_when_instance_with_line_width(self, rng):
        df = pd.DataFrame(rng.multivariate_normal((0, 0), [[0.1, 0.1], [0.1, 1.0]], (100,)))
        df.columns = ["a", "b"]

        curve = hv.Curve(df, kdims=["a"], vdims=["b"])
        # line_width is not a parameter
        custom_rasterize = rasterize.instance(line_width=2)
        assert {"line_width": 2} == custom_rasterize._rasterize__instance_kwargs
        output = apply_when(curve, operation=custom_rasterize, predicate=lambda x: len(x) > 10)
        hv.render(output, "bokeh")
        assert isinstance(output, hv.DynamicMap)
        overlay = output.items()[0][1]
        assert isinstance(overlay, hv.Overlay)
        assert len(overlay) == 2

    def test_rasterize_path_empty_string_as_cat_sep(self):
        # https://github.com/holoviz/holoviews/issues/6326
        df = pd.DataFrame(
            {
                "x": [1, 1, np.nan, 3, 3, np.nan],
                "y": [0, 1, np.nan, 0, 1, np.nan],
                # Empty strings on the sep rows.
                "cat": ["a", "a", "", "b", "b", ""],
            }
        )
        path = hv.Path(df, ["x", "y"])
        rasterized = rasterize(
            path,
            aggregator=ds.count_cat("cat"),
            dynamic=False,
            width=4,
            height=4,
            pixel_ratio=1,
        )
        expected = xr.DataArray(
            coords={
                "y": [0.125, 0.375, 0.625, 0.875],
                "x": [1.25, 1.75, 2.25, 2.75],
                "cat": ["a", "b"],
            },
            data=4 * [[[1, 0], [0, 0], [0, 0], [0, 1]]],
        )
        xr.testing.assert_equal(rasterized.data, expected)

    def test_rasterize_curve_with_timezone_aware_datetime(self):
        # Test for https://github.com/holoviz/holoviews/issues/5127
        t = pd.date_range(
            start="2020-01-01 10:00", end="2020-01-01 12:00", freq="h", tz="Asia/Shanghai"
        )
        d = pd.DataFrame({"t": t, "y": [1, 2, 3]})
        curve = hv.Curve(d, kdims=["t"], vdims=["y"])
        img = rasterize(curve, dynamic=False)
        assert isinstance(img, hv.Image)


@pytest.mark.parametrize(
    ("agg_input_fn", "index_col"),
    [
        (ds.first, [414, 406, 343, 310]),
        (ds.last, [426, 468, 483, 456]),
        (ds.min, [414, 406, 343, 310]),
        (ds.max, [414, 406, 420, 428]),
    ],
)
def test_rasterize_where_agg_no_column(point_plot, agg_input_fn, index_col):
    agg_fn = ds.where(agg_input_fn("val"))
    rast_input = dict(dynamic=False, x_range=(-1, 1), y_range=(-1, 1), width=2, height=2)
    img = rasterize(point_plot, aggregator=agg_fn, **rast_input)

    assert list(img.data) == ["__index__", "s", "val", "cat"]
    assert list(img.vdims) == ["val", "s", "cat"]  # val first and no __index__

    # N=100 in point_data is chosen to have a big enough sample size
    # so that the index are not the same for the different agg_input_fn
    np.testing.assert_array_equal(img.data["__index__"].data.flatten(), index_col)

    img_simple = rasterize(point_plot, aggregator=agg_input_fn("val"), **rast_input)
    np.testing.assert_array_equal(img_simple["val"], img["val"])


@pytest.mark.parametrize("agg_input_fn", [ds.first, ds.last, ds.min, ds.max])
def test_rasterize_where_agg_with_column(point_plot, agg_input_fn):
    agg_fn = ds.where(agg_input_fn("val"), "s")
    rast_input = dict(dynamic=False, x_range=(-1, 1), y_range=(-1, 1), width=2, height=2)
    img = rasterize(point_plot, aggregator=agg_fn, **rast_input)

    assert list(img.data) == ["s"]
    img_no_column = rasterize(point_plot, aggregator=ds.where(agg_input_fn("val")), **rast_input)
    np.testing.assert_array_equal(img["s"], img_no_column["s"])


@pytest.mark.parametrize("agg_input_fn", [ds.first, ds.last, ds.min, ds.max])
def test_rasterize_where_agg_with_undeclared_selector_column(point_data, agg_input_fn):
    points = hv.Points(point_data, kdims=["x", "y"], vdims=["val"])
    agg_fn = ds.where(agg_input_fn("s"), "val")
    rast_input = dict(dynamic=False, x_range=(-1, 1), y_range=(-1, 1), width=2, height=2)
    img = rasterize(points, aggregator=agg_fn, **rast_input)

    assert list(img.data) == ["val"]
    img_full = rasterize(hv.Points(point_data), aggregator=agg_fn, **rast_input)
    np.testing.assert_array_equal(img["val"], img_full["val"])


def test_rasterize_summarize(point_plot):
    agg_fn_count, agg_fn_first = ds.count(), ds.first("val")
    agg_fn = ds.summary(count=agg_fn_count, first=agg_fn_first)
    rast_input = dict(dynamic=False, x_range=(-1, 1), y_range=(-1, 1), width=2, height=2)
    img_sum = rasterize(point_plot, aggregator=agg_fn, **rast_input)
    img_count = rasterize(point_plot, aggregator=agg_fn_count, **rast_input)
    img_first = rasterize(point_plot, aggregator=agg_fn_first, **rast_input)

    np.testing.assert_array_equal(img_sum["first"], img_first["val"])

    # Count has special handling in AggregationOperation which sets nodata=0
    # this is not done for count in summary.
    np.testing.assert_array_equal(img_sum["count"], np.nan_to_num(img_count["Count"]))


@pytest.mark.parametrize("sel_fn", [ds.first, ds.last, ds.min, ds.max])
def test_selector_rasterize(point_plot, sel_fn):
    inputs = dict(dynamic=False, x_range=(-1, 1), y_range=(-1, 1), width=10, height=10)
    img = rasterize(point_plot, selector=sel_fn("val"), **inputs)

    # Count is from the aggregator
    assert list(img.data) == ["Count", "__index__", "s", "val", "cat"]
    assert list(img.vdims) == [hv.Dimension("Count")]  # Only the dimension send to the frontend

    # The output for the selector should be equal to the output for the aggregator using
    # ds.where
    img_agg = rasterize(point_plot, aggregator=ds.where(sel_fn("val")), **inputs)
    for c in ["s", "val", "cat"]:
        np.testing.assert_array_equal(img.data[c], img_agg.data[c], err_msg=c)

    # Checking the count is also the same
    img_count = rasterize(point_plot, **inputs)
    np.testing.assert_array_equal(img["Count"], img_count["Count"])


@pytest.mark.parametrize("sel_fn", [ds.first, ds.last, ds.min, ds.max])
def test_selector_rasterize_empty_selector(point_plot, sel_fn):
    point_plot.data["index_col"] = point_plot.data.index
    inputs = dict(dynamic=False, x_range=(-1, 1), y_range=(-1, 1), width=10, height=10)
    # Empty selector will use index
    img = rasterize(point_plot, selector=sel_fn(), **inputs)
    exp = rasterize(point_plot, selector=sel_fn("index_col"), **inputs)

    for c in ["s", "val", "cat", "index_col"]:
        np.testing.assert_array_equal(img.data[c], exp.data[c], err_msg=c)


@pytest.mark.usefixtures("bokeh_backend")
def test_selector_hover_in_overlay(point_plot):
    inputs = dict(dynamic=False, x_range=(-1, 1), y_range=(-1, 1), width=10, height=10)
    overlay = rasterize(point_plot, selector=ds.first("val"), **inputs).opts(
        tools=["hover"]
    ) * hv.Points([])
    hv.renderer("bokeh").get_plot(overlay)


@pytest.mark.parametrize("sel_fn", [ds.first, ds.last, ds.min, ds.max])
def test_selector_datashade(point_plot, sel_fn):
    inputs = dict(dynamic=False, x_range=(-1, 1), y_range=(-1, 1), width=10, height=10)
    img = datashade(point_plot, selector=sel_fn("val"), **inputs)

    # RGBA is from the aggregator
    assert list(img.data) == [*"RGBA", "__index__", "s", "val", "cat"]
    assert list(img.vdims) == [*map(hv.Dimension, "RGBA")]  # Only the RGBA send to the frontend

    # The output for the selector should be equal to the output for the aggregator using
    # ds.where
    img_agg = rasterize(point_plot, aggregator=ds.where(sel_fn("val")), **inputs)
    for c in ["s", "val", "cat"]:
        np.testing.assert_array_equal(img.data[c], img_agg.data[c], err_msg=c)

    # Checking the RGBA is also the same
    img_count = datashade(point_plot, **inputs)
    for n in "RGBA":
        np.testing.assert_array_equal(img[n], img_count[n], err_msg=n)


@pytest.mark.parametrize("op_fn", [rasterize, datashade])
@pytest.mark.parametrize("agg_fn", [ds.count(), ds.by("cat")], ids=["count", "by"])
def test_selector_spread(point_plot, op_fn, agg_fn):
    inputs = dict(dynamic=False, x_range=(-1, 1), y_range=(-1, 1), width=10, height=10)
    img = op_fn(point_plot, aggregator=agg_fn, selector=ds.first("val"), **inputs)
    spread_img = spread(img)

    with suppress(AssertionError):  # We expect them to be different
        xr.testing.assert_equal(spread_img.data, img.data)
        raise ValueError("The spread should not be equal to the original image")

    with suppress(AssertionError):  # We expect them to be different
        np.testing.assert_array_equal(spread_img.data["__index__"], img.data["__index__"])
        raise ValueError("The spread should not be equal to the original image")

    data_nan = np.all([spread_img.data[v.name] == 0 for v in spread_img.vdims], axis=0)
    index_nan = spread_img.data["__index__"] == -1
    assert index_nan.sum() == 27  # Hard-coded
    np.testing.assert_array_equal(data_nan, index_nan)


def test_selector_rasterize_with_datetime_column(rng):
    n = 4
    df = pd.DataFrame(
        {
            "x": rng.uniform(-180, 180, n),
            "y": rng.uniform(-90, 90, n),
            "Timestamp": pd.date_range(start="2023-01-01", periods=n, freq="D", unit="ns"),
            "Value": rng.random(n) * 100,
        }
    )
    point_plot = hv.Points(df)
    rast_input = dict(dynamic=False, x_range=(-1, 1), y_range=(-1, 1), width=2, height=2)
    img_agg = rasterize(point_plot, selector=ds.first("Value"), **rast_input)

    assert img_agg.data["Timestamp"].dtype == np.dtype("datetime64[ns]")


def test_selector_datashade_bad_column_name(point_data):
    point_data = point_data.rename({"cat": "R"}, axis=1)
    assert "R" in point_data.columns

    point_plot = hv.Points(point_data)
    inputs = dict(dynamic=False, x_range=(-1, 1), y_range=(-1, 1), width=10, height=10)

    msg = "Cannot use 'R', 'G', 'B', or 'A' as columns, when using datashade with selector"
    with pytest.raises(ValueError, match=msg):
        datashade(point_plot, selector=ds.min("val"), **inputs)


@pytest.mark.usefixtures("bokeh_backend")
def test_rasterize_overlay_seeds_range_streams():
    s1 = hv.Scatter((np.array([0, 10]), np.array([0, 0])), "x", "y")
    s2 = hv.Scatter((np.array([0, 10]), np.array([5, 5])), "x", "y")
    overlay = rasterize(s1 * s2).opts(padding=0.1)

    plot = hv.renderer("bokeh").get_plot(overlay)

    stream = next((s for s in plot.source_streams if isinstance(s, RangeXY)), None)
    assert stream
    assert stream.x_range == (-1.0, 11.0)
    assert stream.y_range == (-0.5, 5.5)


@pytest.mark.usefixtures("bokeh_backend")
def test_rasterize_dynspread_per_element_overlay_seeds_range_streams():
    # Test for https://github.com/holoviz/holoviews/issues/6954
    s1 = hv.Scatter((np.array([0, 10]), np.array([0, 0])), "x", "y", label="s1")
    s2 = hv.Scatter((np.array([0, 10]), np.array([5, 5])), "x", "y", label="s2")

    d1 = dynspread(rasterize(s1), max_px=2, threshold=1)
    d2 = dynspread(rasterize(s2), max_px=2, threshold=1)
    overlay = hv.Overlay([d1, d2]).collate().opts(padding=0.1)

    plot = hv.renderer("bokeh").get_plot(overlay)

    for subplot in plot.subplots.values():
        stream = next((s for s in subplot.source_streams if isinstance(s, RangeXY)), None)
        assert stream
        assert stream.x_range == (-1.0, 11.0)
        assert stream.y_range == (-0.5, 5.5)


@pytest.mark.usefixtures("bokeh_backend")
def test_selector_single_categorical():
    # Test for https://github.com/holoviz/holoviews/issues/6595
    plot = hv.Points(([0, 1], [0, 1], ["A", "A"]), ["X", "Y"], "C")
    plot = rasterize(plot, aggregator=ds.count_cat("C"), selector=ds.first("X"))
    plot = dynspread(plot)
    # Should not fail
    hv.renderer("bokeh").get_plot(plot)


@pytest.mark.parametrize("use_selector", [False, True], ids=["no_selector", "selector"])
@pytest.mark.parametrize("ncat", [1, 2], ids=["one_category", "two_categories"])
def test_datashade_count_cat_single_category_not_transparent(ncat, use_selector):
    """Shading a count_cat aggregate with one category must leave visible pixels."""
    cats = ["A", "B"][:ncat]
    df = pd.DataFrame(
        {
            "X": np.linspace(-0.5, 0.5, ncat),
            "Y": np.linspace(-0.5, 0.5, ncat),
            "C": pd.Categorical(cats, categories=cats),
        }
    )
    kwargs = dict(
        dynamic=False,
        x_range=(-1, 1),
        y_range=(-1, 1),
        width=4,
        height=4,
        aggregator=ds.count_cat("C"),
        color_key=dict(zip(cats, ["#ff0000", "#00ff00"], strict=False)),
    )
    if use_selector:
        kwargs["selector"] = ds.first("X")

    img = datashade(hv.Points(df, ["X", "Y"], ["C"]), **kwargs)

    assert (img.dimension_values("A") > 0).any()


def test_geom_aggregate_with_summary():
    rects = hv.Rectangles(
        [
            (0, 0, 1, 1, 128, 100, 200),
            (2, 3, 4, 6, 100, 50, 80),
            (0.5, 2, 1.5, 4, 20, 200, 120),
            (2, 1, 3.5, 2.5, 110, 40, 240),
        ],
        vdims=["r", "g", "b"],
    )
    agg = rasterize(
        rects,
        width=4,
        height=4,
        dynamic=False,
        aggregator=ds.summary(
            r=ds.where(ds.max("x0"), "r"),
            g=ds.where(ds.max("x0"), "g"),
            b=ds.where(ds.max("x0"), "b"),
        ),
    )

    assert isinstance(agg, hv.Image)
    assert isinstance(agg.data, xr.Dataset)
    assert "r" in agg.data
    assert "g" in agg.data
    assert "b" in agg.data


def test_geom_aggregate_with_selector():
    rects = hv.Rectangles(
        [
            (0, 0, 1, 1, 10, 0),
            (2, 3, 4, 6, 20, 1),
            (0.5, 2, 1.5, 4, 30, 2),
            (2, 1, 3.5, 2.5, 40, 3),
        ],
        vdims=["value", "index_col"],
    )
    agg = rasterize(rects, width=4, height=4, dynamic=False, selector=ds.first("value"))

    assert isinstance(agg, hv.Image)
    assert isinstance(agg.data, xr.Dataset)
    expected_columns = ["__index__", "x0", "y0", "x1", "y1", "value", "index_col"]
    assert agg.data.attrs["selector_columns"] == expected_columns
    for c in expected_columns:
        assert c in agg.data

    agg_where = rasterize(
        rects,
        width=4,
        height=4,
        dynamic=False,
        aggregator=ds.where(ds.first("value"), "index_col"),
    )
    np.testing.assert_array_equal(agg.data["__index__"], agg_where.data["index_col"].fillna(-1))


@pytest.mark.parametrize(
    "aggregator",
    [
        ds.count_cat("cat"),
        ds.by("cat", ds.count()),
        ds.count_cat("Category"),
        ds.by("Category", ds.count()),
    ],
    ids=["count_cat", "by", "count_cat_with_label", "by_with_label"],
)
def test_geom_aggregate_with_by_and_selector(aggregator):
    rects = hv.Rectangles(
        [
            (0, 0, 1, 2, "A", 20, 0),
            (1, 1, 3, 2, "B", 300, 1),
        ],
        vdims=[("cat", "Category"), "value", "index_col"],
    )
    agg = rasterize(
        rects, width=4, height=4, dynamic=False, aggregator=aggregator, selector=ds.first("value")
    )

    assert isinstance(agg, hv.ImageStack)
    assert "A" in agg.vdims
    assert "B" in agg.vdims

    assert isinstance(agg.data, xr.Dataset)
    expected_columns = ["__index__", "x0", "y0", "x1", "y1", "cat", "value", "index_col"]
    assert agg.data.attrs["selector_columns"] == expected_columns
    for c in expected_columns:
        assert c in agg.data


class DatashaderSpreadTests:
    def test_spread_rgb_1px(self):
        arr = np.array(
            [
                [[0, 0, 0], [0, 1, 1], [0, 1, 1]],
                [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
            ],
            dtype=np.uint8,
        ).T
        spreaded = spread(hv.RGB(arr * 255))
        arr = np.array(
            [
                [[0, 0, 1], [0, 0, 1], [0, 0, 1]],
                [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
            ],
            dtype=np.uint8,
        ).T
        assert_element_equal(spreaded, hv.RGB(arr * 255))

    def test_spread_img_1px(self):
        if DATASHADER_VERSION < (0, 12, 0):
            pytest.skip("Datashader does not support DataArray yet")
        arr = np.array([[0, 0, 0], [0, 0, 0], [1, 1, 1]]).T
        spreaded = spread(hv.Image(arr))
        arr = np.array([[0, 0, 0], [2, 3, 2], [2, 3, 2]]).T
        assert_element_equal(spreaded, hv.Image(arr))


class DatashaderStackTests:
    def setup_method(self):
        self.rgb1_arr = np.array(
            [
                [[0, 1], [1, 0]],
                [[1, 0], [0, 1]],
                [[0, 0], [0, 0]],
            ],
            dtype=np.uint8,
        ).T
        self.rgb2_arr = np.array(
            [
                [[0, 0], [0, 0]],
                [[0, 0], [0, 0]],
                [[1, 0], [0, 1]],
            ],
            dtype=np.uint8,
        ).T
        self.rgb1 = hv.RGB(self.rgb1_arr * 255)
        self.rgb2 = hv.RGB(self.rgb2_arr * 255)

    def test_stack_add_compositor(self):
        combined = stack(self.rgb1 * self.rgb2, compositor="add")
        arr = np.array(
            [[[0, 255, 255], [255, 0, 0]], [[255, 0, 0], [0, 255, 255]]], dtype=np.uint8
        )
        expected = hv.RGB(arr)
        assert_element_equal(combined, expected)

    def test_stack_over_compositor(self):
        combined = stack(self.rgb1 * self.rgb2, compositor="over")
        assert_element_equal(combined, self.rgb2)

    def test_stack_over_compositor_reverse(self):
        combined = stack(self.rgb2 * self.rgb1, compositor="over")
        assert_element_equal(combined, self.rgb1)

    def test_stack_saturate_compositor(self):
        combined = stack(self.rgb1 * self.rgb2, compositor="saturate")
        assert_element_equal(combined, self.rgb1)

    def test_stack_saturate_compositor_reverse(self):
        combined = stack(self.rgb2 * self.rgb1, compositor="saturate")
        assert_element_equal(combined, self.rgb2)


def test_directly_connect_paths(bokeh_backend):
    # Import here to avoid slow collect time
    from holoviews.operation._datashader_bundling import directly_connect_edges

    graph = hv.Graph(((np.arange(8), np.zeros(8)),))
    direct = directly_connect_edges(graph)._split_edgepaths
    assert_element_equal(direct, graph.edgepaths)


class InspectorTests:
    """
    Tests for inspector operations
    """

    def setup_method(self):
        points = hv.Points([(0.2, 0.3), (0.4, 0.7), (0, 0.99)])
        self.pntsimg = rasterize(
            points, dynamic=False, height=4, width=4, x_range=(0, 1), y_range=(0, 1)
        )
        date_pts = hv.Points(
            [
                (np.datetime64("2024-09-25 11:00"), 0.3),
                (np.datetime64("2024-09-25 11:01"), 0.7),
                (np.datetime64("2024-09-25 11:04"), 0.99),
            ]
        )
        self.datesimg = rasterize(
            date_pts,
            dynamic=False,
            height=4,
            width=4,
            x_range=(np.datetime64("2024-09-25 11:00"), np.datetime64("2024-09-25 11:04")),
            y_range=(0, 1),
        )
        if spd is None:
            return

        xs1, xs2, ys1, ys2 = [1, 2, 3], [6, 7, 3], [2, 0, 7], [7, 5, 2]
        holes = [
            [[(1.5, 2), (2, 3), (1.6, 1.6)], [(2.1, 4.5), (2.5, 5), (2.3, 3.5)]],
        ]
        polydata = [
            {"x": xs1, "y": ys1, "holes": holes, "z": 1},
            {"x": xs2, "y": ys2, "holes": [[]], "z": 2},
        ]
        self.polysrgb = datashade(
            hv.Polygons(polydata, vdims=["z"], datatype=["spatialpandas"]),
            x_range=(0, 7),
            y_range=(0, 7),
            dynamic=False,
        )

    def teardown_method(self):
        Tap.x, Tap.y = None, None

    @spd_skip
    def test_inspect_points_or_polygons(self):
        polys = inspect(self.polysrgb, max_indicators=3, dynamic=False, pixels=1, x=6, y=5)
        assert_element_equal(
            polys, hv.Polygons([{"x": [6, 3, 7], "y": [7, 2, 5], "z": 2}], vdims="z")
        )
        points = inspect(self.pntsimg, max_indicators=3, dynamic=False, pixels=1, x=-0.1, y=-0.1)
        assert_data_equal(points.dimension_values("x"), np.array([]))
        assert_data_equal(points.dimension_values("y"), np.array([]))

    def test_points_inspection_1px_mask(self):
        points = inspect_points(
            self.pntsimg, max_indicators=3, dynamic=False, pixels=1, x=-0.1, y=-0.1
        )
        assert_data_equal(points.dimension_values("x"), np.array([]))
        assert_data_equal(points.dimension_values("y"), np.array([]))

    def test_points_inspection_2px_mask(self):
        points = inspect_points(
            self.pntsimg, max_indicators=3, dynamic=False, pixels=2, x=-0.1, y=-0.1
        )
        assert_data_equal(points.dimension_values("x"), np.array([0.2]))
        assert_data_equal(points.dimension_values("y"), np.array([0.3]))

    def test_points_inspection_4px_mask(self):
        points = inspect_points(
            self.pntsimg, max_indicators=3, dynamic=False, pixels=4, x=-0.1, y=-0.1
        )
        assert_data_equal(points.dimension_values("x"), np.array([0.2, 0.4]))
        assert_data_equal(points.dimension_values("y"), np.array([0.3, 0.7]))

    def test_points_inspection_5px_mask(self):
        points = inspect_points(
            self.pntsimg, max_indicators=3, dynamic=False, pixels=5, x=-0.1, y=-0.1
        )
        assert_data_equal(points.dimension_values("x"), np.array([0.2, 0.4, 0]))
        assert_data_equal(points.dimension_values("y"), np.array([0.3, 0.7, 0.99]))

    def test_inspection_5px_mask_points_df(self):
        inspector = inspect.instance(max_indicators=3, dynamic=False, pixels=5, x=-0.1, y=-0.1)
        inspector(self.pntsimg)
        assert list(inspector.hits["x"]) == [0.2, 0.4, 0.0]
        assert list(inspector.hits["y"]) == [0.3, 0.7, 0.99]

    def test_points_inspection_dict_streams(self):
        Tap.x, Tap.y = 0.4, 0.7
        points = inspect_points(
            self.pntsimg,
            max_indicators=3,
            dynamic=True,
            pixels=1,
            streams=dict(x=Tap.param.x, y=Tap.param.y),
        )
        assert len(points.streams) == 1
        assert isinstance(points.streams[0], Tap)
        assert points.streams[0].x == 0.4
        assert points.streams[0].y == 0.7

    def test_points_inspection_dict_streams_instance(self):
        Tap.x, Tap.y = 0.2, 0.3
        inspector = inspect_points.instance(
            max_indicators=3, dynamic=True, pixels=1, streams=dict(x=Tap.param.x, y=Tap.param.y)
        )
        points = inspector(self.pntsimg)
        assert len(points.streams) == 1
        assert isinstance(points.streams[0], Tap)
        assert points.streams[0].x == 0.2
        assert points.streams[0].y == 0.3

    def test_points_with_dates_inspection_1px_mask(self):
        points = inspect_points(
            self.datesimg,
            max_indicators=3,
            dynamic=False,
            pixels=1,
            x=np.datetime64("2024-09-25 11:01"),
            y=-0.1,
        )
        assert_data_equal(points.dimension_values("x"), np.array([]))
        assert_data_equal(points.dimension_values("y"), np.array([]))

    def test_points_with_dates_inspection_2px_mask(self):
        points = inspect_points(
            self.datesimg,
            max_indicators=3,
            dynamic=False,
            pixels=2,
            x=np.datetime64("2024-09-25 11:01"),
            y=-0.1,
        )
        assert_data_equal(
            points.dimension_values("x"), np.array([np.datetime64("2024-09-25 11:00")])
        )
        assert_data_equal(points.dimension_values("y"), np.array([0.3]))

    @spd_skip
    def test_polys_inspection_1px_mask_hit(self):
        polys = inspect_polygons(
            self.polysrgb, max_indicators=3, dynamic=False, pixels=1, x=6, y=5
        )
        assert_element_equal(
            polys, hv.Polygons([{"x": [6, 3, 7], "y": [7, 2, 5], "z": 2}], vdims="z")
        )

    @spd_skip
    def test_inspection_1px_mask_poly_df(self):
        inspector = inspect.instance(max_indicators=3, dynamic=False, pixels=1, x=6, y=5)
        inspector(self.polysrgb)
        assert len(inspector.hits) == 1
        data = [[6.0, 7.0, 3.0, 2.0, 7.0, 5.0, 6.0, 7.0]]
        assert inspector.hits.iloc[0].geometry == spd.geometry.polygon.Polygon(data)

    @spd_skip
    def test_polys_inspection_1px_mask_miss(self):
        polys = inspect_polygons(
            self.polysrgb, max_indicators=3, dynamic=False, pixels=1, x=0, y=0
        )
        assert_element_equal(polys, hv.Polygons([], vdims="z"))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32])
def test_uint_dtype(dtype):
    df = pd.DataFrame(np.arange(2, dtype=dtype), columns=["A"])
    curve = hv.Curve(df)
    img = rasterize(curve, dynamic=False, height=10, width=10)
    assert (np.asarray(img.data["Count"]) == np.eye(10)).all()


def test_uint64_dtype():
    df = pd.DataFrame(np.arange(2, dtype=np.uint64), columns=["A"])
    curve = hv.Curve(df)
    with pytest.raises(TypeError, match=r"Dtype of uint64 for column A is not supported."):
        rasterize(curve, dynamic=False, height=10, width=10)


def test_imagestack_datashader_color_key():
    d = np.arange(23)
    df = pd.DataFrame({"x": d, "y": d, "language": list(map(str, d))})
    points = hv.Points(df, ["x", "y"], ["language"])

    # This will run rasterize which outputs an ImageStack
    op = datashade(
        points,
        aggregator=ds.by("language", ds.count()),
        color_key=cc.glasbey_light,
    )
    hv.render(op)  # should not error out


def test_imagestack_datashade_count_cat():
    # Test for https://github.com/holoviz/holoviews/issues/6154
    df = pd.DataFrame({"x": range(3), "y": range(3), "c": range(3)})
    op = datashade(hv.Points(df), aggregator=ds.count_cat("c"))
    hv.render(op)  # should not error out


def test_imagestack_dynspread():
    df = pd.DataFrame({"x": [-16.8, 7.3], "y": [-0.42, 13.6], "language": ["Marathi", "Luganda"]})
    points = hv.Points(df, ["x", "y"], ["language"])
    op = dynspread(rasterize(points, aggregator=ds.by("language", ds.count())))
    hv.render(op)  # should not error out


def test_datashade_count_cat_no_change_inplace():
    # Test for https://github.com/holoviz/holoviews/issues/6324
    df = pd.DataFrame({"x": range(3), "y": range(3), "c": list(map(str, range(3)))})
    expected_dtype = pd.StringDtype(na_value=np.nan) if PANDAS_GE_3_0_0 else "object"
    assert df["c"].dtype == expected_dtype
    op = datashade(hv.Points(df), aggregator=ds.count_cat("c"))
    hv.render(op)
    # Should not convert to category dtype
    assert df["c"].dtype == expected_dtype


@pl_skip
@pa_skip
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("op", [aggregate, rasterize, datashade])
def test_points_polars(lazy, op):
    data = {"x": [0.2, 0.4, 0.0], "y": [0.3, 0.7, 0.99]}
    op_kwargs = dict(dynamic=False, x_range=(0, 1), y_range=(0, 1), width=2, height=2)

    polars_df = pl.LazyFrame(data) if lazy else pl.DataFrame(data)
    polars_img = op(hv.Points(polars_df), **op_kwargs)

    pandas_df = pd.DataFrame(data)
    pandas_img = op(hv.Points(pandas_df), **op_kwargs)

    xr.testing.assert_equal(polars_img.data, pandas_img.data)


@pytest.mark.parametrize("aggregator", [ds.count(), ds.count("Price")])
def test_wide_data_lines(aggregator):
    df = pd.DataFrame({"AAPL": [1, 2, 3], "MSFT": [3, 2, 1]})

    a = hv.Curve(df, "index", [("AAPL", "Price")])
    b = hv.Curve(df, "index", [("MSFT", "Price")])
    overlay = hv.NdOverlay({"AAPL": a, "MSFT": b}, kdims=["Ticker"])

    res = rasterize(overlay, dynamic=False, width=3, height=3, aggregator=aggregator)
    arr = np.array([[1, np.nan, 1], [np.nan, 2, np.nan], [1, np.nan, 1]])
    assert_data_equal(res.dimension_values(2, flat=False), arr)
