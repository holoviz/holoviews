from __future__ import annotations

import datetime as dt
from itertools import product

import numpy as np
import pandas as pd
import pytest

import holoviews as hv
from holoviews.core.data.interface import DataError
from holoviews.core.util import date_range
from holoviews.testing import assert_data_equal, assert_element_equal

from ..._deps import da, da_skip
from .base import (
    DatatypeContext,
    GriddedInterfaceTests,
    HomogeneousColumnTests,
    InterfaceTests,
)
from .test_imageinterface import (
    BaseHSVElementInterfaceTests,
    BaseImageElementInterfaceTests,
    BaseRGBElementInterfaceTests,
)


class BaseGridInterfaceTests(GriddedInterfaceTests, HomogeneousColumnTests, InterfaceTests):
    __test__ = False

    def test_dataset_dataframe_init_hm(self):
        with pytest.raises(DataError):
            hv.Dataset(pd.DataFrame({"x": self.xs, "x2": self.xs_2}), kdims=["x"], vdims=["x2"])

    def test_dataset_dataframe_init_hm_alias(self):
        with pytest.raises(DataError):
            hv.Dataset(pd.DataFrame({"x": self.xs, "x2": self.xs_2}), kdims=["x"], vdims=["x2"])

    def test_dataset_empty_constructor(self):
        ds = hv.Dataset([], ["x", "y"], ["z"])
        assert ds.interface.shape(ds, gridded=True) == (0, 0)

    def test_dataset_multi_vdim_empty_constructor(self):
        ds = hv.Dataset([], ["x", "y"], ["z1", "z2", "z3"])
        assert all(ds.dimension_values(vd, flat=False).shape == (0, 0) for vd in ds.vdims)

    def test_dataset_3d_empty_constructor(self):
        ds = hv.Dataset([], ["x", "y", "z"], ["v"])
        assert ds.interface.shape(ds, gridded=True) == (0, 0, 0)
        assert ds.dimension_values("v", flat=False).shape == (0, 0, 0)

    def test_dataset_3d_multi_vdim_empty_constructor(self):
        ds = hv.Dataset([], ["x", "y", "z"], ["v1", "v2"])
        assert ds.interface.shape(ds, gridded=True) == (0, 0, 0)
        assert all(ds.dimension_values(vd, flat=False).shape == (0, 0, 0) for vd in ds.vdims)

    def test_dataset_0d_empty_constructor_raises(self):
        with pytest.raises(DataError):
            hv.Dataset([], [], ["v"])

    def test_irregular_grid_data_values(self):
        nx, ny = 20, 5
        xs, ys = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5)
        zs = np.arange(100).reshape(5, 20)
        ds = hv.Dataset((xs, ys, zs), ["x", "y"], "z")
        assert_data_equal(ds.dimension_values(2, flat=False), zs)
        assert_data_equal(ds.interface.coords(ds, "x"), xs)
        assert_data_equal(ds.interface.coords(ds, "y"), ys)

    def test_irregular_grid_data_values_inverted_y(self):
        nx, ny = 20, 5
        xs, ys = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) * -1 + 0.5)
        zs = np.arange(100).reshape(5, 20)
        ds = hv.Dataset((xs, ys, zs), ["x", "y"], "z")
        assert_data_equal(ds.dimension_values(2, flat=False), zs)
        assert_data_equal(ds.interface.coords(ds, "x"), xs)
        assert_data_equal(ds.interface.coords(ds, "y"), ys)

    def test_dataset_sort_hm(self):
        pytest.skip("Not supported")

    def test_dataset_sort_reverse_hm(self):
        pytest.skip("Not supported")

    def test_dataset_sort_vdim_hm(self):
        exception = (
            "Compressed format cannot be sorted, either instantiate "
            "in the desired order or use the expanded format."
        )
        with pytest.raises(Exception, match=exception):
            self.dataset_hm.sort("y")

    def test_dataset_sort_reverse_vdim_hm(self):
        exception = (
            "Compressed format cannot be sorted, either instantiate "
            "in the desired order or use the expanded format."
        )
        with pytest.raises(Exception, match=exception):
            self.dataset_hm.sort("y", reverse=True)

    def test_dataset_sort_vdim_hm_alias(self):
        exception = (
            "Compressed format cannot be sorted, either instantiate "
            "in the desired order or use the expanded format."
        )
        with pytest.raises(Exception, match=exception):
            self.dataset_hm.sort("y")

    def test_dataset_groupby(self):
        assert self.dataset_hm.groupby("x").keys() == list(self.xs)

    def test_dataset_add_dimensions_value_hm(self):
        with pytest.raises(Exception, match="Cannot add key dimension to a dense representation"):
            self.dataset_hm.add_dimension("z", 1, 0)

    def test_dataset_add_dimensions_values_hm(self):
        table = self.dataset_hm.add_dimension("z", 1, range(1, 12), vdim=True)
        assert table.vdims[1] == "z"
        assert_data_equal(table.dimension_values("z"), np.array(list(range(1, 12))))

    def test_dataset_add_dimensions_values_hm_alias(self):
        table = self.dataset_hm.add_dimension(("z", "Z"), 1, range(1, 12), vdim=True)
        assert table.vdims[1] == "Z"
        assert_data_equal(table.dimension_values("Z"), np.array(list(range(1, 12))))

    def test_dataset_2D_columnar_shape(self, rng):
        array = rng.random((11, 11))
        dataset = hv.Dataset(
            {"x": self.xs, "y": self.y_ints, "z": array}, kdims=["x", "y"], vdims=["z"]
        )
        assert dataset.shape == (11 * 11, 3)

    def test_dataset_2D_gridded_shape(self, rng):
        array = rng.random((12, 11))
        dataset = hv.Dataset(
            {"x": self.xs, "y": range(12), "z": array}, kdims=["x", "y"], vdims=["z"]
        )
        assert dataset.interface.shape(dataset, gridded=True) == (12, 11)

    def test_dataset_2D_aggregate_partial_hm(self, rng):
        array = rng.random((11, 11))
        dataset = hv.Dataset(
            {"x": self.xs, "y": self.y_ints, "z": array}, kdims=["x", "y"], vdims=["z"]
        )
        assert_element_equal(
            dataset.aggregate(["x"], np.mean),
            hv.Dataset({"x": self.xs, "z": np.mean(array, axis=0)}, kdims=["x"], vdims=["z"]),
        )

    def test_dataset_2D_aggregate_partial_hm_alias(self, rng):
        array = rng.random((11, 11))
        dataset = hv.Dataset(
            {"x": self.xs, "y": self.y_ints, "z": array},
            kdims=[("x", "X"), ("y", "Y")],
            vdims=[("z", "Z")],
        )
        assert_element_equal(
            dataset.aggregate(["X"], np.mean),
            hv.Dataset(
                {"x": self.xs, "z": np.mean(array, axis=0)}, kdims=[("x", "X")], vdims=[("z", "Z")]
            ),
        )

    def test_dataset_2D_reduce_hm(self, rng):
        array = rng.random((11, 11))
        dataset = hv.Dataset(
            {"x": self.xs, "y": self.y_ints, "z": array}, kdims=["x", "y"], vdims=["z"]
        )
        output = (np.array(dataset.reduce(["x", "y"], np.mean)),)
        expected = np.mean(array)
        assert np.isclose(output, expected)

    def test_dataset_2D_reduce_hm_alias(self, rng):
        array = rng.random((11, 11))
        dataset = hv.Dataset(
            {"x": self.xs, "y": self.y_ints, "z": array},
            kdims=[("x", "X"), ("y", "Y")],
            vdims=[("z", "Z")],
        )
        output = (np.array(dataset.reduce(["x", "y"], np.mean)),)
        expected = np.mean(array)
        assert np.isclose(output, expected)
        output = (np.array(dataset.reduce(["X", "Y"], np.mean)),)
        assert np.isclose(output, expected)

    def test_dataset_groupby_dynamic(self, rng):
        array = rng.random((11, 11))
        dataset = hv.Dataset(
            {"x": self.xs, "y": self.y_ints, "z": array}, kdims=["x", "y"], vdims=["z"]
        )
        with DatatypeContext([self.datatype, "dictionary", "dataframe"], dataset):
            grouped = dataset.groupby("x", dynamic=True)
        first = hv.Dataset({"y": self.y_ints, "z": array[:, 0]}, kdims=["y"], vdims=["z"])
        assert_element_equal(grouped[0], first)

    def test_dataset_groupby_dynamic_alias(self, rng):
        array = rng.random((11, 11))
        dataset = hv.Dataset(
            {"x": self.xs, "y": self.y_ints, "z": array},
            kdims=[("x", "X"), ("y", "Y")],
            vdims=[("z", "Z")],
        )
        with DatatypeContext([self.datatype, "dictionary", "dataframe"], dataset):
            grouped = dataset.groupby("X", dynamic=True)
        first = hv.Dataset(
            {"y": self.y_ints, "z": array[:, 0]}, kdims=[("y", "Y")], vdims=[("z", "Z")]
        )
        assert_element_equal(grouped[0], first)

    def test_dataset_groupby_multiple_dims(self, rng):
        dataset = hv.Dataset(
            (range(8), range(8), range(8), range(8), rng.random((8, 8, 8, 8))),
            kdims=["a", "b", "c", "d"],
            vdims=["Value"],
        )
        grouped = dataset.groupby(["c", "d"])
        keys = list(product(range(8), range(8)))
        assert list(grouped.keys()) == keys
        for c, d in keys:
            assert_element_equal(grouped[c, d], dataset.select(c=c, d=d).reindex(["a", "b"]))

    def test_dataset_groupby_drop_dims(self, rng):
        array = rng.random((3, 20, 10))
        ds = hv.Dataset(
            {"x": range(10), "y": range(20), "z": range(3), "Val": array},
            kdims=["x", "y", "z"],
            vdims=["Val"],
        )
        with DatatypeContext([self.datatype, "dictionary", "dataframe"], (ds, hv.Dataset)):
            partial = ds.to(hv.Dataset, kdims=["x"], vdims=["Val"], groupby="y")
        assert_data_equal(partial.last["Val"], array[:, -1, :].T.flatten())

    def test_dataset_groupby_drop_dims_dynamic(self, rng):
        array = rng.random((3, 20, 10))
        ds = hv.Dataset(
            {"x": range(10), "y": range(20), "z": range(3), "Val": array},
            kdims=["x", "y", "z"],
            vdims=["Val"],
        )
        with DatatypeContext([self.datatype, "dictionary", "dataframe"], (ds, hv.Dataset)):
            partial = ds.to(hv.Dataset, kdims=["x"], vdims=["Val"], groupby="y", dynamic=True)
            assert_data_equal(partial[19]["Val"], array[:, -1, :].T.flatten())

    def test_dataset_groupby_drop_dims_with_vdim(self, rng):
        array = rng.random((3, 20, 10))
        ds = hv.Dataset(
            {"x": range(10), "y": range(20), "z": range(3), "Val": array, "Val2": array * 2},
            kdims=["x", "y", "z"],
            vdims=["Val", "Val2"],
        )
        with DatatypeContext([self.datatype, "dictionary", "dataframe"], (ds, hv.Dataset)):
            partial = ds.to(hv.Dataset, kdims=["Val"], vdims=["Val2"], groupby="y")
        assert_data_equal(partial.last["Val"], array[:, -1, :].T.flatten())

    def test_dataset_groupby_drop_dims_dynamic_with_vdim(self, rng):
        array = rng.random((3, 20, 10))
        ds = hv.Dataset(
            {"x": range(10), "y": range(20), "z": range(3), "Val": array, "Val2": array * 2},
            kdims=["x", "y", "z"],
            vdims=["Val", "Val2"],
        )
        with DatatypeContext([self.datatype, "dictionary", "dataframe"], (ds, hv.Dataset)):
            partial = ds.to(hv.Dataset, kdims=["Val"], vdims=["Val2"], groupby="y", dynamic=True)
            assert_data_equal(partial[19]["Val"], array[:, -1, :].T.flatten())

    def test_dataset_ndloc_lists(self):
        xs, ys = np.linspace(0.12, 0.81, 10), np.linspace(0.12, 0.391, 5)
        arr = np.arange(10) * np.arange(5)[np.newaxis].T
        ds = self.element(
            (xs, ys, arr), kdims=["x", "y"], vdims=["z"], datatype=[self.datatype, "dictionary"]
        )
        sliced = self.element(
            (xs[[1, 2, 3]], ys[[0, 1, 2]], arr[[0, 1, 2], [1, 2, 3]]),
            kdims=["x", "y"],
            vdims=["z"],
            datatype=["dictionary"],
        )
        assert_element_equal(ds.ndloc[[0, 1, 2], [1, 2, 3]], sliced)

    def test_dataset_ndloc_lists_invert_x(self):
        xs, ys = np.linspace(0.12, 0.81, 10), np.linspace(0.12, 0.391, 5)
        arr = np.arange(10) * np.arange(5)[np.newaxis].T
        ds = self.element(
            (xs[::-1], ys, arr),
            kdims=["x", "y"],
            vdims=["z"],
            datatype=[self.datatype, "dictionary"],
        )
        sliced = self.element(
            (xs[::-1][[8, 7, 6]], ys[[0, 1, 2]], arr[[0, 1, 2], [8, 7, 6]]),
            kdims=["x", "y"],
            vdims=["z"],
            datatype=["dictionary"],
        )
        assert_element_equal(ds.ndloc[[0, 1, 2], [1, 2, 3]], sliced)

    def test_dataset_ndloc_lists_invert_y(self):
        xs, ys = np.linspace(0.12, 0.81, 10), np.linspace(0.12, 0.391, 5)
        arr = np.arange(10) * np.arange(5)[np.newaxis].T
        ds = self.element(
            (xs, ys[::-1], arr),
            kdims=["x", "y"],
            vdims=["z"],
            datatype=[self.datatype, "dictionary"],
        )
        sliced = self.element(
            (xs[[1, 2, 3]], ys[::-1][[4, 3, 2]], arr[[4, 3, 2], [1, 2, 3]]),
            kdims=["x", "y"],
            vdims=["z"],
            datatype=["dictionary"],
        )
        assert_element_equal(ds.ndloc[[0, 1, 2], [1, 2, 3]], sliced)

    def test_dataset_ndloc_lists_invert_xy(self):
        xs, ys = np.linspace(0.12, 0.81, 10), np.linspace(0.12, 0.391, 5)
        arr = np.arange(10) * np.arange(5)[np.newaxis].T
        ds = self.element(
            (xs[::-1], ys[::-1], arr),
            kdims=["x", "y"],
            vdims=["z"],
            datatype=[self.datatype, "dictionary"],
        )
        sliced = self.element(
            (xs[::-1][[8, 7, 6]], ys[::-1][[4, 3, 2]], arr[[4, 3, 2], [8, 7, 6]]),
            kdims=["x", "y"],
            vdims=["z"],
            datatype=["dictionary"],
        )
        assert_element_equal(ds.ndloc[[0, 1, 2], [1, 2, 3]], sliced)

    def test_dataset_ndloc_slice_two_vdims(self):
        xs, ys = np.linspace(0.12, 0.81, 10), np.linspace(0.12, 0.391, 5)
        arr = np.arange(10) * np.arange(5)[np.newaxis].T
        arr2 = (np.arange(10) * np.arange(5)[np.newaxis].T)[::-1]
        ds = self.element(
            (xs, ys, arr, arr2),
            kdims=["x", "y"],
            vdims=["z", "z2"],
            datatype=[self.datatype, "dictionary"],
        )
        sliced = self.element(
            (xs[[1, 2, 3]], ys[[0, 1, 2]], arr[[0, 1, 2], [1, 2, 3]], arr2[[0, 1, 2], [1, 2, 3]]),
            kdims=["x", "y"],
            vdims=["z", "z2"],
            datatype=["dictionary"],
        )
        assert_element_equal(ds.ndloc[[0, 1, 2], [1, 2, 3]], sliced)

    def test_reindex_drop_scalars_xs(self):
        reindexed = self.dataset_grid.ndloc[:, 0].reindex()
        ds = hv.Dataset((self.grid_ys, self.grid_zs[:, 0]), "y", "z")
        assert_element_equal(reindexed, ds)

    def test_reindex_drop_scalars_ys(self):
        reindexed = self.dataset_grid.ndloc[0].reindex()
        ds = hv.Dataset((self.grid_xs, self.grid_zs[0]), "x", "z")
        assert_element_equal(reindexed, ds)

    def test_reindex_2d_grid_to_1d(self):
        with DatatypeContext([self.datatype, "dictionary", "dataframe"], self.dataset_grid):
            ds = self.dataset_grid.reindex(kdims=["x"])
        with DatatypeContext([self.datatype, "dictionary", "dataframe"], hv.Dataset):
            assert_element_equal(ds, hv.Dataset(self.dataset_grid.columns(), "x", "z"))

    def test_mask_2d_array(self, rng):
        array = rng.random((4, 3))
        ds = hv.Dataset(([0, 1, 2], [1, 2, 3, 4], array), ["x", "y"], "z")
        mask = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 0, 1]], dtype="bool")
        masked = ds.clone(ds.interface.mask(ds, mask))
        masked_array = masked.dimension_values(2, flat=False)
        expected = array.copy()
        expected[mask] = np.nan
        assert_data_equal(masked_array, expected)

    def test_mask_2d_array_x_reversed(self, rng):
        array = rng.random((4, 3))
        ds = hv.Dataset(([0, 1, 2][::-1], [1, 2, 3, 4], array[:, ::-1]), ["x", "y"], "z")
        mask = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 0, 1]], dtype="bool")
        masked = ds.clone(ds.interface.mask(ds, mask))
        masked_array = masked.dimension_values(2, flat=False)
        expected = array.copy()
        expected[mask] = np.nan
        assert_data_equal(masked_array, expected)

    def test_mask_2d_array_y_reversed(self, rng):
        array = rng.random((4, 3))
        ds = hv.Dataset(([0, 1, 2], [1, 2, 3, 4][::-1], array[::-1]), ["x", "y"], "z")
        mask = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 0, 1]], dtype="bool")
        masked = ds.clone(ds.interface.mask(ds, mask))
        masked_array = masked.dimension_values(2, flat=False)
        expected = array.copy()
        expected[mask] = np.nan
        assert_data_equal(masked_array, expected)

    def test_mask_2d_array_xy_reversed(self, rng):
        array = rng.random((4, 3))
        ds = hv.Dataset(([0, 1, 2][::-1], [1, 2, 3, 4][::-1], array[::-1, ::-1]), ["x", "y"], "z")
        mask = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 0, 1]], dtype="bool")
        masked = ds.clone(ds.interface.mask(ds, mask))
        masked_array = masked.dimension_values(2, flat=False)
        expected = array.copy()
        expected[mask] = np.nan
        assert_data_equal(masked_array, expected)

    def test_dataset_transform_replace_kdim_on_grid(self):
        transformed = self.dataset_grid.transform(x=hv.dim("x") * 2)
        expected = self.element(([0, 2], self.grid_ys, self.grid_zs), ["x", "y"], ["z"])
        assert_element_equal(transformed, expected)

    def test_dataset_transform_replace_vdim_on_grid(self):
        transformed = self.dataset_grid.transform(z=hv.dim("z") * 2)
        expected = self.element((self.grid_xs, self.grid_ys, self.grid_zs * 2), ["x", "y"], ["z"])
        assert_element_equal(transformed, expected)

    def test_dataset_transform_replace_kdim_on_inverted_grid(self):
        transformed = self.dataset_grid_inv.transform(x=hv.dim("x") * 2)
        expected = self.element(([2, 0], self.grid_ys[::-1], self.grid_zs), ["x", "y"], ["z"])
        assert_element_equal(transformed, expected)

    def test_dataset_transform_replace_vdim_on_inverted_grid(self):
        transformed = self.dataset_grid_inv.transform(z=hv.dim("z") * 2)
        expected = self.element(
            (self.grid_xs[::-1], self.grid_ys[::-1], self.grid_zs * 2), ["x", "y"], ["z"]
        )
        assert_element_equal(transformed, expected)


class GridInterfaceTests(BaseGridInterfaceTests):
    datatype = "grid"
    data_type = (dict,)
    element = hv.Dataset

    __test__ = True


@da_skip
class DaskGridInterfaceTests(GridInterfaceTests):
    def init_column_data(self):
        self.xs = np.arange(11)
        self.xs_2 = self.xs**2
        self.y_ints = da.from_array(self.xs * 2, 3)
        self.dataset_hm = self.element((self.xs, self.y_ints), ["x"], ["y"])
        self.dataset_hm_alias = self.element((self.xs, self.y_ints), [("x", "X")], [("y", "Y")])

    def init_grid_data(self):
        self.grid_xs = np.array([0, 1])
        self.grid_ys = np.array([0.1, 0.2, 0.3])
        self.grid_zs = da.from_array(np.array([[0, 1], [2, 3], [4, 5]]), 3)
        self.dataset_grid = self.element(
            (self.grid_xs, self.grid_ys, self.grid_zs), ["x", "y"], ["z"]
        )
        self.dataset_grid_alias = self.element(
            (self.grid_xs, self.grid_ys, self.grid_zs), [("x", "X"), ("y", "Y")], [("z", "Z")]
        )
        self.dataset_grid_inv = self.element(
            (self.grid_xs[::-1], self.grid_ys[::-1], self.grid_zs), ["x", "y"], ["z"]
        )

    def test_select_lazy(self):
        arr = da.from_array(np.arange(1, 12), 3)
        ds = hv.Dataset({"x": range(11), "y": arr}, "x", "y")
        assert isinstance(ds.select(x=(0, 5)).data["y"], da.Array)

    # TODO: Some of the test below are copy/pasted
    def test_dataset_array_hm(self):
        assert_data_equal(
            self.dataset_hm.array(), np.column_stack([self.xs, self.y_ints.compute()])
        )

    def test_dataset_array_hm_alias(self):
        assert_data_equal(
            self.dataset_hm_alias.array(), np.column_stack([self.xs, self.y_ints.compute()])
        )

    def test_dataset_add_dimensions_values_hm(self):
        arr = da.from_array(np.arange(1, 12), 3)
        table = self.dataset_hm.add_dimension("z", 1, arr, vdim=True)
        assert table.vdims[1] == "z"
        assert_data_equal(table.dimension_values("z"), np.arange(1, 12))

    def test_dataset_add_dimensions_values_hm_alias(self):
        arr = da.from_array(np.arange(1, 12), 3)
        table = self.dataset_hm.add_dimension(("z", "Z"), 1, arr, vdim=True)
        assert table.vdims[1] == "Z"
        assert_data_equal(table.dimension_values("Z"), np.arange(1, 12))

    def test_dataset_2D_columnar_shape(self, rng):
        array = da.from_array(rng.random((11, 11)), 3)
        dataset = hv.Dataset(
            {"x": self.xs, "y": self.y_ints, "z": array}, kdims=["x", "y"], vdims=["z"]
        )
        assert dataset.shape == (11 * 11, 3)

    def test_dataset_2D_gridded_shape(self, rng):
        array = da.from_array(rng.random((12, 11)), 3)
        dataset = hv.Dataset(
            {"x": self.xs, "y": range(12), "z": array}, kdims=["x", "y"], vdims=["z"]
        )
        assert dataset.interface.shape(dataset, gridded=True) == (12, 11)

    def test_dataset_2D_aggregate_partial_hm(self, rng):
        array = da.from_array(rng.random((11, 11)), 3)
        dataset = hv.Dataset(
            {"x": self.xs, "y": self.y_ints, "z": array}, kdims=["x", "y"], vdims=["z"]
        )
        assert_element_equal(
            dataset.aggregate(["x"], np.mean),
            hv.Dataset(
                {"x": self.xs, "z": np.mean(array, axis=0).compute()}, kdims=["x"], vdims=["z"]
            ),
        )

    def test_dataset_2D_aggregate_partial_hm_alias(self, rng):
        array = da.from_array(rng.random((11, 11)), 3)
        dataset = hv.Dataset(
            {"x": self.xs, "y": self.y_ints, "z": array},
            kdims=[("x", "X"), ("y", "Y")],
            vdims=[("z", "Z")],
        )
        assert_element_equal(
            dataset.aggregate(["X"], np.mean),
            hv.Dataset(
                {"x": self.xs, "z": np.mean(array, axis=0).compute()},
                kdims=[("x", "X")],
                vdims=[("z", "Z")],
            ),
        )

    def test_dataset_2D_reduce_hm(self, rng):
        array = da.from_array(rng.random((11, 11)), 3)
        dataset = hv.Dataset(
            {"x": self.xs, "y": self.y_ints, "z": array}, kdims=["x", "y"], vdims=["z"]
        )
        output = (dataset.reduce(["x", "y"], np.mean),)
        assert np.isclose(output, np.mean(array).compute())

    def test_dataset_2D_reduce_hm_alias(self, rng):
        array = rng.random((11, 11))
        dataset = hv.Dataset(
            {"x": self.xs, "y": self.y_ints, "z": array},
            kdims=[("x", "X"), ("y", "Y")],
            vdims=[("z", "Z")],
        )
        output = np.array(dataset.reduce(["x", "y"], np.mean))
        expected = np.mean(array)
        assert np.isclose(output, expected)
        output = np.array(dataset.reduce(["X", "Y"], np.mean))
        assert np.isclose(output, expected)

    def test_dataset_groupby_dynamic(self, rng):
        array = da.from_array(rng.random((11, 11)), 3)
        dataset = hv.Dataset(
            {"x": self.xs, "y": self.y_ints, "z": array}, kdims=["x", "y"], vdims=["z"]
        )
        with DatatypeContext([self.datatype, "dictionary", "dataframe"], dataset):
            grouped = dataset.groupby("x", dynamic=True)
        first = hv.Dataset(
            {"y": self.y_ints.compute(), "z": array[:, 0]}, kdims=["y"], vdims=["z"]
        )
        assert_element_equal(grouped[0], first)

    def test_dataset_groupby_dynamic_alias(self, rng):
        array = da.from_array(rng.random((11, 11)), 3)
        dataset = hv.Dataset(
            {"x": self.xs, "y": self.y_ints, "z": array},
            kdims=[("x", "X"), ("y", "Y")],
            vdims=[("z", "Z")],
        )
        with DatatypeContext([self.datatype, "dictionary", "dataframe"], dataset):
            grouped = dataset.groupby("X", dynamic=True)
        first = hv.Dataset(
            {"y": self.y_ints.compute(), "z": array[:, 0].compute()},
            kdims=[("y", "Y")],
            vdims=[("z", "Z")],
        )
        assert_element_equal(grouped[0], first)

    def test_dataset_groupby_multiple_dims(self, rng):
        dataset = hv.Dataset(
            (range(8), range(8), range(8), range(8), da.from_array(rng.random((8, 8, 8, 8)), 4)),
            kdims=["a", "b", "c", "d"],
            vdims=["Value"],
        )
        grouped = dataset.groupby(["c", "d"])
        keys = list(product(range(8), range(8)))
        assert list(grouped.keys()) == keys
        for c, d in keys:
            assert_element_equal(grouped[c, d], dataset.select(c=c, d=d).reindex(["a", "b"]))

    def test_dataset_groupby_drop_dims(self, rng):
        array = da.from_array(rng.random((3, 20, 10)), 3)
        ds = hv.Dataset(
            {"x": range(10), "y": range(20), "z": range(3), "Val": array},
            kdims=["x", "y", "z"],
            vdims=["Val"],
        )
        with DatatypeContext([self.datatype, "dictionary", "dataframe"], (ds, hv.Dataset)):
            partial = ds.to(hv.Dataset, kdims=["x"], vdims=["Val"], groupby="y")
        assert_data_equal(partial.last["Val"], array[:, -1, :].T.flatten().compute())

    def test_dataset_groupby_drop_dims_dynamic(self, rng):
        array = da.from_array(rng.random((3, 20, 10)), 3)
        ds = hv.Dataset(
            {"x": range(10), "y": range(20), "z": range(3), "Val": array},
            kdims=["x", "y", "z"],
            vdims=["Val"],
        )
        with DatatypeContext([self.datatype, "dictionary", "dataframe"], (ds, hv.Dataset)):
            partial = ds.to(hv.Dataset, kdims=["x"], vdims=["Val"], groupby="y", dynamic=True)
            assert_data_equal(partial[19]["Val"], array[:, -1, :].T.flatten().compute())

    def test_dataset_groupby_drop_dims_with_vdim(self, rng):
        array = da.from_array(rng.random((3, 20, 10)), 3)
        ds = hv.Dataset(
            {"x": range(10), "y": range(20), "z": range(3), "Val": array, "Val2": array * 2},
            kdims=["x", "y", "z"],
            vdims=["Val", "Val2"],
        )
        with DatatypeContext([self.datatype, "dictionary", "dataframe"], (ds, hv.Dataset)):
            partial = ds.to(hv.Dataset, kdims=["Val"], vdims=["Val2"], groupby="y")
        assert_data_equal(partial.last["Val"], array[:, -1, :].T.flatten().compute())

    def test_dataset_groupby_drop_dims_dynamic_with_vdim(self, rng):
        array = da.from_array(rng.random((3, 20, 10)), 3)
        ds = hv.Dataset(
            {"x": range(10), "y": range(20), "z": range(3), "Val": array, "Val2": array * 2},
            kdims=["x", "y", "z"],
            vdims=["Val", "Val2"],
        )
        with DatatypeContext([self.datatype, "dictionary", "dataframe"], (ds, hv.Dataset)):
            partial = ds.to(hv.Dataset, kdims=["Val"], vdims=["Val2"], groupby="y", dynamic=True)
            assert_data_equal(partial[19]["Val"], array[:, -1, :].T.flatten().compute())

    def test_dataset_get_dframe(self):
        df = self.dataset_hm.dframe()
        assert_data_equal(df.x.values, self.xs)
        assert_data_equal(df.y.values, self.y_ints.compute())

    def test_dataset_index_column_ht(self):
        assert_data_equal(self.dataset_hm["y"], self.y_ints.compute())


class ImageElement_GridInterfaceTests(BaseImageElementInterfaceTests):
    datatype = "grid"
    data_type = dict

    __test__ = True

    def init_data(self):
        self.image = hv.Image((self.xs, self.ys, self.array))
        self.image_inv = hv.Image((self.xs[::-1], self.ys[::-1], self.array[::-1, ::-1]))

    def test_init_data_datetime_xaxis(self):
        start = np.datetime64(dt.datetime.today())
        end = start + np.timedelta64(1, "s")
        xs = date_range(start, end, 10)
        hv.Image((xs, self.ys, self.array))

    def test_init_data_datetime_yaxis(self):
        start = np.datetime64(dt.datetime.today())
        end = start + np.timedelta64(1, "s")
        ys = date_range(start, end, 10)
        hv.Image((self.xs, ys, self.array))

    def test_init_bounds_datetime_xaxis(self):
        start = np.datetime64(dt.datetime.today())
        end = start + np.timedelta64(1, "s")
        xs = date_range(start, end, 10)
        image = hv.Image((xs, self.ys, self.array))
        assert image.bounds.lbrt() == (start, 0, end, 10)

    def test_init_bounds_datetime_yaxis(self):
        start = np.datetime64(dt.datetime.today())
        end = start + np.timedelta64(1, "s")
        ys = date_range(start, end, 10)
        image = hv.Image((self.xs, ys, self.array))
        assert image.bounds.lbrt() == (-10, start, 10, end)

    def test_init_densities_datetime_xaxis(self):
        start = np.datetime64(dt.datetime.today())
        end = start + np.timedelta64(1, "s")
        xs = date_range(start, end, 10)
        image = hv.Image((xs, self.ys, self.array))
        assert image.xdensity == 1e-5
        assert image.ydensity == 1

    def test_init_densities_datetime_yaxis(self):
        start = np.datetime64(dt.datetime.today())
        end = start + np.timedelta64(1, "s")
        ys = date_range(start, end, 10)
        image = hv.Image((self.xs, ys, self.array))
        assert image.xdensity == 0.5
        assert image.ydensity == 1e-5

    def test_sample_datetime_xaxis(self):
        start = np.datetime64(dt.datetime.today())
        end = start + np.timedelta64(1, "s")
        xs = date_range(start, end, 10)
        image = hv.Image((xs, self.ys, self.array))
        curve = image.sample(x=xs[3])
        assert_element_equal(curve, hv.Curve((self.ys, self.array[:, 3]), "y", "z"))

    def test_sample_datetime_yaxis(self):
        start = np.datetime64(dt.datetime.today())
        end = start + np.timedelta64(1, "s")
        ys = date_range(start, end, 10)
        image = hv.Image((self.xs, ys, self.array))
        curve = image.sample(y=ys[3])
        assert_element_equal(curve, hv.Curve((self.xs, self.array[3]), "x", "z"))

    def test_range_datetime_xdim(self):
        start = np.datetime64(dt.datetime.today())
        end = start + np.timedelta64(1, "s")
        xs = date_range(start, end, 10)
        image = hv.Image((xs, self.ys, self.array))
        assert image.range(0) == (start, end)

    def test_range_datetime_ydim(self):
        start = np.datetime64(dt.datetime.today())
        end = start + np.timedelta64(1, "s")
        ys = date_range(start, end, 10)
        image = hv.Image((self.xs, ys, self.array))
        assert image.range(1) == (start, end)

    def test_dimension_values_datetime_xcoords(self):
        start = np.datetime64(dt.datetime.today())
        end = start + np.timedelta64(1, "s")
        xs = date_range(start, end, 10)
        image = hv.Image((xs, self.ys, self.array))
        assert_data_equal(image.dimension_values(0, expanded=False), xs)

    def test_dimension_values_datetime_ycoords(self):
        start = np.datetime64(dt.datetime.today())
        end = start + np.timedelta64(1, "s")
        ys = date_range(start, end, 10)
        image = hv.Image((self.xs, ys, self.array))
        assert_data_equal(image.dimension_values(1, expanded=False), ys)

    def test_slice_datetime_xaxis(self):
        start = np.datetime64(dt.datetime.today())
        end = start + np.timedelta64(1, "s")
        xs = date_range(start, end, 10)
        image = hv.Image((xs, self.ys, self.array))
        sliced = image[start + np.timedelta64(530, "ms") : start + np.timedelta64(770, "ms")]
        assert_data_equal(sliced.dimension_values(2, flat=False), self.array[:, 5:8])

    def test_slice_datetime_yaxis(self):
        start = np.datetime64(dt.datetime.today())
        end = start + np.timedelta64(1, "s")
        ys = date_range(start, end, 10)
        image = hv.Image((self.xs, ys, self.array))
        sliced = image[:, start + np.timedelta64(120, "ms") : start + np.timedelta64(520, "ms")]
        assert_data_equal(sliced.dimension_values(2, flat=False), self.array[1:5, :])

    def test_slice_xaxis_inv(self):
        sliced = self.image_inv[0.3:5.2]
        assert sliced.bounds.lbrt() == (0, 0, 6, 10)
        assert sliced.xdensity == 0.5
        assert sliced.ydensity == 1
        assert_data_equal(sliced.dimension_values(2, flat=False), self.array[:, 5:8])

    def test_slice_yaxis_inv(self):
        sliced = self.image_inv[:, 1.2:5.2]
        assert sliced.bounds.lbrt() == (-10, 1.0, 10, 5)
        assert sliced.xdensity == 0.5
        assert sliced.ydensity == 1
        assert_data_equal(sliced.dimension_values(2, flat=False), self.array[1:5, :])

    def test_slice_both_axes_inv(self):
        sliced = self.image_inv[0.3:5.2, 1.2:5.2]
        assert sliced.bounds.lbrt() == (0, 1.0, 6, 5)
        assert sliced.xdensity == 0.5
        assert sliced.ydensity == 1
        assert_data_equal(sliced.dimension_values(2, flat=False), self.array[1:5, 5:8])

    def test_slice_x_index_y_inv(self):
        sliced = self.image_inv[0.3:5.2, 5.2]
        assert sliced.bounds.lbrt() == (0, 5.0, 6.0, 6.0)
        assert sliced.xdensity == 0.5
        assert sliced.ydensity == 1
        assert_data_equal(sliced.dimension_values(2, flat=False), self.array[5:6, 5:8])

    def test_index_x_slice_y_inv(self):
        sliced = self.image_inv[3.2, 1.2:5.2]
        assert sliced.bounds.lbrt() == (2.0, 1.0, 4.0, 5.0)
        assert sliced.xdensity == 0.5
        assert sliced.ydensity == 1
        assert_data_equal(sliced.dimension_values(2, flat=False), self.array[1:5, 6:7])


class RGBElement_GridInterfaceTests(BaseRGBElementInterfaceTests):
    datatype = "grid"
    data_type = dict

    __test__ = True

    def init_data(self):
        self.rgb = hv.RGB(
            (
                self.xs,
                self.ys,
                self.rgb_array[:, :, 0],
                self.rgb_array[:, :, 1],
                self.rgb_array[:, :, 2],
            )
        )


class RGBElement_PackedGridInterfaceTests(BaseRGBElementInterfaceTests):
    datatype = "grid"
    data_type = dict

    __test__ = True

    def init_data(self):
        self.rgb = hv.RGB((self.xs, self.ys, self.rgb_array))


class HSVElement_GridInterfaceTests(BaseHSVElementInterfaceTests):
    datatype = "grid"
    data_type = dict

    __test__ = True

    def init_data(self):
        self.hsv = hv.HSV(
            (
                self.xs,
                self.ys,
                self.hsv_array[:, :, 0],
                self.hsv_array[:, :, 1],
                self.hsv_array[:, :, 2],
            )
        )
