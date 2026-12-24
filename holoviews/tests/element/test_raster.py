"""
Unit tests of Raster elements
"""

from __future__ import annotations

import numpy as np
import pytest

import holoviews as hv
from holoviews.testing import assert_data_equal, assert_element_equal

from .._deps import xr, xr_skip


class TestRaster:
    def setup_method(self):
        self.array1 = np.array([(0, 1, 2), (3, 4, 5)])

    def test_raster_init(self):
        hv.Raster(self.array1)

    def test_raster_index(self):
        raster = hv.Raster(self.array1)
        assert raster[0, 1] == 3

    def test_raster_sample(self):
        raster = hv.Raster(self.array1)
        assert_element_equal(
            raster.sample(y=0),
            hv.Curve(np.array([(0, 0), (1, 1), (2, 2)]), kdims=["x"], vdims=["z"]),
        )

    @pytest.mark.parametrize(
        "samples",
        [[(0, 0), (2, 1)], ([0, 2], [0, 1]), np.array([[0, 0], [2, 1]])],
        ids=["list", "tuple", "ndarray"],
    )
    def test_raster_sample_points(self, samples):
        raster = hv.Raster(self.array1)
        assert_element_equal(
            raster.sample(samples),
            hv.Table([(0, 0, 0), (2, 1, 5)], kdims=["x", "y"], vdims=["z"]),
        )

    def test_raster_sample_all_dimensions(self):
        raster = hv.Raster(self.array1)
        assert_element_equal(
            raster.sample(x=2, y=1),
            hv.Table([(2, 1, 5)], kdims=["x", "y"], vdims=["z"]),
        )

    def test_raster_range_masked(self, rng):
        arr = rng.random((10, 10)) - 0.5
        arr = np.ma.masked_where(arr <= 0, arr)
        rrange = hv.Raster(arr).range(2)
        assert rrange == (np.min(arr), np.max(arr))


class TestRGB:
    def setup_method(self):
        self.rgb_array = np.random.default_rng(1).integers(0, 255, (3, 3, 4))

    def test_construct_from_array_with_alpha(self):
        rgb = hv.RGB(self.rgb_array)
        assert len(rgb.vdims) == 4

    def test_construct_from_tuple_with_alpha(self):
        rgb = hv.RGB(([0, 1, 2], [0, 1, 2], self.rgb_array))
        assert len(rgb.vdims) == 4

    @xr_skip
    def test_construct_from_xarray_dataset_with_alpha(self):
        xr_dataset = xr.DataArray(
            data=self.rgb_array, coords={"y": [0, 1, 2], "x": [0, 1, 2], "band": list("RGBA")}
        ).to_dataset(dim="band")
        rgb = hv.RGB(xr_dataset)
        assert str(rgb.alpha_dimension) in xr_dataset.data_vars
        assert len(rgb.vdims) == 4

    def test_construct_from_dict_with_alpha(self):
        rgb = hv.RGB({"x": [1, 2, 3], "y": [1, 2, 3], ("R", "G", "B", "A"): self.rgb_array})
        assert len(rgb.vdims) == 4

    def test_not_using_class_variables_vdims(self):
        init_vdims = hv.RGB(self.rgb_array).vdims
        cls_vdims = hv.RGB.vdims
        assert len(init_vdims) == 4
        assert len(cls_vdims) == 3
        for i, c in zip(init_vdims, cls_vdims, strict=False):
            assert i is not c
            assert i == c

    def test_nodata(self):
        N = 2
        rgb_d = np.linspace(0, 1, N * N * 3).reshape(N, N, 3)
        rgb = hv.RGB(rgb_d)
        assert sum(np.isnan(rgb["R"])) == 0
        assert sum(np.isnan(rgb["G"])) == 0
        assert sum(np.isnan(rgb["B"])) == 0

        rgb_n = rgb.redim.nodata(R=0)
        assert sum(np.isnan(rgb_n["R"])) == 1
        assert sum(np.isnan(rgb_n["G"])) == 0
        assert sum(np.isnan(rgb_n["B"])) == 0


class TestHSV:
    def setup_method(self):
        self.hsv_array = np.random.default_rng(1).integers(0, 255, (3, 3, 4))

    def test_not_using_class_variables_vdims(self):
        init_vdims = hv.HSV(self.hsv_array).vdims
        cls_vdims = hv.HSV.vdims
        assert len(init_vdims) == 4
        assert len(cls_vdims) == 3
        for i, c in zip(init_vdims, cls_vdims, strict=False):
            assert i is not c
            assert i == c


class TestQuadMesh:
    def setup_method(self):
        self.array1 = np.array([(0, 1, 2), (3, 4, 5)])

    def test_cast_image_to_quadmesh(self):
        img = hv.Image(self.array1, kdims=["a", "b"], vdims=["c"], group="A", label="B")
        qmesh = hv.QuadMesh(img)
        assert_data_equal(qmesh.dimension_values(0, False), np.array([-0.333333, 0.0, 0.333333]))
        assert_data_equal(qmesh.dimension_values(1, False), np.array([-0.25, 0.25]))
        assert_data_equal(qmesh.dimension_values(2, flat=False), self.array1[::-1])
        assert qmesh.kdims == img.kdims
        assert qmesh.vdims == img.vdims
        assert qmesh.group == img.group
        assert qmesh.label == img.label

    def test_quadmesh_to_trimesh(self):
        qmesh = hv.QuadMesh(([0, 1], [0, 1], np.array([[0, 1], [2, 3]])))
        trimesh = qmesh.trimesh()
        simplices = np.array(
            [
                [0, 1, 3, 0],
                [1, 2, 4, 2],
                [3, 4, 6, 1],
                [4, 5, 7, 3],
                [4, 3, 1, 0],
                [5, 4, 2, 2],
                [7, 6, 4, 1],
                [8, 7, 5, 3],
            ]
        )
        vertices = np.array(
            [
                (-0.5, -0.5),
                (-0.5, 0.5),
                (-0.5, 1.5),
                (0.5, -0.5),
                (0.5, 0.5),
                (0.5, 1.5),
                (1.5, -0.5),
                (1.5, 0.5),
                (1.5, 1.5),
            ]
        )
        assert_data_equal(trimesh.array(), simplices)
        assert_data_equal(trimesh.nodes.array([0, 1]), vertices)


class TestImageStack:
    def test_imagestack_3d_array_bounds(self):
        arr = np.arange(24, dtype=float).reshape(3, 4, 2)
        stack = hv.ImageStack(arr, bounds=(1, 2, 5, 8))
        assert stack.bounds.lbrt() == (1, 2, 5, 8)
        assert_data_equal(
            stack.dimension_values(0, expanded=False), np.array([1.5, 2.5, 3.5, 4.5])
        )
        assert_data_equal(stack.dimension_values(1, expanded=False), np.array([3.0, 5.0, 7.0]))
        assert_data_equal(stack.dimension_values("level_0", flat=False), arr[:, :, 0])
        assert_data_equal(stack.dimension_values("level_1", flat=False), arr[:, :, 1])

    def test_imagestack_bounds_slice_sample_and_clone(self):
        arr = np.arange(24, dtype=float).reshape(3, 4, 2)
        stack = hv.ImageStack(arr, bounds=(1, 2, 5, 8), vdims=["a", "b"])
        cloned = stack.clone()
        assert cloned.bounds.lbrt() == (1, 2, 5, 8)
        assert cloned.vdims == [hv.Dimension("a"), hv.Dimension("b")]
        sliced = stack[1.5:3.1, 2.5:6.5]
        assert sliced.bounds.lbrt() == (1.0, 2.0, 3.0, 6.0)
        assert_data_equal(sliced.dimension_values("a", flat=False), arr[:2, :2, 0])

    def test_imagestack_list_bounds(self):
        a = np.arange(12, dtype=float).reshape(3, 4)
        b = a + 10
        stack = hv.ImageStack([a, b], bounds=(0, 10, 8, 16))
        assert stack.bounds.lbrt() == (0, 10, 8, 16)
        assert_data_equal(
            stack.dimension_values(0, expanded=False), np.array([1.0, 3.0, 5.0, 7.0])
        )
        assert_data_equal(stack.dimension_values(1, expanded=False), np.array([11.0, 13.0, 15.0]))
        assert_data_equal(stack.dimension_values("level_0", flat=False), a)

    def test_imagestack_dict_bounds(self):
        a = np.arange(12, dtype=float).reshape(3, 4)
        b = a + 10
        raw = {"a": a, "b": b}
        stack = hv.ImageStack(raw, bounds=(1, 2, 5, 8))
        assert "x" not in raw
        assert "y" not in raw
        assert stack.bounds.lbrt() == (1, 2, 5, 8)
        assert stack.vdims == [hv.Dimension("a"), hv.Dimension("b")]

    def test_imagestack_dict_partial_coords_bounds(self):
        x = np.array([1.5, 2.5, 3.5, 4.5])
        a = np.arange(12, dtype=float).reshape(3, 4)
        b = a + 10
        raw = {"x": x, "a": a, "b": b}
        stack = hv.ImageStack(raw, bounds=(1, 10, 5, 16))
        assert "y" not in raw
        assert stack.bounds.lbrt() == (1, 10, 5, 16)
        assert_data_equal(stack.dimension_values(1, expanded=False), np.array([11.0, 13.0, 15.0]))

    @pytest.mark.parametrize("bounds", [2, hv.BoundingBox(radius=2)])
    def test_imagestack_scalar_and_bbox_bounds(self, bounds):
        arr = np.zeros((4, 4, 2))
        stack = hv.ImageStack(arr, bounds=bounds)
        assert stack.bounds.lbrt() == (-2, -2, 2, 2)

    def test_imagestack_datetime_bounds(self):
        xstart = np.datetime64("2015-12-31T23:59:59.723518", "us")
        xend = np.datetime64("2016-01-03T00:00:00.276482", "us")
        arr = np.zeros((4, 4, 2), dtype=np.uint32)
        stack = hv.ImageStack(arr, bounds=(xstart, 1.25, xend, 2.75), vdims=["0", "1"])
        assert stack.bounds.lbrt() == (xstart, 1.25, xend, 2.75)

    def test_imagestack_explicit_coords_bounds_mismatch(self):
        x = np.arange(4)
        y = np.arange(4) + 100
        arr = np.zeros((4, 4, 2))
        with pytest.raises(ValueError, match="Supplied Image bounds do not match"):
            hv.ImageStack((x, y, arr), bounds=(1, 101, 4, 104))
