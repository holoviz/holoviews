from __future__ import annotations

import numpy as np
import pytest

import holoviews as hv
from holoviews.testing import assert_data_equal


class LabelOnlyDimension(hv.Dimension):
    """Reject the name comparisons deprecated by hv-anndata, without depending on it."""

    __hash__ = hv.Dimension.__hash__

    def __eq__(self, other):
        if isinstance(other, hv.Dimension):
            return self.label == other.label
        if isinstance(other, str) and other == self.name:
            raise AssertionError("A dimension must not be compared to its data name")
        return self.label == other


@pytest.fixture
def dimensions():
    return [LabelOnlyDimension(("x", "X axis")), LabelOnlyDimension(("y", "Y axis"))]


@pytest.mark.parametrize("selector", ["slice", "name", "label", "dimension"])
@pytest.mark.parametrize("scalar", [False, True])
def test_image_select_custom_dimensions(dimensions, selector, scalar):
    image = hv.Image(np.arange(20).reshape(5, 4), kdims=dimensions, bounds=(0, 0, 4, 5))
    x, y = (2.5, 1.5) if scalar else (slice(2, 4), slice(1, 3))
    if selector == "slice":
        result = image[x, y]
    else:
        keys = {
            "name": [dim.name for dim in dimensions],
            "label": [dim.label for dim in dimensions],
            "dimension": dimensions,
        }[selector]
        result = image.select(dict(zip(keys, (x, y), strict=True)))
    if scalar:
        assert result == 14
    else:
        assert_data_equal(result.data, np.array([[10, 11], [14, 15]]))
        assert result.bounds.lbrt() == (2, 1, 4, 3)
        assert result.kdims == dimensions


@pytest.mark.parametrize("selector", ["slice", "keyword", "name", "label", "dimension", "index"])
@pytest.mark.parametrize("scalar", [False, True])
def test_dataset_select_custom_dimensions(dimensions, selector, scalar):
    dimension = dimensions[0]
    dataset = hv.Dataset(
        {"x": np.arange(4), "z": np.arange(4) * 10},
        kdims=[dimension],
        vdims=["z"],
        datatype=["dataframe"],
    )
    selection = 2 if scalar else slice(1, 3)
    if selector == "slice":
        result = dataset[selection]
    elif selector == "keyword":
        result = dataset.select(x=selection)
    else:
        key = {
            "name": dimension.name,
            "label": dimension.label,
            "dimension": dimension,
            "index": 0,
        }[selector]
        result = dataset.select({key: selection})
    if scalar:
        assert result == 20
    else:
        assert_data_equal(result.dimension_values("x"), np.array([1, 2]))
        assert_data_equal(result.dimension_values("z"), np.array([10, 20]))


def test_dataset_select_custom_dimensions_mask(dimensions):
    dataset = hv.Dataset(
        {"x": np.arange(4), "z": np.arange(4) * 10},
        kdims=dimensions[:1],
        vdims=["z"],
        datatype=["dataframe"],
    )
    result = dataset.select(selection_mask=np.array([False, True, True, False]))
    assert_data_equal(result.dimension_values("x"), np.array([1, 2]))


@pytest.mark.parametrize("element", [hv.Dataset, hv.Image])
def test_select_unknown_dimension(element):
    obj = element(np.arange(20).reshape(5, 4))
    result = obj.select(unknown=(1, 3))
    assert_data_equal(result.data, obj.data)
