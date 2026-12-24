from __future__ import annotations

import time
import uuid
from collections import deque

import numpy as np
import param
import pytest

import holoviews as hv
from holoviews.operation import histogram
from holoviews.plotting.util import initialize_dynamic
from holoviews.streams import (
    _LOCAL_REFS,
    Buffer,
    LinkedStream,
    ParamRefs,
    Params,
    PointerX,
    PointerXY,
    PointerY,
    RangeX,
    Stream,
    pointer_types,
)
from holoviews.testing import assert_element_equal
from holoviews.util import Dynamic

from ..utils import LoggingComparison
from .test_dimensioned import CustomBackendTestCase, ExampleElement

XY = Stream.define("XY", x=0, y=0)
X = Stream.define("X", x=0)
Y = Stream.define("Y", y=0)

frequencies = np.linspace(0.5, 2.0, 5)
phases = np.linspace(0, np.pi * 2, 5)
x, y = np.mgrid[-5:6, -5:6] * 0.1


def sine_array(phase, freq):
    return np.sin(phase + (freq * x**2 + freq * y**2))


class ExampleParameterized(param.Parameterized):
    example = param.Number(default=1)


class TestDynamicMapConstructor:
    def test_simple_constructor_kdims(self):
        hv.DynamicMap(lambda x: x, kdims=["test"])

    def test_simple_constructor_invalid_no_kdims(self):
        regexp = (
            "Callable '<lambda>' accepts more positional arguments than there are "
            "kdims and stream parameters"
        )
        with pytest.raises(KeyError, match=regexp):
            hv.DynamicMap(lambda x: x)

    def test_simple_constructor_invalid(self):
        regexp = (
            r"Callback '<lambda>' signature over \['x'\] does not accommodate "
            r"required kdims \['x', 'y'\]"
        )
        with pytest.raises(KeyError, match=regexp):
            hv.DynamicMap(lambda x: x, kdims=["x", "y"])

    def test_simple_constructor_streams(self):
        hv.DynamicMap(lambda x: x, streams=[PointerX()])

    def test_simple_constructor_streams_dict(self):
        pointerx = PointerX()
        hv.DynamicMap(lambda x: x, streams=dict(x=pointerx.param.x))

    def test_simple_constructor_streams_dict_panel_widget(self):
        import panel as pn

        hv.DynamicMap(lambda x: x, streams=dict(x=pn.widgets.FloatSlider()))

    def test_simple_constructor_streams_dict_parameter(self):
        test = ExampleParameterized()
        hv.DynamicMap(lambda x: x, streams=dict(x=test.param.example))

    def test_simple_constructor_streams_dict_class_parameter(self):
        hv.DynamicMap(lambda x: x, streams=dict(x=ExampleParameterized.param.example))

    def test_simple_constructor_streams_dict_invalid(self):
        regexp = "Cannot handle 'x' value 3 in streams dictionary"
        with pytest.raises(TypeError, match=regexp):
            hv.DynamicMap(lambda x: x, streams=dict(x=3))

    def test_simple_constructor_streams_invalid_uninstantiated(self):
        regexp = "The supplied streams list contains objects that are not Stream instances:(.+?)"
        with pytest.raises(TypeError, match=regexp):
            hv.DynamicMap(lambda x: x, streams=[PointerX])

    def test_simple_constructor_streams_invalid_type(self):
        regexp = "The supplied streams list contains objects that are not Stream instances:(.+?)"
        with pytest.raises(TypeError, match=regexp):
            hv.DynamicMap(lambda x: x, streams=[3])

    def test_simple_constructor_streams_invalid_mismatch(self):
        regexp = "Callable '<lambda>' missing keywords to accept stream parameters: y"
        with pytest.raises(KeyError, match=regexp):
            hv.DynamicMap(lambda x: x, streams=[PointerXY()])

    def test_simple_constructor_positional_stream_args(self):
        hv.DynamicMap(lambda v: v, streams=[PointerXY()], positional_stream_args=True)

    def test_simple_constructor_streams_invalid_mismatch_named(self):

        def foo(x):
            return x

        regexp = "Callable 'foo' missing keywords to accept stream parameters: y"
        with pytest.raises(KeyError, match=regexp):
            hv.DynamicMap(foo, streams=[PointerXY()])


class TestDynamicMapPositionalStreamArgs:
    def test_positional_stream_args_without_streams(self):
        fn = lambda i: hv.Curve([i, i])
        dmap = hv.DynamicMap(fn, kdims=["i"], positional_stream_args=True)
        assert_element_equal(dmap[0], hv.Curve([0, 0]))

    def test_positional_stream_args_with_only_stream(self):
        fn = lambda s: hv.Curve([s["x"], s["y"]])
        xy_stream = XY(x=1, y=2)
        dmap = hv.DynamicMap(fn, streams=[xy_stream], positional_stream_args=True)
        assert_element_equal(dmap[()], hv.Curve([1, 2]))

        # Update stream values
        xy_stream.event(x=5, y=7)
        assert_element_equal(dmap[()], hv.Curve([5, 7]))

    def test_positional_stream_args_with_single_kdim_and_stream(self):
        fn = lambda i, s: hv.Points([i, i]) + hv.Curve([s["x"], s["y"]])
        xy_stream = XY(x=1, y=2)
        dmap = hv.DynamicMap(fn, kdims=["i"], streams=[xy_stream], positional_stream_args=True)
        assert_element_equal(dmap[6], hv.Points([6, 6]) + hv.Curve([1, 2]))

        # Update stream values
        xy_stream.event(x=5, y=7)
        assert_element_equal(dmap[3], hv.Points([3, 3]) + hv.Curve([5, 7]))

    def test_positional_stream_args_with_multiple_kdims_and_stream(self):
        fn = lambda i, j, s1, s2: hv.Points([i, j]) + hv.Curve([s1["x"], s2["y"]])
        x_stream = X(x=2)
        y_stream = Y(y=3)

        dmap = hv.DynamicMap(
            fn, kdims=["i", "j"], streams=[x_stream, y_stream], positional_stream_args=True
        )
        assert_element_equal(dmap[0, 1], hv.Points([0, 1]) + hv.Curve([2, 3]))

        # Update stream values
        x_stream.event(x=5)
        y_stream.event(y=6)
        assert_element_equal(dmap[3, 4], hv.Points([3, 4]) + hv.Curve([5, 6]))

    def test_initialize_with_overlapping_stream_params(self):
        fn = lambda xy0, xy1: hv.Points([xy0["x"], xy0["y"]]) + hv.Curve([xy1["x"], xy1["y"]])
        xy_stream0 = XY(x=1, y=2)
        xy_stream1 = XY(x=3, y=4)
        dmap = hv.DynamicMap(fn, streams=[xy_stream0, xy_stream1], positional_stream_args=True)
        assert_element_equal(dmap[()], hv.Points([1, 2]) + hv.Curve([3, 4]))


class TestDynamicMapMethods:
    def test_deep_relabel_label(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"]).relabel(label="Test")
        assert dmap[0].label == "Test"

    def test_deep_relabel_group(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"]).relabel(group="Test")
        assert dmap[0].group == "Test"

    def test_redim_dimension_name(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"]).redim(i="New")
        assert dmap.kdims[0].name == "New"

    def test_redim_dimension_range_aux(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"]).redim.range(i=(0, 1))
        assert dmap.kdims[0].range == (0, 1)

    def test_redim_dimension_values_cache_reset_1D(self):
        # Setting the values should drop mismatching keys from the cache
        fn = lambda i: hv.Curve([i, i])
        dmap = hv.DynamicMap(fn, kdims=["i"])[{0, 1, 2, 3, 4, 5}]
        assert dmap.keys() == [0, 1, 2, 3, 4, 5]
        redimmed = dmap.redim.values(i=[2, 3, 5, 6, 8])
        assert redimmed.keys() == [2, 3, 5]

    def test_redim_dimension_values_cache_reset_2D_single(self):
        # Setting the values should drop mismatching keys from the cache
        fn = lambda i, j: hv.Curve([i, j])
        keys = [(0, 1), (1, 0), (2, 2), (2, 5), (3, 3)]
        dmap = hv.DynamicMap(fn, kdims=["i", "j"])[keys]
        assert dmap.keys() == keys
        redimmed = dmap.redim.values(i=[2, 10, 50])
        assert redimmed.keys() == [(2, 2), (2, 5)]

    def test_redim_dimension_values_cache_reset_2D_multi(self):
        # Setting the values should drop mismatching keys from the cache
        fn = lambda i, j: hv.Curve([i, j])
        keys = [(0, 1), (1, 0), (2, 2), (2, 5), (3, 3)]
        dmap = hv.DynamicMap(fn, kdims=["i", "j"])[keys]
        assert dmap.keys() == keys
        redimmed = dmap.redim.values(i=[2, 10, 50], j=[5, 50, 100])
        assert redimmed.keys() == [(2, 5)]

    def test_redim_dimension_unit_aux(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"]).redim.unit(i="m/s")
        assert dmap.kdims[0].unit == "m/s"

    def test_redim_dimension_type_aux(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"]).redim.type(i=int)
        assert dmap.kdims[0].type is int

    def test_deep_redim_dimension_name(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"]).redim(x="X")
        assert dmap[0].kdims[0].name == "X"

    def test_deep_redim_dimension_name_with_spec(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"]).redim(hv.Image, x="X")
        assert dmap[0].kdims[0].name == "X"

    def test_deep_getitem_bounded_kdims(self):
        fn = lambda i: hv.Curve(np.arange(i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        assert_element_equal(dmap[:, 5:10][10], fn(10)[5:10])

    def test_deep_getitem_bounded_kdims_and_vdims(self):
        fn = lambda i: hv.Curve(np.arange(i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        assert_element_equal(dmap[:, 5:10, 0:5][10], fn(10)[5:10, 0:5])

    def test_deep_getitem_cross_product_and_slice(self):
        fn = lambda i: hv.Curve(np.arange(i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        assert_element_equal(
            dmap[[10, 11, 12], 5:10], dmap.clone([(i, fn(i)[5:10]) for i in range(10, 13)])
        )

    def test_deep_getitem_index_and_slice(self):
        fn = lambda i: hv.Curve(np.arange(i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        assert_element_equal(dmap[10, 5:10], fn(10)[5:10])

    def test_deep_getitem_cache_sliced(self):
        fn = lambda i: hv.Curve(np.arange(i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        dmap[10]  # Add item to cache
        assert_element_equal(dmap[:, 5:10][10], fn(10)[5:10])

    def test_deep_select_slice_kdim(self):
        fn = lambda i: hv.Curve(np.arange(i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        assert_element_equal(dmap.select(x=(5, 10))[10], fn(10)[5:10])

    def test_deep_select_slice_kdim_and_vdims(self):
        fn = lambda i: hv.Curve(np.arange(i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        assert_element_equal(dmap.select(x=(5, 10), y=(0, 5))[10], fn(10)[5:10, 0:5])

    def test_deep_select_slice_kdim_no_match(self):
        fn = lambda i: hv.Curve(np.arange(i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        assert_element_equal(dmap.select(hv.DynamicMap, x=(5, 10))[10], fn(10))

    def test_deep_apply_element_function(self):
        fn = lambda i: hv.Curve(np.arange(i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        mapped = dmap.apply(lambda x: x.clone(x.data * 2))
        curve = fn(10)
        assert_element_equal(mapped[10], curve.clone(curve.data * 2))

    def test_deep_apply_element_param_function(self):
        fn = lambda i: hv.Curve(np.arange(i))

        class Test(param.Parameterized):
            a = param.Integer(default=1)

        test = Test()

        @param.depends(test.param.a)
        def op(obj, a):
            return obj.clone(obj.data * 2)

        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        mapped = dmap.apply(op)
        test.a = 2
        curve = fn(10)
        assert_element_equal(mapped[10], curve.clone(curve.data * 2))

    def test_deep_apply_element_function_with_kwarg(self):
        fn = lambda i: hv.Curve(np.arange(i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        mapped = dmap.apply(lambda x, label: x.relabel(label), label="New label")
        assert_element_equal(mapped[10], fn(10).relabel("New label"))

    def test_deep_map_apply_element_function_with_stream_kwarg(self):
        stream = Stream.define("Test", label="New label")()
        fn = lambda i: hv.Curve(np.arange(i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        mapped = dmap.apply(lambda x, label: x.relabel(label), streams=[stream])
        assert_element_equal(mapped[10], fn(10).relabel("New label"))

    def test_deep_map_apply_parameterized_method_with_stream_kwarg(self):
        class Test(param.Parameterized):
            label = param.String(default="label")

            @param.depends("label")
            def value(self):
                return self.label.title()

        test = Test()
        fn = lambda i: hv.Curve(np.arange(i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        mapped = dmap.apply(lambda x, label: x.relabel(label), label=test.value)
        curve = fn(10)
        assert_element_equal(mapped[10], curve.relabel("Label"))
        test.label = "new label"
        assert_element_equal(mapped[10], curve.relabel("New Label"))

    def test_deep_apply_parameterized_method_with_dependency(self):
        class Test(param.Parameterized):
            label = param.String(default="label")

            @param.depends("label")
            def relabel(self, obj):
                return obj.relabel(self.label.title())

        test = Test()
        fn = lambda i: hv.Curve(np.arange(i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        mapped = dmap.apply(test.relabel)
        curve = fn(10)
        assert_element_equal(mapped[10], curve.relabel("Label"))
        test.label = "new label"
        assert_element_equal(mapped[10], curve.relabel("New Label"))

    def test_deep_apply_parameterized_method_with_dependency_and_static_kwarg(self):
        class Test(param.Parameterized):
            label = param.String(default="label")

            @param.depends("label")
            def relabel(self, obj, group):
                return obj.relabel(self.label.title(), group)

        test = Test()
        fn = lambda i: hv.Curve(np.arange(i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        mapped = dmap.apply(test.relabel, group="Group")
        curve = fn(10)
        assert_element_equal(mapped[10], curve.relabel("Label", "Group"))
        test.label = "new label"
        assert_element_equal(mapped[10], curve.relabel("New Label", "Group"))

    def test_deep_map_transform_element_type(self):
        fn = lambda i: hv.Curve(np.arange(i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        dmap[10]
        mapped = dmap.map(hv.Scatter, hv.Curve)
        area = mapped[11]
        assert_element_equal(area, hv.Scatter(fn(11)))

    def test_deep_apply_transform_element_type(self):
        fn = lambda i: hv.Curve(np.arange(i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        dmap[10]
        mapped = dmap.apply(hv.Scatter)
        area = mapped[11]
        assert_element_equal(area, hv.Scatter(fn(11)))

    def test_deep_map_apply_dmap_function(self):
        fn = lambda i: hv.Curve(np.arange(i))
        dmap1 = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        dmap2 = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        mapped = (dmap1 + dmap2).map(lambda x: x[10], hv.DynamicMap)
        assert_element_equal(
            mapped, hv.Layout([("DynamicMap.I", fn(10)), ("DynamicMap.II", fn(10))])
        )

    def test_deep_map_apply_dmap_function_no_clone(self):
        fn = lambda i: hv.Curve(np.arange(i))
        dmap1 = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        dmap2 = hv.DynamicMap(fn, kdims=[hv.Dimension("Test", range=(10, 20))])
        layout = dmap1 + dmap2
        mapped = layout.map(lambda x: x[10], hv.DynamicMap, clone=False)
        assert mapped is layout

    def test_dynamic_reindex_reorder(self):
        history = deque(maxlen=10)

        def history_callback(x, y):
            history.append((x, y))
            return hv.Points(list(history))

        dmap = hv.DynamicMap(history_callback, kdims=["x", "y"])
        reindexed = dmap.reindex(["y", "x"])
        points = reindexed[2, 1]
        assert_element_equal(points, hv.Points([(1, 2)]))

    def test_dynamic_reindex_drop_raises_exception(self):
        history = deque(maxlen=10)

        def history_callback(x, y):
            history.append((x, y))
            return hv.Points(list(history))

        dmap = hv.DynamicMap(history_callback, kdims=["x", "y"])
        exception = (
            "DynamicMap does not allow dropping dimensions, "
            "reindex may only be used to reorder dimensions."
        )
        with pytest.raises(ValueError, match=exception):
            dmap.reindex(["x"])

    def test_dynamic_groupby_kdims_and_streams(self):
        def plot_function(mydim, data):
            return hv.Scatter(data[data[:, 2] == mydim])

        buff = Buffer(data=np.empty((0, 3)))
        dmap = hv.DynamicMap(plot_function, streams=[buff], kdims="mydim").redim.values(
            mydim=[0, 1, 2]
        )
        ndlayout = dmap.groupby("mydim", container_type=hv.NdLayout)
        assert isinstance(ndlayout[0], hv.DynamicMap)
        data = np.array([(0, 0, 0), (1, 1, 1), (2, 2, 2)])
        buff.send(data)
        assert ndlayout[0].callback.inputs[0] is dmap
        assert ndlayout[1].callback.inputs[0] is dmap
        assert ndlayout[2].callback.inputs[0] is dmap
        assert_element_equal(ndlayout[0][()], hv.Scatter([(0, 0)]))
        assert_element_equal(ndlayout[1][()], hv.Scatter([(1, 1)]))
        assert_element_equal(ndlayout[2][()], hv.Scatter([(2, 2)]))

    def test_dynamic_split_overlays_on_ndoverlay(self):
        dmap = hv.DynamicMap(lambda: hv.NdOverlay({i: hv.Points([i]) for i in range(3)}))
        initialize_dynamic(dmap)
        keys, dmaps = dmap._split_overlays()
        assert keys == [(0,), (1,), (2,)]
        assert_element_equal(dmaps[0][()], hv.Points([0]))
        assert_element_equal(dmaps[1][()], hv.Points([1]))
        assert_element_equal(dmaps[2][()], hv.Points([2]))

    def test_dynamic_split_overlays_on_overlay(self):
        dmap1 = hv.DynamicMap(lambda: hv.Points([]))
        dmap2 = hv.DynamicMap(lambda: hv.Curve([]))
        dmap = dmap1 * dmap2
        initialize_dynamic(dmap)
        keys, dmaps = dmap._split_overlays()
        assert keys == [("Points", "I"), ("Curve", "I")]
        assert_element_equal(dmaps[0][()], hv.Points([]))
        assert_element_equal(dmaps[1][()], hv.Curve([]))

    def test_dynamic_split_overlays_on_varying_order_overlay(self):
        def cb(i):
            if i % 2 == 0:
                return hv.Curve([]) * hv.Points([])
            else:
                return hv.Points([]) * hv.Curve([])

        dmap = hv.DynamicMap(cb, kdims="i").redim.range(i=(0, 4))
        initialize_dynamic(dmap)
        keys, dmaps = dmap._split_overlays()
        assert keys == [("Curve", "I"), ("Points", "I")]
        assert_element_equal(dmaps[0][0], hv.Curve([]))
        assert_element_equal(dmaps[0][1], hv.Curve([]))
        assert_element_equal(dmaps[1][0], hv.Points([]))
        assert_element_equal(dmaps[1][1], hv.Points([]))

    def test_dynamic_split_overlays_on_missing_item_in_overlay(self):
        def cb(i):
            if i % 2 == 0:
                return hv.Curve([]) * hv.Points([])
            else:
                return hv.Scatter([]) * hv.Curve([])

        dmap = hv.DynamicMap(cb, kdims="i").redim.range(i=(0, 4))
        initialize_dynamic(dmap)
        keys, dmaps = dmap._split_overlays()
        assert keys == [("Curve", "I"), ("Points", "I")]
        assert_element_equal(dmaps[0][0], hv.Curve([]))
        assert_element_equal(dmaps[0][1], hv.Curve([]))
        assert_element_equal(dmaps[1][0], hv.Points([]))
        with pytest.raises(KeyError):
            dmaps[1][1]

    @pytest.mark.parametrize(
        ("kdims", "keys"),
        [
            ([hv.Dimension("x", values=[1, 2]), "y"], {(1, 0.5)}),
            ([hv.Dimension("x", values=["1", "2"]), "y"], {("1", 0.5)}),
            ([hv.Dimension("x", range=(1, 5)), "y"], {(1, 0.5)}),
            (
                [hv.Dimension("x", values=[1, 2]), hv.Dimension("y", values=[3, 4])],
                {(1, 3), (2, 4)},
            ),
        ],
        ids=["int_values", "str_values", "no_values", "multi_key"],
    )
    def test_explicit_tuple_set_slicing(self, kdims, keys):
        call_count = 0

        def callback(x, y):
            nonlocal call_count
            call_count += 1
            return hv.Curve([x, y])

        dmap = hv.DynamicMap(callback, kdims=kdims)
        assert call_count == 0
        result = dmap[keys]
        assert len(result) == len(keys)
        for key in keys:
            assert key in result.data

        assert call_count == len(keys)

        # Check we hit cache
        result = dmap[keys]
        assert call_count == len(keys)


class DynamicMapOptionsTests(CustomBackendTestCase):
    def test_dynamic_options(self):
        dmap = hv.DynamicMap(lambda X: ExampleElement(None), kdims=["X"]).redim.range(X=(0, 10))
        dmap = dmap.options(plot_opt1="red")
        opts = hv.Store.lookup_options("backend_1", dmap[0], "plot")
        assert opts.options == {"plot_opt1": "red"}

    def test_dynamic_options_no_clone(self):
        dmap = hv.DynamicMap(lambda X: ExampleElement(None), kdims=["X"]).redim.range(X=(0, 10))
        dmap.options(plot_opt1="red", clone=False)
        opts = hv.Store.lookup_options("backend_1", dmap[0], "plot")
        assert opts.options == {"plot_opt1": "red"}

    def test_dynamic_opts_link_inputs(self):
        stream = LinkedStream()
        inputs = [hv.DynamicMap(lambda: None, streams=[stream])]
        dmap = hv.DynamicMap(
            hv.Callable(lambda X: ExampleElement(None), inputs=inputs), kdims=["X"]
        ).redim.range(X=(0, 10))
        styled_dmap = dmap.options(plot_opt1="red", clone=False)
        opts = hv.Store.lookup_options("backend_1", dmap[0], "plot")
        assert opts.options == {"plot_opt1": "red"}
        assert styled_dmap is dmap
        assert dmap.callback.link_inputs
        unstyled_dmap = dmap.callback.inputs[0].callback.inputs[0]
        opts = hv.Store.lookup_options("backend_1", unstyled_dmap[0], "plot")
        assert opts.options == {}
        original_dmap = unstyled_dmap.callback.inputs[0]
        assert stream is original_dmap.streams[0]


class TestDynamicMapUnboundedProperty:
    def test_callable_bounded_init(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("dim", range=(0, 10))])
        assert dmap.unbounded == []

    def test_callable_bounded_clone(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("dim", range=(0, 10))])
        assert_element_equal(dmap, dmap.clone())
        assert dmap.unbounded == []

    def test_sampled_unbounded_init(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"])
        assert dmap.unbounded == ["i"]

    def test_sampled_unbounded_resample(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"])
        assert dmap[{0, 1, 2}].keys() == [0, 1, 2]
        assert dmap.unbounded == ["i"]

    def test_mixed_kdim_streams_unbounded(self):
        dmap = hv.DynamicMap(lambda x, y, z: x + y, kdims=["z"], streams=[XY()])
        assert dmap.unbounded == ["z"]

    def test_mixed_kdim_streams_bounded_redim(self):
        dmap = hv.DynamicMap(lambda x, y, z: x + y, kdims=["z"], streams=[XY()])
        assert dmap.redim.range(z=(-0.5, 0.5)).unbounded == []


class TestDynamicMapCurrentKeyProperty:
    def test_current_key_None_on_init(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("dim", range=(0, 10))])
        assert dmap.current_key is None

    def test_current_key_one_dimension(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=[hv.Dimension("dim", range=(0, 10))])
        dmap[0]
        assert dmap.current_key == 0
        dmap[1]
        assert dmap.current_key == 1
        dmap[0]
        assert dmap.current_key == 0
        assert dmap.current_key != dmap.last_key

    def test_current_key_multiple_dimensions(self):
        fn = lambda i, j: hv.Curve([i, j])
        dmap = hv.DynamicMap(
            fn, kdims=[hv.Dimension("i", range=(0, 5)), hv.Dimension("j", range=(0, 5))]
        )
        dmap[0, 2]
        assert dmap.current_key == (0, 2)
        dmap[5, 5]
        assert dmap.current_key == (5, 5)
        dmap[0, 2]
        assert dmap.current_key == (0, 2)
        assert dmap.current_key != dmap.last_key


class TestDynamicTransferStreams:
    def setup_method(self):
        self.dimstream = PointerX(x=0)
        self.stream = PointerY(y=0)
        self.dmap = hv.DynamicMap(
            lambda x, y, z: hv.Curve([x, y, z]),
            kdims=["x", "z"],
            streams=[self.stream, self.dimstream],
        )

    def test_dynamic_redim_inherits_streams(self):
        redimmed = self.dmap.redim.range(z=(0, 5))
        assert redimmed.streams == self.dmap.streams

    def test_dynamic_relabel_inherits_streams(self):
        relabelled = self.dmap.relabel(label="Test")
        assert relabelled.streams == self.dmap.streams

    def test_dynamic_map_inherits_streams(self):
        mapped = self.dmap.map(lambda x: x, hv.Curve)
        assert mapped.streams == self.dmap.streams

    def test_dynamic_select_inherits_streams(self):
        selected = self.dmap.select(hv.Curve, x=(0, 5))
        assert selected.streams == self.dmap.streams

    def test_dynamic_hist_inherits_streams(self):
        hist = self.dmap.hist(adjoin=False)
        assert hist.streams == self.dmap.streams

    def test_dynamic_mul_inherits_dim_streams(self):
        hist = self.dmap * self.dmap
        assert hist.streams == self.dmap.streams[1:]

    def test_dynamic_util_inherits_dim_streams(self):
        hist = Dynamic(self.dmap)
        assert hist.streams == self.dmap.streams[1:]

    def test_dynamic_util_parameterized_method(self):
        class Test(param.Parameterized):
            label = param.String(default="test")

            @param.depends("label")
            def apply_label(self, obj):
                return obj.relabel(self.label)

        test = Test()
        dmap = Dynamic(self.dmap, operation=test.apply_label)
        test.label = "custom label"
        assert dmap[(0, 3)].label == "custom label"

    def test_dynamic_util_inherits_dim_streams_clash(self):
        exception = (
            r"The supplied stream objects PointerX\(x=None\) and "
            r"PointerX\(x=0\) clash on the following parameters: \['x'\]"
        )
        with pytest.raises(Exception, match=exception):
            Dynamic(self.dmap, streams=[PointerX])

    def test_dynamic_util_inherits_dim_streams_clash_dict(self):
        exception = (
            r"The supplied stream objects PointerX\(x=None\) and "
            r"PointerX\(x=0\) clash on the following parameters: \['x'\]"
        )
        with pytest.raises(Exception, match=exception):
            Dynamic(self.dmap, streams=dict(x=PointerX.param.x))


class DynamicTestOperation:
    def test_dynamic_operation(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"])
        dmap_with_fn = Dynamic(dmap, operation=lambda x: x.clone(x.data * 2))
        assert_element_equal(dmap_with_fn[5], hv.Image(sine_array(0, 5) * 2))

    def test_dynamic_operation_on_hmap(self):
        hmap = hv.HoloMap({i: hv.Image(sine_array(0, i)) for i in range(10)})
        dmap = Dynamic(hmap, operation=lambda x: x)
        assert dmap.kdims[0].name == hmap.kdims[0].name
        assert dmap.kdims[0].values == hmap.keys()

    def test_dynamic_operation_link_inputs_not_transferred_on_clone(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"])
        dmap_with_fn = Dynamic(dmap, link_inputs=False, operation=lambda x: x.clone(x.data * 2))
        assert dmap_with_fn.clone().callback.link_inputs

    def test_dynamic_operation_on_element(self):
        img = hv.Image(sine_array(0, 5))
        posxy = PointerXY(x=2, y=1)
        dmap_with_fn = Dynamic(
            img, operation=lambda obj, x, y: obj.clone(obj.data * x + y), streams=[posxy]
        )
        element = dmap_with_fn[()]
        assert_element_equal(element, hv.Image(sine_array(0, 5) * 2 + 1))
        assert dmap_with_fn.streams == [posxy]

    def test_dynamic_operation_on_element_dict(self):
        img = hv.Image(sine_array(0, 5))
        posxy = PointerXY(x=3, y=1)
        dmap_with_fn = Dynamic(
            img,
            operation=lambda obj, x, y: obj.clone(obj.data * x + y),
            streams=dict(x=posxy.param.x, y=posxy.param.y),
        )
        element = dmap_with_fn[()]
        assert_element_equal(element, hv.Image(sine_array(0, 5) * 3 + 1))

    def test_dynamic_operation_with_kwargs(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"])

        def fn(x, multiplier=2):
            return x.clone(x.data * multiplier)

        dmap_with_fn = Dynamic(dmap, operation=fn, kwargs=dict(multiplier=3))
        assert_element_equal(dmap_with_fn[5], hv.Image(sine_array(0, 5) * 3))

    def test_dynamic_operation_init_renamed_stream_params(self):
        img = hv.Image(sine_array(0, 5))
        stream = RangeX(rename={"x_range": "bin_range"})
        histogram(img, bin_range=(0, 1), streams=[stream], dynamic=True)
        assert stream.x_range == (0, 1)

    def test_dynamic_operation_init_stream_params(self):
        img = hv.Image(sine_array(0, 5))
        stream = Stream.define("TestStream", bin_range=None)()
        histogram(img, bin_range=(0, 1), streams=[stream], dynamic=True)
        assert stream.bin_range == (0, 1)


class DynamicTestOverlay:
    def test_dynamic_element_overlay(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"])
        dynamic_overlay = dmap * hv.Image(sine_array(0, 10))
        overlaid = hv.Image(sine_array(0, 5)) * hv.Image(sine_array(0, 10))
        assert_element_equal(dynamic_overlay[5], overlaid)

    def test_dynamic_element_underlay(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"])
        dynamic_overlay = hv.Image(sine_array(0, 10)) * dmap
        overlaid = hv.Image(sine_array(0, 10)) * hv.Image(sine_array(0, 5))
        assert_element_equal(dynamic_overlay[5], overlaid)

    def test_dynamic_dynamicmap_overlay(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"])
        fn2 = lambda i: hv.Image(sine_array(0, i * 2))
        dmap2 = hv.DynamicMap(fn2, kdims=["i"])
        dynamic_overlay = dmap * dmap2
        overlaid = hv.Image(sine_array(0, 5)) * hv.Image(sine_array(0, 10))
        assert_element_equal(dynamic_overlay[5], overlaid)

    def test_dynamic_holomap_overlay(self):
        fn = lambda i: hv.Image(sine_array(0, i))
        dmap = hv.DynamicMap(fn, kdims=["i"])
        hmap = hv.HoloMap({i: hv.Image(sine_array(0, i * 2)) for i in range(10)}, kdims=["i"])
        dynamic_overlay = dmap * hmap
        overlaid = hv.Image(sine_array(0, 5)) * hv.Image(sine_array(0, 10))
        assert_element_equal(dynamic_overlay[5], overlaid)

    def test_dynamic_overlay_memoization(self, rng):
        """Tests that Callable memoizes unchanged callbacks"""

        def fn(x, y):
            return hv.Scatter([(x, y)])

        dmap = hv.DynamicMap(fn, kdims=[], streams=[PointerXY()])

        counter = [0]

        def fn2(x, y):
            counter[0] += 1
            return hv.Image(rng.random((10, 10)))

        dmap2 = hv.DynamicMap(fn2, kdims=[], streams=[PointerXY()])

        overlaid = dmap * dmap2
        overlay = overlaid[()]
        assert_element_equal(overlay.Scatter.I, fn(None, None))

        dmap.event(x=1, y=2)
        overlay = overlaid[()]
        # Ensure dmap return value was updated
        assert_element_equal(overlay.Scatter.I, fn(1, 2))
        # Ensure dmap2 callback was called only once
        assert counter[0] == 1

    def test_dynamic_event_renaming_valid(self):

        def fn(x1, y1):
            return hv.Scatter([(x1, y1)])

        xy = PointerXY(rename={"x": "x1", "y": "y1"})
        dmap = hv.DynamicMap(fn, kdims=[], streams=[xy])
        dmap.event(x1=1, y1=2)

    def test_dynamic_event_renaming_invalid(self):
        def fn(x1, y1):
            return hv.Scatter([(x1, y1)])

        xy = PointerXY(rename={"x": "x1", "y": "y1"})
        dmap = hv.DynamicMap(fn, kdims=[], streams=[xy])

        regexp = "(.+?)do not correspond to stream parameters"
        with pytest.raises(KeyError, match=regexp):
            dmap.event(x=1, y=2)


class TestDynamicCallableMemoize:
    def test_dynamic_keydim_not_memoize(self):
        dmap = hv.DynamicMap(lambda x: hv.Curve([(0, x)]), kdims=["x"])
        assert_element_equal(dmap[0], hv.Curve([(0, 0)]))
        assert_element_equal(dmap[1], hv.Curve([(0, 1)]))

    def test_dynamic_keydim_memoize(self):
        dmap = hv.DynamicMap(lambda x: hv.Curve([(0, x)]), kdims=["x"])
        assert dmap[0] is dmap[0]

    def test_dynamic_keydim_memoize_disable(self):
        dmap = hv.DynamicMap(hv.Callable(lambda x: hv.Curve([(0, x)]), memoize=False), kdims=["x"])
        first = dmap[0]
        del dmap.data[(0,)]
        second = dmap[0]
        assert first is not second

    def test_dynamic_callable_memoize(self):
        # Always memoized only one of each held
        history = deque(maxlen=10)

        def history_callback(x):
            history.append(x)
            return hv.Curve(list(history))

        x = PointerX()
        dmap = hv.DynamicMap(history_callback, kdims=[], streams=[x])

        # Add stream subscriber mocking plot
        x.add_subscriber(lambda **kwargs: dmap[()])

        x.event(x=1)
        x.event(x=1)
        assert_element_equal(dmap[()], hv.Curve([1]))

        x.event(x=2)
        x.event(x=2)
        assert_element_equal(dmap[()], hv.Curve([1, 2]))

    def test_dynamic_callable_disable_callable_memoize(self):
        # Disabling Callable.memoize means no memoization is applied,
        # every access to DynamicMap calls callback and adds sample
        history = deque(maxlen=10)

        def history_callback(x):
            history.append(x)
            return hv.Curve(list(history))

        x = PointerX()
        callable_obj = hv.Callable(history_callback, memoize=False)
        dmap = hv.DynamicMap(callable_obj, kdims=[], streams=[x])

        # Add stream subscriber mocking plot
        x.add_subscriber(lambda **kwargs: dmap[()])

        x.event(x=1)
        x.event(x=1)
        assert_element_equal(dmap[()], hv.Curve([1, 1, 1]))

        x.event(x=2)
        x.event(x=2)
        assert_element_equal(dmap[()], hv.Curve([1, 1, 1, 2, 2, 2]))


def test_dynamic_rx():
    freq = param.rx(1)
    rx_curve = param.rx(sine_array)(0, freq).rx.pipe(hv.Curve)
    dmap = hv.DynamicMap(rx_curve)
    assert len(dmap.streams) == 1
    pstream = dmap.streams[0]
    assert isinstance(pstream, Params)
    assert not pstream.linked
    assert_element_equal(dmap[()], hv.Curve(sine_array(0, 1)))
    freq.rx.value = 2
    assert_element_equal(dmap[()], hv.Curve(sine_array(0, 2)))


local_refs = pytest.mark.skipif(
    not _LOCAL_REFS, reason="param does not support local rx dependencies"
)

requires_redefine = pytest.mark.skipif(
    not hasattr(param.rx(None).rx, "redefine"), reason="param does not support rx.redefine"
)


@local_refs
def test_dynamic_rx_over_linked_stream_stays_linked():
    pointer = PointerX(x=1)
    expr = param.rx(lambda x: hv.Curve([x, x]))(pointer.param.x)
    dmap = hv.DynamicMap(expr)
    (stream,) = dmap.streams
    assert stream.linked
    assert pointer.source is dmap
    assert_element_equal(dmap[()], hv.Curve([1, 1]))
    pointer.event(x=3)
    assert_element_equal(dmap[()], hv.Curve([3, 3]))


@local_refs
def test_dynamic_rx_watches_only_change_trigger():
    a = param.rx(1)
    expr = (a + 1).rx.pipe(lambda v: hv.Curve([v]))
    dmap = hv.DynamicMap(expr)
    (stream,) = dmap.streams
    assert stream.parameters == param.parameterized.resolve_ref(expr, local=True)
    assert len(stream.parameters) == 1
    assert_element_equal(dmap[()], hv.Curve([2]))
    a.rx.value = 5
    assert_element_equal(dmap[()], hv.Curve([6]))


def test_dynamic_bind_rx_memoization():
    calls = []

    def fn(v):
        calls.append(v)
        return hv.Curve([v])

    a = param.rx(1)
    dmap = hv.DynamicMap(param.bind(fn, a + 1))
    dmap[()]
    dmap[()]
    assert calls == [2]
    a.rx.value = 2
    dmap[()]
    dmap[()]
    assert calls == [2, 3]


@requires_redefine
def test_param_refs_keep_watchers_on_redefine():
    a = param.rx(1)
    expr = a + 1
    stream = ParamRefs(refs={"v": expr})
    events = []
    stream.add_subscriber(lambda **kw: events.append(kw["v"]))
    old = list(stream._watchers)
    b = param.rx(10)
    expr.rx.redefine(b + 1)
    assert stream._watchers == old
    # The redefine itself fires the change trigger
    assert events == [11]
    b.rx.value = 20
    assert events == [11, 21]
    stream.unwatch()
    assert not stream._watchers
    assert not stream._redefine_handles
    expr.rx.redefine(a + 2)
    assert not stream._watchers


@requires_redefine
def test_dynamic_rx_redefined_to_linked_stream():
    class P(param.Parameterized):
        x = param.Number(default=1)

    p = P()
    pointer = PointerX(x=0)
    expr = p.param.x.rx()
    dmap = hv.DynamicMap(expr.rx.pipe(lambda v: hv.Curve([v])))
    (stream,) = dmap.streams
    assert not stream.linked
    assert pointer.source is None

    expr.rx.redefine(pointer.param.x.rx() * 2)

    assert stream.linked
    assert pointer.source is dmap
    pointer.event(x=3)
    assert_element_equal(dmap[()], hv.Curve([6]))
    stream.unwatch()
    assert not stream._redefine_handles


@requires_redefine
def test_dynamic_bind_rx_redefined_to_linked_stream():
    a = param.rx(1)
    expr = a + 1
    pointer = PointerX(x=0)
    dmap = hv.DynamicMap(param.bind(lambda v: hv.Curve([v]), expr))
    (stream,) = dmap.streams
    assert not stream.linked

    expr.rx.redefine(pointer.param.x.rx() + 1)

    assert stream.linked
    assert pointer.source is dmap
    pointer.event(x=4)
    assert_element_equal(dmap[()], hv.Curve([5]))


@requires_redefine
def test_param_refs_redefined_to_linked_stream():
    expr = param.rx(1) + 1
    pointer = PointerX(x=0)
    stream = ParamRefs(refs={"v": expr})
    assert not stream.linked
    expr.rx.redefine(pointer.param.x.rx() + 1)
    assert stream.linked


@requires_redefine
def test_bind_rx_redefine_untracked_without_rx_node(monkeypatch):
    # Binds are only tracked through the trigger back-reference added in
    # holoviz/param#1276, without it they keep their initial linked state.
    monkeypatch.setattr(hv.streams, "_rx_node", lambda trigger: None)
    expr = param.rx(1) + 1
    pointer = PointerX(x=0)
    dmap = hv.DynamicMap(param.bind(lambda v: hv.Curve([v]), expr))
    (stream,) = dmap.streams
    expr.rx.redefine(pointer.param.x.rx() + 1)
    assert not stream.linked
    assert pointer.source is None


class TestStreamSubscribersAddandClear:
    @pytest.mark.parametrize(
        ("policy", "remaining"),
        [("all", []), ("user", ["fn3", "fn4"]), ("internal", ["fn1", "fn2"])],
    )
    def test_subscriber_clear(self, policy, remaining):
        self.fn1 = lambda x: x
        self.fn2 = lambda x: x**2
        self.fn3 = lambda x: x**3
        self.fn4 = lambda x: x**4
        pointerx = PointerX(x=2)
        pointerx.add_subscriber(self.fn1, precedence=0)
        pointerx.add_subscriber(self.fn2, precedence=1)
        pointerx.add_subscriber(self.fn3, precedence=1.5)
        pointerx.add_subscriber(self.fn4, precedence=10)
        assert pointerx.subscribers == [self.fn1, self.fn2, self.fn3, self.fn4]
        pointerx.clear(policy)
        assert pointerx.subscribers == [getattr(self, name) for name in remaining]


class TestDynamicStreamReset:
    def test_dynamic_callable_stream_transient(self):
        # Enable transient stream meaning memoization only happens when
        # stream is inactive, should have sample for each call to
        # stream.update
        history = deque(maxlen=10)

        def history_callback(x):
            if x is not None:
                history.append(x)
            return hv.Curve(list(history))

        x = PointerX(transient=True)
        dmap = hv.DynamicMap(history_callback, kdims=[], streams=[x])

        # Add stream subscriber mocking plot
        x.add_subscriber(lambda **kwargs: dmap[()])

        x.event(x=1)
        x.event(x=1)
        assert_element_equal(dmap[()], hv.Curve([1, 1]))

        x.event(x=2)
        x.event(x=2)
        assert_element_equal(dmap[()], hv.Curve([1, 1, 2, 2]))

    def test_dynamic_stream_transients(self):
        # Ensure Stream reset option resets streams to default value
        # when not triggering
        history = deque(maxlen=10)

        def history_callback(x, y):
            if x is None:
                history_callback.xresets += 1
            else:
                history.append(x)
            if y is None:
                history_callback.yresets += 1

            return hv.Curve(list(history))

        history_callback.xresets = 0
        history_callback.yresets = 0

        x = PointerX(transient=True)
        y = PointerY(transient=True)
        dmap = hv.DynamicMap(history_callback, kdims=[], streams=[x, y])

        # Add stream subscriber mocking plot
        x.add_subscriber(lambda **kwargs: dmap[()])
        y.add_subscriber(lambda **kwargs: dmap[()])

        # Update each stream and count when None default appears
        for i in range(2):
            x.event(x=i)
            y.event(y=i)

        assert history_callback.xresets == 2
        assert history_callback.yresets == 2

    def test_dynamic_callable_stream_hashkey(self):
        # Enable transient stream meaning memoization only happens when
        # stream is inactive, should have sample for each call to
        # stream.update
        history = deque(maxlen=10)

        def history_callback(x):
            if x is not None:
                history.append(x)
            return hv.Curve(list(history))

        class NoMemoize(PointerX):
            x = param.ClassSelector(class_=pointer_types, default=None, constant=True)

            @property
            def hashkey(self):
                return {"hash": uuid.uuid4().hex}

        x = NoMemoize()
        dmap = hv.DynamicMap(history_callback, kdims=[], streams=[x])

        # Add stream subscriber mocking plot
        x.add_subscriber(lambda **kwargs: dmap[()])

        x.event(x=1)
        x.event(x=1)
        assert_element_equal(dmap[()], hv.Curve([1, 1, 1]))

        x.event(x=2)
        x.event(x=2)
        assert_element_equal(dmap[()], hv.Curve([1, 1, 1, 2, 2, 2]))


class TestPeriodicStreamUpdate:
    def test_periodic_counter_blocking(self):
        class Counter:
            def __init__(self):
                self.count = 0

            def __call__(self):
                self.count += 1
                return hv.Curve([1, 2, 3])

        next_stream = Stream.define("Next")()
        counter = Counter()
        dmap = hv.DynamicMap(counter, streams=[next_stream])
        # Add stream subscriber mocking plot
        next_stream.add_subscriber(lambda **kwargs: dmap[()])
        dmap.periodic(0.001, 10)
        assert counter.count == 10

    def test_periodic_param_fn_blocking(self):
        def callback(x):
            return hv.Curve([1, 2, 3])

        xval = Stream.define("x", x=0)()
        dmap = hv.DynamicMap(callback, streams=[xval])
        # Add stream subscriber mocking plot
        xval.add_subscriber(lambda **kwargs: dmap[()])
        dmap.periodic(0.001, 10, param_fn=lambda i: {"x": i})
        assert xval.x == 10

    def test_periodic_param_fn_non_blocking(self):
        def callback(x):
            return hv.Curve([1, 2, 3])

        xval = Stream.define("x", x=0)()
        dmap = hv.DynamicMap(callback, streams=[xval])
        # Add stream subscriber mocking plot
        xval.add_subscriber(lambda **kwargs: dmap[()])

        assert xval.x != 100
        dmap.periodic(0.0001, 100, param_fn=lambda i: {"x": i}, block=False)
        dmap.periodic.instance._completed.wait(timeout=5)
        if not dmap.periodic.instance.completed:
            raise RuntimeError("Periodic callback timed out.")
        dmap.periodic.stop()
        assert xval.x == 100

    def test_periodic_param_fn_blocking_period(self):
        def callback(x):
            return hv.Curve([1, 2, 3])

        xval = Stream.define("x", x=0)()
        dmap = hv.DynamicMap(callback, streams=[xval])
        # Add stream subscriber mocking plot
        xval.add_subscriber(lambda **kwargs: dmap[()])
        start = time.perf_counter()
        dmap.periodic(0.05, 10, param_fn=lambda i: {"x": i}, block=True)
        end = time.perf_counter()
        assert (end - start) > 0.5

    def test_periodic_param_fn_blocking_timeout(self):
        def callback(x):
            return hv.Curve([1, 2, 3])

        xval = Stream.define("x", x=0)()
        dmap = hv.DynamicMap(callback, streams=[xval])
        # Add stream subscriber mocking plot
        xval.add_subscriber(lambda **kwargs: dmap[()])
        start = time.perf_counter()
        dmap.periodic(0.05, 100, param_fn=lambda i: {"x": i}, timeout=0.3)
        end = time.perf_counter()
        assert (end - start) < 0.5


class TestDynamicCollate(LoggingComparison):
    def test_dynamic_collate_layout(self):
        def callback():
            return hv.Image(np.array([[0, 1], [2, 3]])) + hv.Text(0, 0, "Test")

        dmap = hv.DynamicMap(callback, kdims=[])
        layout = dmap.collate()
        assert list(layout.keys()) == [("Image", "I"), ("Text", "I")]
        assert_element_equal(layout.Image.I[()], hv.Image(np.array([[0, 1], [2, 3]])))

    def test_dynamic_collate_layout_raise_no_remapping_error(self):
        def callback(x, y):
            return hv.Image(np.array([[0, 1], [2, 3]])) + hv.Text(0, 0, "Test")

        stream = PointerXY()
        cb_callable = hv.Callable(callback)
        dmap = hv.DynamicMap(cb_callable, kdims=[], streams=[stream])
        with pytest.raises(
            ValueError, match="The following streams are set to be automatically linked"
        ):
            dmap.collate()

    def test_dynamic_collate_layout_raise_ambiguous_remapping_error(self):
        def callback(x, y):
            return hv.Image(np.array([[0, 1], [2, 3]])) + hv.Image(np.array([[0, 1], [2, 3]]))

        stream = PointerXY()
        cb_callable = hv.Callable(callback, stream_mapping={"Image": [stream]})
        dmap = hv.DynamicMap(cb_callable, kdims=[], streams=[stream])
        with pytest.raises(
            ValueError, match="The stream_mapping supplied on the Callable is ambiguous"
        ):
            dmap.collate()

    def test_dynamic_collate_layout_with_integer_stream_mapping(self):
        def callback(x, y):
            return hv.Image(np.array([[0, 1], [2, 3]])) + hv.Text(0, 0, "Test")

        stream = PointerXY()
        cb_callable = hv.Callable(callback, stream_mapping={0: [stream]})
        dmap = hv.DynamicMap(cb_callable, kdims=[], streams=[stream])
        layout = dmap.collate()
        assert list(layout.keys()) == [("Image", "I"), ("Text", "I")]
        assert stream.source is layout.Image.I

    def test_dynamic_collate_layout_with_spec_stream_mapping(self):
        def callback(x, y):
            return hv.Image(np.array([[0, 1], [2, 3]])) + hv.Text(0, 0, "Test")

        stream = PointerXY()
        cb_callable = hv.Callable(callback, stream_mapping={"Image": [stream]})
        dmap = hv.DynamicMap(cb_callable, kdims=[], streams=[stream])
        layout = dmap.collate()
        assert list(layout.keys()) == [("Image", "I"), ("Text", "I")]
        assert stream.source is layout.Image.I

    def test_dynamic_collate_ndlayout(self):
        def callback():
            return hv.NdLayout({i: hv.Image(np.array([[i, 1], [2, 3]])) for i in range(1, 3)})

        dmap = hv.DynamicMap(callback, kdims=[])
        layout = dmap.collate()
        assert list(layout.keys()) == [1, 2]
        assert_element_equal(layout[1][()], hv.Image(np.array([[1, 1], [2, 3]])))

    def test_dynamic_collate_ndlayout_with_integer_stream_mapping(self):
        def callback(x, y):
            return hv.NdLayout({i: hv.Image(np.array([[i, 1], [2, 3]])) for i in range(1, 3)})

        stream = PointerXY()
        cb_callable = hv.Callable(callback, stream_mapping={0: [stream]})
        dmap = hv.DynamicMap(cb_callable, kdims=[], streams=[stream])
        layout = dmap.collate()
        assert list(layout.keys()) == [1, 2]
        assert stream.source is layout[1]

    def test_dynamic_collate_ndlayout_with_key_stream_mapping(self):
        def callback(x, y):
            return hv.NdLayout({i: hv.Image(np.array([[i, 1], [2, 3]])) for i in range(1, 3)})

        stream = PointerXY()
        cb_callable = hv.Callable(callback, stream_mapping={(1,): [stream]})
        dmap = hv.DynamicMap(cb_callable, kdims=[], streams=[stream])
        layout = dmap.collate()
        assert list(layout.keys()) == [1, 2]
        assert stream.source is layout[1]

    def test_dynamic_collate_grid(self):
        def callback():
            return hv.GridSpace(
                {
                    (i, j): hv.Image(np.array([[i, j], [2, 3]]))
                    for i in range(1, 3)
                    for j in range(1, 3)
                }
            )

        dmap = hv.DynamicMap(callback, kdims=[])
        grid = dmap.collate()
        assert list(grid.keys()) == [
            (
                i,
                j,
            )
            for i in range(1, 3)
            for j in range(1, 3)
        ]
        assert_element_equal(grid[(0, 1)][()], hv.Image(np.array([[1, 1], [2, 3]])))

    def test_dynamic_collate_grid_with_integer_stream_mapping(self):
        def callback():
            return hv.GridSpace(
                {
                    (i, j): hv.Image(np.array([[i, j], [2, 3]]))
                    for i in range(1, 3)
                    for j in range(1, 3)
                }
            )

        stream = PointerXY()
        cb_callable = hv.Callable(callback, stream_mapping={1: [stream]})
        dmap = hv.DynamicMap(cb_callable, kdims=[])
        grid = dmap.collate()
        assert list(grid.keys()) == [
            (
                i,
                j,
            )
            for i in range(1, 3)
            for j in range(1, 3)
        ]
        assert_element_equal(stream.source, grid[(1, 2)])

    def test_dynamic_collate_grid_with_key_stream_mapping(self):
        def callback():
            return hv.GridSpace(
                {
                    (i, j): hv.Image(np.array([[i, j], [2, 3]]))
                    for i in range(1, 3)
                    for j in range(1, 3)
                }
            )

        stream = PointerXY()
        cb_callable = hv.Callable(callback, stream_mapping={(1, 2): [stream]})
        dmap = hv.DynamicMap(cb_callable, kdims=[])
        grid = dmap.collate()
        assert list(grid.keys()) == [
            (
                i,
                j,
            )
            for i in range(1, 3)
            for j in range(1, 3)
        ]
        assert_element_equal(stream.source, grid[(1, 2)])

    def test_dynamic_collate_layout_with_changing_label(self):
        def callback(i):
            return hv.Layout([hv.Curve([], label=str(j)) for j in range(i, i + 2)])

        dmap = hv.DynamicMap(callback, kdims=["i"]).redim.range(i=(0, 10))
        layout = dmap.collate()
        dmap1, dmap2 = layout.values()
        el1, el2 = dmap1[2], dmap2[2]
        assert el1.label == "2"
        assert el2.label == "3"

    def test_dynamic_collate_ndlayout_with_changing_keys(self):
        def callback(i):
            return hv.NdLayout({j: hv.Curve([], label=str(j)) for j in range(i, i + 2)})

        dmap = hv.DynamicMap(callback, kdims=["i"]).redim.range(i=(0, 10))
        layout = dmap.collate()
        dmap1, dmap2 = layout.values()
        el1, el2 = dmap1[2], dmap2[2]
        assert el1.label == "2"
        assert el2.label == "3"

    def test_dynamic_collate_gridspace_with_changing_keys(self):
        def callback(i):
            return hv.GridSpace({j: hv.Curve([], label=str(j)) for j in range(i, i + 2)}, "X")

        dmap = hv.DynamicMap(callback, kdims=["i"]).redim.range(i=(0, 10))
        layout = dmap.collate()
        dmap1, dmap2 = layout.values()
        el1, el2 = dmap1[2], dmap2[2]
        assert el1.label == "2"
        assert el2.label == "3"

    def test_dynamic_collate_gridspace_with_changing_items_raises(self):
        def callback(i):
            return hv.GridSpace({j: hv.Curve([], label=str(j)) for j in range(i)}, "X")

        dmap = hv.DynamicMap(callback, kdims=["i"]).redim.range(i=(2, 10))
        layout = dmap.collate()
        dmap1, _dmap2 = layout.values()
        err = "Collated DynamicMaps must return GridSpace with consistent number of items."
        with pytest.raises(ValueError, match=err):
            dmap1[4]
        self.log_handler.assert_contains("WARNING", err)

    def test_dynamic_collate_gridspace_with_changing_item_types_raises(self):
        def callback(i):
            eltype = hv.Image if i % 2 else hv.Curve
            return hv.GridSpace({j: eltype([], label=str(j)) for j in range(i, i + 2)}, "X")

        dmap = hv.DynamicMap(callback, kdims=["i"]).redim.range(i=(2, 10))
        layout = dmap.collate()
        dmap1, _dmap2 = layout.values()
        err = (
            "The objects in a GridSpace returned by a DynamicMap must "
            "consistently return the same number of items of the same type."
        )
        with pytest.raises(ValueError, match=err):
            dmap1[3]
        self.log_handler.assert_contains("WARNING", err)
