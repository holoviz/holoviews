"""
Unit test of the streams system
"""

from __future__ import annotations

import gc
import weakref
from functools import partial

import numpy as np
import pandas as pd
import param
import pytest
from panel.widgets import IntSlider

import holoviews as hv
from holoviews.core.util import NUMPY_GE_2_0_0, PARAM_VERSION
from holoviews.plotting.renderer import PANEL_VERSION
from holoviews.streams import (
    Buffer,
    Derived,
    History,
    Lasso,
    LinkedStream,
    ParamMethod,
    ParamRefs,
    Params,
    Pipe,
    PlotSize,
    PointerX,
    PointerXY,
    PointerY,
    RangeXY,
    Selection1D,
    SelectionExpr,
    SelectionXY,
    Stream,
    Tap,
)
from holoviews.testing import assert_data_equal, assert_dict_equal, assert_element_equal
from holoviews.util import Dynamic

from ._deps import shapely_skip
from .utils import LoggingComparison

PARAM_GE_2_0_0 = PARAM_VERSION >= (2, 0, 0)


def test_all_stream_parameters_constant():
    all_stream_cls = [
        v for v in globals().values() if isinstance(v, type) and issubclass(v, Stream)
    ]
    for stream_cls in all_stream_cls:
        for name, p in stream_cls.param.objects().items():
            if name == "name":
                continue
            if p.constant != True:
                raise TypeError(
                    f"Parameter {name} of stream {stream_cls.__name__} not declared constant"
                )


def test_all_linked_stream_parameters_owners():
    "Test to ensure operations can accept parameters in streams dictionary"
    stream_classes = param.concrete_descendents(LinkedStream)
    for stream_class in stream_classes.values():
        for name, p in stream_class.param.objects().items():
            if name != "name" and (p.owner != stream_class):
                msg = (
                    f"Linked stream {stream_class!r} has parameter {name!r} which is "
                    f"inherited from {p.owner}. Parameter needs to be redeclared "
                    "in the class definition of this linked stream."
                )
                pytest.fail(msg)


class TestStreamsDefine:
    def setup_method(self):
        self.XY = Stream.define("XY", x=0.0, y=5.0)
        self.TypesTest = Stream.define(
            "TypesTest", t=True, u=0, v=1.2, w=(1, "a"), x="string", y=[], z=np.array([1, 2, 3])
        )

        test_param = param.Integer(default=42, doc="Test docstring")
        self.ExplicitTest = Stream.define("ExplicitTest", test=test_param)

    def test_XY_types(self):
        assert isinstance(self.XY.param["x"], param.Number) is True
        assert isinstance(self.XY.param["y"], param.Number) is True

    def test_XY_defaults(self):
        assert self.XY.param["x"].default == 0.0
        assert self.XY.param["y"].default == 5.0

    def test_XY_instance(self):
        xy = self.XY(x=1, y=2)
        assert xy.x == 1
        assert xy.y == 2

    def test_XY_set_invalid_class_x(self):
        if PARAM_GE_2_0_0:
            regexp = "Number parameter 'XY.x' only takes numeric values"
        else:
            regexp = "Parameter 'x' only takes numeric values"
        with pytest.raises(ValueError, match=regexp):
            self.XY.x = "string"

    def test_XY_set_invalid_class_y(self):
        if PARAM_GE_2_0_0:
            regexp = "Number parameter 'XY.y' only takes numeric values"
        else:
            regexp = "Parameter 'y' only takes numeric values"
        with pytest.raises(ValueError, match=regexp):
            self.XY.y = "string"

    def test_XY_set_invalid_instance_x(self):
        xy = self.XY(x=1, y=2)
        if PARAM_GE_2_0_0:
            regexp = "Number parameter 'XY.x' only takes numeric values"
        else:
            regexp = "Parameter 'x' only takes numeric values"
        with pytest.raises(ValueError, match=regexp):
            xy.x = "string"

    def test_XY_set_invalid_instance_y(self):
        xy = self.XY(x=1, y=2)
        if PARAM_GE_2_0_0:
            regexp = "Number parameter 'XY.y' only takes numeric values"
        else:
            regexp = "Parameter 'y' only takes numeric values"
        with pytest.raises(ValueError, match=regexp):
            xy.y = "string"

    def test_XY_subscriber_triggered(self):

        class Inner:
            def __init__(self):
                self.state = None

            def __call__(self, x, y):
                self.state = (x, y)

        inner = Inner()
        xy = self.XY(x=1, y=2)
        xy.add_subscriber(inner)
        xy.event(x=42, y=420)
        assert inner.state == (42, 420)

    def test_custom_types(self):
        assert isinstance(self.TypesTest.param["t"], param.Boolean) is True
        assert isinstance(self.TypesTest.param["u"], param.Integer) is True
        assert isinstance(self.TypesTest.param["v"], param.Number) is True
        assert isinstance(self.TypesTest.param["w"], param.Tuple) is True
        assert isinstance(self.TypesTest.param["x"], param.String) is True
        assert isinstance(self.TypesTest.param["y"], param.List) is True
        assert isinstance(self.TypesTest.param["z"], param.Array) is True

    def test_explicit_parameter(self):
        assert isinstance(self.ExplicitTest.param["test"], param.Integer) is True
        assert self.ExplicitTest.param["test"].default == 42
        assert self.ExplicitTest.param["test"].doc == "Test docstring"

    def test_subscriber_error_logging_isolation(self):
        xy = self.XY()
        calls = []

        def bad_subscriber(**kw):
            calls.append("bad")
            raise RuntimeError("bad subscriber")

        def good_subscriber(**kw):
            calls.append("good")

        xy.add_subscriber(bad_subscriber)
        xy.add_subscriber(good_subscriber)

        with pytest.raises(RuntimeError, match="bad subscriber"):
            Stream.trigger([xy])

        assert len(calls) == 2
        assert calls == ["bad", "good"]


class _Subscriber:
    def __init__(self, cb=None):
        self.call_count = 0
        self.kwargs = None
        self.cb = cb

    def __call__(self, **kwargs):
        self.call_count += 1
        self.kwargs = kwargs
        if self.cb:
            self.cb()


class TestPointerStreams:
    def test_positionX_init(self):
        PointerX()

    def test_positionXY_init_contents(self):
        position = PointerXY(x=1, y=3)
        assert position.contents == dict(x=1, y=3)

    def test_positionXY_update_contents(self):
        position = PointerXY()
        position.event(x=5, y=10)
        assert position.contents == dict(x=5, y=10)

    def test_positionY_const_parameter(self):
        position = PointerY()
        msg = "Constant parameter 'y' cannot be modified"
        with pytest.raises(TypeError, match=msg):
            position.y = 5


class TestParamsStream(LoggingComparison):
    def setup_method(self):
        class Inner(param.Parameterized):
            x = param.Number(default=0)
            y = param.Number(default=0)

        class InnerAction(Inner):
            action = param.Action(default=lambda o: o.param.trigger("action"))

        self.inner = Inner
        self.inner_action = InnerAction

    def test_param_stream_class(self):
        stream = Params(self.inner)
        assert set(stream.parameters) == {self.inner.param.x, self.inner.param.y}
        assert stream.contents == {"x": 0, "y": 0}

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)

        stream.add_subscriber(subscriber)
        self.inner.x = 1
        assert values == [{"x": 1, "y": 0}]

    def test_param_stream_instance(self):
        inner = self.inner(x=2)
        stream = Params(inner)
        assert set(stream.parameters) == {inner.param.x, inner.param.y}
        assert stream.contents == {"x": 2, "y": 0}

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)

        stream.add_subscriber(subscriber)
        inner.y = 2
        assert values == [{"x": 2, "y": 2}]

    def test_param_stream_instance_separate_parameters(self):
        inner = self.inner()

        xparam = Params(inner, ["x"])
        yparam = Params(inner, ["y"])

        valid, invalid = Stream._process_streams([xparam, yparam])
        assert len(valid) == 2
        assert len(invalid) == 0

    def test_param_stream_instance_overlapping_parameters(self):
        inner = self.inner()

        params1 = Params(inner)
        params2 = Params(inner)

        Stream._process_streams([params1, params2])
        self.log_handler.assert_contains("WARNING", "['x', 'y']")

    def test_param_parameter_instance_separate_parameters(self):
        inner = self.inner()

        valid, _invalid = Stream._process_streams([inner.param.x, inner.param.y])
        xparam, yparam = valid

        assert xparam.parameterized is inner
        assert xparam.parameters == [inner.param.x]
        assert yparam.parameterized is inner
        assert yparam.parameters == [inner.param.y]

    def test_param_parameter_instance_overlapping_parameters(self):
        inner = self.inner()
        Stream._process_streams([inner.param.x, inner.param.x])
        self.log_handler.assert_contains("WARNING", "['x']")

    def test_param_stream_parameter_override(self):
        inner = self.inner(x=2)
        stream = Params(inner, parameters=["x"])
        assert stream.parameters == [inner.param.x]
        assert stream.contents == {"x": 2}

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)

        stream.add_subscriber(subscriber)
        inner.x = 3
        assert values == [{"x": 3}]

    def test_param_stream_rename(self):
        inner = self.inner(x=2)
        stream = Params(inner, rename={"x": "X", "y": "Y"})
        assert set(stream.parameters) == {inner.param.x, inner.param.y}
        assert stream.contents == {"X": 2, "Y": 0}

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)

        stream.add_subscriber(subscriber)
        inner.y = 2
        assert values == [{"X": 2, "Y": 2}]

    def test_param_stream_action(self):
        inner = self.inner_action()
        stream = Params(inner, ["action"])
        assert set(stream.parameters) == {inner.param.action}

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)
            assert set(stream.hashkey) == {f"{id(inner)} action", "_memoize_key"}

        stream.add_subscriber(subscriber)
        inner.action(inner)
        assert values == [{"action": inner.action}]

    def test_param_stream_memoization(self):
        inner = self.inner_action()
        stream = Params(inner, ["action", "x"])
        assert set(stream.parameters) == {inner.param.action, inner.param.x}

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)
            assert set(stream.hashkey) == {f"{id(inner)} action", f"{id(inner)} x", "_memoize_key"}

        stream.add_subscriber(subscriber)
        inner.action(inner)
        inner.x = 0
        assert values == [{"action": inner.action, "x": 0}]

    def test_params_stream_batch_watch(self):
        tap = Tap(x=0, y=1)
        params = Params(parameters=[tap.param.x, tap.param.y])

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)

        params.add_subscriber(subscriber)

        tap.param.trigger("x", "y")

        assert values == [{"x": 0, "y": 1}]

        tap.event(x=1, y=2)

        assert values == [{"x": 0, "y": 1}, {"x": 1, "y": 2}]

    def test_params_no_names(self):
        a = IntSlider()
        b = IntSlider()
        p = Params(parameters=[a.param.value, b.param.value])
        assert len(p.hashkey) == 3  # the two widgets + _memoize_key

    def test_params_identical_names(self):
        nl = "label" if PANEL_VERSION >= (1, 9, 0) else "name"
        a = IntSlider(**{nl: nl})
        b = IntSlider(**{nl: nl})
        p = Params(parameters=[a.param.value, b.param.value])
        assert len(p.hashkey) == 3  # the two widgets + _memoize_key


class TestParamRefsStream(LoggingComparison):
    def setup_method(self):
        class Inner(param.Parameterized):
            x = param.Number(default=0)
            y = param.Number(default=0)

        class InnerAction(Inner):
            action = param.Action(default=lambda o: o.param.trigger("action"))

        self.inner = Inner
        self.inner_action = InnerAction

    def test_param_stream_class(self):
        stream = ParamRefs(refs={"x": self.inner.param.x, "y": self.inner.param.y})
        assert stream.contents == {"x": 0, "y": 0}

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)

        stream.add_subscriber(subscriber)
        self.inner.x = 1
        assert values == [{"x": 1, "y": 0}]

    def test_param_stream_instance(self):
        inner = self.inner(x=2)
        stream = ParamRefs(refs={"x": inner.param.x, "y": inner.param.y})
        assert stream.contents == {"x": 2, "y": 0}

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)

        stream.add_subscriber(subscriber)
        inner.y = 2
        assert values == [{"x": 2, "y": 2}]
        inner.param.update(x=3, y=3)
        assert values == [{"x": 2, "y": 2}, {"x": 3, "y": 3}]

    def test_param_stream_instance_separate_parameters(self):
        inner = self.inner()

        xparam = ParamRefs(refs={"x": inner.param.x})
        yparam = ParamRefs(refs={"y": inner.param.y})

        valid, invalid = Stream._process_streams([xparam, yparam])
        assert len(valid) == 2
        assert len(invalid) == 0

    def test_param_stream_memoization(self):
        inner = self.inner_action()
        stream = ParamRefs(refs={"action": inner.param.action, "x": inner.param.x})

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)
            assert set(stream.hashkey) == {"action", "x", "_memoize_key"}

        stream.add_subscriber(subscriber)
        inner.action(inner)
        inner.x = 0
        assert values == [{"action": inner.action, "x": 0}]


class TestParamMethodStream:
    def setup_method(self):
        if PARAM_VERSION < (1, 8, 0):
            pytest.skip("Params stream requires param >= 1.8.0")

        class Inner(param.Parameterized):
            action = param.Action(default=lambda o: o.param.trigger("action"))
            x = param.Number(default=0)
            y = param.Number(default=0)
            count = param.Integer(default=0)

            @param.depends("x")
            def method(self):
                self.count += 1
                return hv.Points([])

            @param.depends("action")
            def action_method(self):
                pass

            @param.depends("action", "x")
            def action_number_method(self):
                self.count += 1
                return hv.Points([])

            @param.depends("y")
            def op_method(self, obj):
                pass

            def method_no_deps(self):
                pass

        class InnerSubObj(Inner):
            sub = param.Parameter()

            @param.depends("sub.x")
            def subobj_method(self):
                pass

        self.inner = Inner
        self.innersubobj = InnerSubObj

    def test_param_method_depends(self):
        inner = self.inner()
        stream = ParamMethod(inner.method)
        assert set(stream.parameters) == {inner.param.x}
        assert stream.contents == {}

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)

        stream.add_subscriber(subscriber)
        inner.x = 2
        inner.y = 2
        assert values == [{}]

    def test_param_function_depends(self):
        inner = self.inner()

        @param.depends(inner.param.x)
        def test(x):
            return hv.Points([x])

        dmap = hv.DynamicMap(test)

        inner.x = 10
        assert_element_equal(dmap[()], hv.Points([10]))

    def test_param_instance_steams_dict(self):
        inner = self.inner()

        def test(x):
            return hv.Points([x])

        dmap = hv.DynamicMap(test, streams=dict(x=inner.param.x))

        inner.x = 10
        assert_element_equal(dmap[()], hv.Points([10]))

    def test_param_class_steams_dict(self):
        class ClassParamExample(param.Parameterized):
            x = param.Number(default=1)

        def test(x):
            return hv.Points([x])

        dmap = hv.DynamicMap(test, streams=dict(x=ClassParamExample.param.x))

        ClassParamExample.x = 10
        assert_element_equal(dmap[()], hv.Points([10]))

    def test_panel_param_steams_dict(self):
        import panel as pn

        widget = pn.widgets.FloatSlider(value=1)

        def test(x):
            return hv.Points([x])

        dmap = hv.DynamicMap(test, streams=dict(x=widget))

        widget.value = 10
        assert_element_equal(dmap[()], hv.Points([10]))

    def test_param_method_depends_no_deps(self):
        inner = self.inner()
        stream = ParamMethod(inner.method_no_deps)
        assert set(stream.parameters) == {
            inner.param.x,
            inner.param.y,
            inner.param.action,
            inner.param.name,
            inner.param.count,
        }
        assert stream.contents == {}

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)

        stream.add_subscriber(subscriber)
        inner.x = 2
        inner.y = 2
        assert values == [{}, {}]

    def test_param_method_depends_on_subobj(self):
        inner = self.innersubobj(sub=self.inner())
        stream = ParamMethod(inner.subobj_method)
        assert set(stream.parameters) == {inner.sub.param.x}

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)

        stream.add_subscriber(subscriber)
        inner.sub.x = 2
        assert values == [{}]

    def test_dynamicmap_param_method_deps(self):
        inner = self.inner()
        dmap = hv.DynamicMap(inner.method)
        assert len(dmap.streams) == 1
        stream = dmap.streams[0]
        assert isinstance(stream, ParamMethod)
        assert stream.contents == {}

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)

        stream.add_subscriber(subscriber)
        inner.x = 2
        inner.y = 2
        assert values == [{}]

    def test_param_method_depends_trigger_no_memoization(self):
        inner = self.inner()
        stream = ParamMethod(inner.method)
        assert set(stream.parameters) == {inner.param.x}
        assert stream.contents == {}

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)

        stream.add_subscriber(subscriber)
        inner.x = 2
        inner.param.trigger("x")
        assert values == [{}, {}]

    def test_dynamicmap_param_method_deps_memoization(self):
        inner = self.inner()
        dmap = hv.DynamicMap(inner.method)
        stream = dmap.streams[0]
        assert set(stream.parameters) == {inner.param.x}
        assert stream.contents == {}

        dmap[()]
        dmap[()]
        assert inner.count == 1

    def test_dynamicmap_param_method_no_deps(self):
        inner = self.inner()
        dmap = hv.DynamicMap(inner.method_no_deps)
        assert dmap.streams == []

    def test_dynamicmap_param_method_action_param(self):
        inner = self.inner()
        dmap = hv.DynamicMap(inner.action_method)
        assert len(dmap.streams) == 1
        stream = dmap.streams[0]
        assert set(stream.parameters) == {inner.param.action}
        assert isinstance(stream, ParamMethod)
        assert stream.contents == {}

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)
            assert set(stream.hashkey) == {f"{id(inner)} action", "_memoize_key"}

        stream.add_subscriber(subscriber)
        inner.action(inner)
        assert values == [{}]

    def test_dynamicmap_param_action_number_method_memoizes(self):
        inner = self.inner()
        dmap = hv.DynamicMap(inner.action_number_method)
        assert len(dmap.streams) == 1
        stream = dmap.streams[0]
        assert set(stream.parameters) == {inner.param.action, inner.param.x}
        assert isinstance(stream, ParamMethod)
        assert stream.contents == {}

        values = []

        def subscriber(**kwargs):
            values.append(kwargs)
            assert set(stream.hashkey) == {f"{id(inner)} action", f"{id(inner)} x", "_memoize_key"}

        stream.add_subscriber(subscriber)
        stream.add_subscriber(lambda **kwargs: dmap[()])
        inner.action(inner)
        assert values == [{}]
        assert inner.count == 1
        inner.x = 0
        assert values == [{}]
        assert inner.count == 1

    def test_dynamicmap_param_method_dynamic_operation(self):
        inner = self.inner()
        dmap = hv.DynamicMap(inner.method)
        inner_stream = dmap.streams[0]
        op_dmap = Dynamic(dmap, operation=inner.op_method)
        assert len(op_dmap.streams) == 1
        stream = op_dmap.streams[0]
        assert set(stream.parameters) == {inner.param.y}
        assert isinstance(stream, ParamMethod)
        assert stream.contents == {}

        values_x, values_y = [], []

        def subscriber_x(**kwargs):
            values_x.append(kwargs)

        def subscriber_y(**kwargs):
            values_y.append(kwargs)

        inner_stream.add_subscriber(subscriber_x)
        stream.add_subscriber(subscriber_y)
        inner.y = 3
        assert values_x == []
        assert values_y == [{}]


@pytest.mark.usefixtures("bokeh_backend")
def test_dynamicmap_partial_bind_and_streams():
    # Ref: https://github.com/holoviz/holoviews/issues/6008

    def make_plot(z, x_range, y_range):
        return hv.Curve([1, 2, 3, 4, z])

    slider = IntSlider(start=0, end=10)
    range_xy = RangeXY()

    dmap = hv.DynamicMap(param.bind(make_plot, z=slider), streams=[range_xy])

    bk_figure = hv.render(dmap)

    assert bk_figure.renderers[0].data_source.data["y"][-1] == 0
    assert range_xy.x_range == (0, 4)
    assert range_xy.y_range == (-0.4, 4.4)


class TestSubscribers:
    def test_exception_subscriber(self):
        subscriber = _Subscriber()
        position = PointerXY(subscribers=[subscriber])
        kwargs = dict(x=3, y=4)
        position.event(**kwargs)
        assert subscriber.kwargs == kwargs

    def test_subscriber_disabled(self):
        subscriber = _Subscriber()
        position = PointerXY(subscribers=[subscriber])
        kwargs = dict(x=3, y=4)
        position.update(**kwargs)
        assert subscriber.kwargs is None

    def test_subscribers(self):
        subscriber1 = _Subscriber()
        subscriber2 = _Subscriber()
        position = PointerXY(subscribers=[subscriber1, subscriber2])
        kwargs = dict(x=3, y=4)
        position.event(**kwargs)
        assert subscriber1.kwargs == kwargs
        assert subscriber2.kwargs == kwargs

    def test_batch_subscriber(self):
        subscriber = _Subscriber()

        positionX = PointerX(subscribers=[subscriber])
        positionY = PointerY(subscribers=[subscriber])

        positionX.update(x=5)
        positionY.update(y=10)

        Stream.trigger([positionX, positionY])
        assert subscriber.kwargs == dict(x=5, y=10)
        assert subscriber.call_count == 1

    def test_batch_subscribers(self):
        subscriber1 = _Subscriber()
        subscriber2 = _Subscriber()

        positionX = PointerX(subscribers=[subscriber1, subscriber2])
        positionY = PointerY(subscribers=[subscriber1, subscriber2])

        positionX.update(x=50)
        positionY.update(y=100)

        Stream.trigger([positionX, positionY])

        assert subscriber1.kwargs == dict(x=50, y=100)
        assert subscriber1.call_count == 1

        assert subscriber2.kwargs == dict(x=50, y=100)
        assert subscriber2.call_count == 1

    def test_pipe_memoization(self):
        def points(data):
            subscriber.call_count += 1
            return hv.Points([(0, data)])

        stream = Pipe(data=0)
        dmap = hv.DynamicMap(points, streams=[stream])

        def cb():
            dmap[()]

        subscriber = _Subscriber(cb)
        stream.add_subscriber(subscriber)
        dmap[()]
        stream.send(1)

        # Ensure call count was incremented on init, the subscriber
        # and the callback
        assert subscriber.call_count == 3


class _App(param.Parameterized):
    def __init__(self, make_subscriber, **params):
        super().__init__(**params)
        self.calls = []
        self.element = hv.Points([(0, 0)])
        self.stream = RangeXY(source=self.element)
        self.stream.add_subscriber(make_subscriber(self))

    def on_update(self, **kwargs):
        self.calls.append(kwargs)


subscriber_kinds = pytest.mark.parametrize(
    "make_subscriber",
    [
        lambda app: app.on_update,
        lambda app: partial(app.on_update, extra=1),
        lambda app: lambda **kwargs: app.calls.append(kwargs),
    ],
    ids=["bound_method", "partial", "lambda"],
)


class TestSubscriberLifetime:
    @subscriber_kinds
    def test_app_is_collected(self, make_subscriber):
        def build():
            app = _App(make_subscriber)
            return {"app": app, "element": app.element, "stream": app.stream}

        refs = {name: weakref.ref(obj) for name, obj in build().items()}
        gc.collect()
        assert not [name for name, ref in refs.items() if ref() is not None]

    @subscriber_kinds
    def test_subscriber_is_invoked(self, make_subscriber):
        app = _App(make_subscriber)
        app.stream.event(x_range=(0, 1), y_range=(2, 3))
        assert [call["x_range"] for call in app.calls] == [(0, 1)]

    def test_stream_survives_dropped_local_reference(self):
        element = hv.Points([(0, 0)])
        calls = []

        def register():
            stream = RangeXY(source=element)
            stream.add_subscriber(lambda **kwargs: calls.append(kwargs))

        register()
        gc.collect()
        (stream,) = Stream.registry[element]
        stream.event(x_range=(0, 1), y_range=(2, 3))
        assert calls == [{"x_range": (0, 1), "y_range": (2, 3)}]

    def test_subscription_is_only_reference(self):
        def build():
            app = _App(lambda app: app.on_update)
            return app.element, weakref.ref(app)

        element, ref = build()
        gc.collect()
        assert ref() is not None

        (stream,) = Stream.registry[element]
        stream.event(x_range=(0, 1), y_range=(2, 3))
        assert ref().calls == [{"x_range": (0, 1), "y_range": (2, 3)}]

    def test_distinct_partials_not_deduplicated(self):
        app = _App(lambda app: partial(app.on_update, tag="a"))
        app.stream.add_subscriber(partial(app.on_update, tag="b"))

        assert len(app.stream.subscribers) == 2
        app.stream.event(x_range=(0, 1), y_range=(2, 3))
        assert sorted(call["tag"] for call in app.calls) == ["a", "b"]


class TestStreamSource:
    def teardown_method(self):
        with param.logging_level("ERROR"):
            Stream.registry.clear()

    def test_source_empty_element(self):
        points = hv.Points([])
        stream = PointerX(source=points)
        assert stream.source is points

    def test_source_empty_element_remap(self):
        points = hv.Points([])
        stream = PointerX(source=points)
        assert stream.source is points
        curve = hv.Curve([])
        stream.source = curve
        assert points not in Stream.registry
        assert curve in Stream.registry

    def test_source_empty_dmap(self):
        points_dmap = hv.DynamicMap(lambda x: hv.Points([]), kdims=["X"])
        stream = PointerX(source=points_dmap)
        assert stream.source is points_dmap

    def test_source_registry(self):
        points = hv.Points([(0, 0)])
        PointerX(source=points)
        assert points in Stream.registry

    def test_source_registry_empty_element(self):
        points = hv.Points([])
        PointerX(source=points)
        assert points in Stream.registry

    def test_source_registry_releases_source(self):
        def build():
            points = hv.Points([(0, 0)])
            stream = PointerX(source=points)
            stream.add_subscriber(lambda **kwargs: points)
            assert points in Stream.registry
            return {"source": points, "stream": stream}

        refs = {name: weakref.ref(obj) for name, obj in build().items()}
        gc.collect()
        assert not [name for name, ref in refs.items() if ref() is not None]

    def test_source_remap_releases_previous_source(self):
        points = hv.Points([])
        curve = hv.Curve([])
        stream = PointerX(source=points)
        stream.source = curve

        assert points._streams == []
        assert curve._streams == [stream]


class TestParameterRenaming:
    def test_simple_rename_constructor(self):
        xy = PointerXY(rename={"x": "xtest", "y": "ytest"}, x=0, y=4)
        assert xy.contents == {"xtest": 0, "ytest": 4}

    def test_invalid_rename_constructor(self):
        regexp = "(.+?)is not a stream parameter"
        with pytest.raises(KeyError, match=regexp):
            PointerXY(rename={"x": "xtest", "z": "ytest"}, x=0, y=4)

    def test_clashing_rename_constructor(self):
        regexp = "(.+?)parameter of the same name"
        with pytest.raises(KeyError, match=regexp):
            PointerXY(rename={"x": "xtest", "y": "x"}, x=0, y=4)

    def test_simple_rename_method(self):
        xy = PointerXY(x=0, y=4)
        renamed = xy.rename(x="xtest", y="ytest")
        assert renamed.contents == {"xtest": 0, "ytest": 4}

    def test_invalid_rename_method(self):
        xy = PointerXY(x=0, y=4)
        regexp = "(.+?)is not a stream parameter"
        with pytest.raises(KeyError, match=regexp):
            xy.rename(x="xtest", z="ytest")

    def test_clashing_rename_method(self):
        xy = PointerXY(x=0, y=4)
        regexp = "(.+?)parameter of the same name"
        with pytest.raises(KeyError, match=regexp):
            xy.rename(x="xtest", y="x")

    def test_update_rename_valid(self):
        xy = PointerXY(x=0, y=4)
        renamed = xy.rename(x="xtest", y="ytest")
        renamed.event(x=4, y=8)
        assert renamed.contents == {"xtest": 4, "ytest": 8}

    def test_update_rename_invalid(self):
        xy = PointerXY(x=0, y=4)
        renamed = xy.rename(y="ytest")
        regexp = "ytest' is not a parameter of(.+?)"
        with pytest.raises(ValueError, match=regexp):
            renamed.event(ytest=8)

    def test_rename_suppression(self):
        renamed = PointerXY(x=0, y=0).rename(x=None)
        assert renamed.contents == {"y": 0}

    def test_rename_suppression_reenable(self):
        renamed = PointerXY(x=0, y=0).rename(x=None)
        assert renamed.contents == {"y": 0}
        reenabled = renamed.rename(x="foo")
        assert reenabled.contents == {"foo": 0, "y": 0}


class TestPlotSizeTransform:
    def test_plotsize_initial_contents_1(self):
        plotsize = PlotSize(width=300, height=400, scale=0.5)
        assert plotsize.contents == {"width": 300, "height": 400, "scale": 0.5}

    def test_plotsize_update_1(self):
        plotsize = PlotSize(scale=0.5)
        plotsize.event(width=300, height=400)
        assert plotsize.contents == {"width": 150, "height": 200, "scale": 0.5}

    def test_plotsize_initial_contents_2(self):
        plotsize = PlotSize(width=600, height=100, scale=2)
        assert plotsize.contents == {"width": 600, "height": 100, "scale": 2}

    def test_plotsize_update_2(self):
        plotsize = PlotSize(scale=2)
        plotsize.event(width=600, height=100)
        assert plotsize.contents == {"width": 1200, "height": 200, "scale": 2}


class TestPipeStream:
    def test_pipe_send(self):
        def subscriber(data):
            subscriber.test = data

        subscriber.test = None

        pipe = Pipe()
        pipe.add_subscriber(subscriber)
        pipe.send("Test")
        assert pipe.data == "Test"
        assert subscriber.test == "Test"

    def test_pipe_event(self):
        def subscriber(data):
            subscriber.test = data

        subscriber.test = None

        pipe = Pipe()
        pipe.add_subscriber(subscriber)
        pipe.event(data="Test")
        assert pipe.data == "Test"
        assert subscriber.test == "Test"

    def test_pipe_update(self):
        pipe = Pipe()
        pipe.event(data="Test")
        assert pipe.data == "Test"


class TestBufferArrayStream:
    def test_init_buffer_array(self):
        arr = np.array([[0, 1]])
        buff = Buffer(arr)
        assert_data_equal(buff.data, arr)

    def test_buffer_array_ndim_exception(self):
        error = "Only 2D array data may be streamed by Buffer."
        with pytest.raises(ValueError, match=error):
            Buffer(np.array([0, 1]))

    def test_buffer_array_send(self):
        buff = Buffer(np.array([[0, 1]]))
        buff.send(np.array([[1, 2]]))
        assert_data_equal(buff.data, np.array([[0, 1], [1, 2]]))

    def test_buffer_array_larger_than_length(self):
        buff = Buffer(np.array([[0, 1]]), length=1)
        buff.send(np.array([[1, 2]]))
        assert_data_equal(buff.data, np.array([[1, 2]]))

    def test_buffer_array_patch_larger_than_length(self):
        buff = Buffer(np.array([[0, 1]]), length=1)
        buff.send(np.array([[1, 2], [2, 3]]))
        assert_data_equal(buff.data, np.array([[2, 3]]))

    def test_buffer_array_send_verify_ndim_fail(self):
        buff = Buffer(np.array([[0, 1]]))
        error = "Streamed array data must be two-dimensional"
        with pytest.raises(ValueError, match=error):
            buff.send(np.array([1]))

    def test_buffer_array_send_verify_shape_fail(self):
        buff = Buffer(np.array([[0, 1]]))
        error = "Streamed array data expected to have 2 columns, got 3."
        with pytest.raises(ValueError, match=error):
            buff.send(np.array([[1, 2, 3]]))

    def test_buffer_array_send_verify_type_fail(self):
        buff = Buffer(np.array([[0, 1]]))
        error = "Input expected to be of type ndarray, got list."
        with pytest.raises(TypeError, match=error):
            buff.send([1])


class TestBufferDictionaryStream:
    def test_init_buffer_dict(self):
        data = {"x": np.array([1]), "y": np.array([2])}
        buff = Buffer(data)
        assert_dict_equal(buff.data, data)

    def test_buffer_dict_send(self):
        data = {"x": np.array([0]), "y": np.array([1])}
        buff = Buffer(data)
        buff.send({"x": np.array([1]), "y": np.array([2])})
        assert_dict_equal(buff.data, {"x": np.array([0, 1]), "y": np.array([1, 2])})

    def test_buffer_dict_larger_than_length(self):
        data = {"x": np.array([0]), "y": np.array([1])}
        buff = Buffer(data, length=1)
        chunk = {"x": np.array([1]), "y": np.array([2])}
        buff.send(chunk)
        assert_dict_equal(buff.data, chunk)

    def test_buffer_dict_patch_larger_than_length(self):
        data = {"x": np.array([0]), "y": np.array([1])}
        buff = Buffer(data, length=1)
        chunk = {"x": np.array([1, 2]), "y": np.array([2, 3])}
        buff.send(chunk)
        assert buff.data == {"x": np.array([2]), "y": np.array([3])}

    def test_buffer_dict_send_verify_column_fail(self):
        data = {"x": np.array([0]), "y": np.array([1])}
        buff = Buffer(data)
        error = r"Input expected to have columns \['x', 'y'\], got \['x'\]"
        with pytest.raises(IndexError, match=error):
            buff.send({"x": np.array([2])})

    def test_buffer_dict_send_verify_shape_fail(self):
        data = {"x": np.array([0]), "y": np.array([1])}
        buff = Buffer(data)
        error = "Input columns expected to have the same number of rows."
        with pytest.raises(ValueError, match=error):
            buff.send({"x": np.array([2]), "y": np.array([3, 4])})


class TestBufferDataFrameStream:
    def test_init_buffer_dframe(self):
        data = pd.DataFrame({"x": np.array([1]), "y": np.array([2])})
        buff = Buffer(data, index=False)
        assert_data_equal(buff.data, data)

    def test_init_buffer_dframe_with_index(self):
        data = pd.DataFrame({"x": np.array([1]), "y": np.array([2])})
        buff = Buffer(data)
        assert_data_equal(buff.data, data)

    def test_buffer_dframe_send(self):
        data = pd.DataFrame({"x": np.array([0]), "y": np.array([1])})
        buff = Buffer(data, index=False)
        buff.send(pd.DataFrame({"x": np.array([1]), "y": np.array([2])}))
        dframe = pd.DataFrame({"x": np.array([0, 1]), "y": np.array([1, 2])})
        assert_data_equal(buff.data.values, dframe.values)

    def test_buffer_dframe_send_with_index(self):
        data = pd.DataFrame({"x": np.array([0]), "y": np.array([1])})
        buff = Buffer(data)
        buff.send(pd.DataFrame({"x": np.array([1]), "y": np.array([2])}))
        dframe = pd.DataFrame({"x": np.array([0, 1]), "y": np.array([1, 2])}, index=[0, 0])
        pd.testing.assert_frame_equal(buff.data, dframe)

    def test_buffer_dframe_larger_than_length(self):
        data = pd.DataFrame({"x": np.array([0]), "y": np.array([1])})
        buff = Buffer(data, length=1, index=False)
        chunk = pd.DataFrame({"x": np.array([1]), "y": np.array([2])})
        buff.send(chunk)
        assert_data_equal(buff.data.values, chunk.values)

    def test_buffer_dframe_patch_larger_than_length(self):
        data = pd.DataFrame({"x": np.array([0]), "y": np.array([1])})
        buff = Buffer(data, length=1, index=False)
        chunk = pd.DataFrame({"x": np.array([1, 2]), "y": np.array([2, 3])})
        buff.send(chunk)
        dframe = pd.DataFrame({"x": np.array([2]), "y": np.array([3])})
        assert_data_equal(buff.data.values, dframe.values)

    def test_buffer_dframe_send_verify_column_fail(self):
        data = pd.DataFrame({"x": np.array([0]), "y": np.array([1])})
        buff = Buffer(data, index=False)
        error = r"Input expected to have columns \['x', 'y'\], got \['x'\]"
        with pytest.raises(IndexError, match=error):
            buff.send(pd.DataFrame({"x": np.array([2])}))

    def test_clear_buffer_dframe_with_index(self):
        data = pd.DataFrame({"a": [1, 2, 3]})
        buff = Buffer(data)
        buff.clear()
        pd.testing.assert_frame_equal(buff.data, data.iloc[:0, :])


class Sum(Derived):
    v = param.Number(constant=True)

    def __init__(self, val_streams, exclusive=False, base=0):
        self.base = base
        super().__init__(input_streams=val_streams, exclusive=exclusive)

    @property
    def constants(self):
        return dict(base=self.base)

    @classmethod
    def transform_function(cls, stream_values, constants):
        v = sum([val["v"] for val in stream_values if val["v"]])
        return dict(v=v + constants["base"])


Val = Stream.define("Val", v=0.0)


class TestDerivedStream:
    def test_simple_derived_stream(self):
        # Define input streams
        v0 = Val(v=1.0)
        v1 = Val(v=2.0)

        # Build Sum stream
        s0 = Sum([v0, v1])

        # Check outputs
        assert s0.v == 3.0

        # Update v0
        v0.event(v=7.0)
        assert s0.v == 9.0

        # Update v1
        v1.event(v=-8.0)
        assert s0.v == -1.0

    def test_nested_derived_stream(self):
        v0 = Val(v=1.0)
        v1 = Val(v=4.0)
        v2 = Val(v=7.0)

        # Build nested sum stream
        s1 = Sum([v0, v1])
        s0 = Sum([s1, v2])

        # Check initial value
        assert s0.v == 12.0

        # Update top-level value
        v2.event(v=8.0)
        assert s0.v == 13.0

        # Update nested value
        v1.event(
            v=5.0,
        )
        assert s0.v == 14.0

    def test_derived_stream_constants(self):
        v0 = Val(v=1.0)
        v1 = Val(v=4.0)
        v2 = Val(v=7.0)

        # Build Sum stream with base value
        s0 = Sum([v0, v1, v2], base=100)

        # Check initial value
        assert s0.v == 112.0

        # Update value
        v2.event(v=8.0)
        assert s0.v == 113.0

    def test_exclusive_derived_stream(self):
        # Define input streams
        v0 = Val()
        v1 = Val(v=2.0)

        # Build exclusive Sum stream
        # In this case, all streams except the most recently updated will be reset on
        # update
        s0 = Sum([v0, v1], exclusive=True)

        # Check outputs
        assert s0.v == 2.0

        # Update v0
        v0.event(v=7.0)
        assert s0.v == 7.0

        # Update v1
        v1.event(v=-8.0)
        assert s0.v == -8.0


class TestHistoryStream:
    def test_initial_history_stream_values(self):
        # Check values list is initialized with initial contents of input stream
        val = Val(v=1.0)
        history = History(val)
        assert history.contents == {"values": [val.contents]}

    def test_history_stream_values_appended(self):
        val = Val(v=1.0)
        history = History(val)
        # Perform a few updates on val stream
        val.event(v=2.0)
        val.event(v=3.0)
        assert history.contents == {"values": [{"v": 1.0}, {"v": 2.0}, {"v": 3.0}]}

        # clear
        history.clear_history()
        assert history.contents == {"values": []}

    def test_history_stream_trigger_callbacks(self):
        # Construct history stream
        val = Val(v=1.0)
        history = History(val)

        # Register callback
        callback_input = []

        def cb(**kwargs):
            callback_input.append(kwargs)

        history.add_subscriber(cb)
        assert callback_input == []

        # Perform updates on val stream and make sure history callback is triggered
        del callback_input[:]
        val.event(v=2.0)
        assert callback_input[0] == {"values": [{"v": 1.0}, {"v": 2.0}]}

        del callback_input[:]
        val.event(v=3.0)
        assert callback_input[0] == {"values": [{"v": 1.0}, {"v": 2.0}, {"v": 3.0}]}

        # clearing history should trigger callback
        del callback_input[:]
        history.clear_history()
        history.event()
        assert callback_input[0] == {"values": []}

        # Update after clearing
        del callback_input[:]
        val.event(v=4.0)
        assert callback_input[0] == {"values": [{"v": 4.0}]}


class TestExprSelectionStream:
    def setup_method(self):
        hv.extension("bokeh")

    def test_selection_expr_stream_2D_elements(self):
        element_type_2D = [hv.Points]
        for element_type in element_type_2D:
            # Create SelectionExpr on element
            element = element_type(([1, 2, 3], [1, 5, 10]))
            expr_stream = SelectionExpr(element)

            # Check stream properties
            assert len(expr_stream.input_streams) == 3
            assert isinstance(expr_stream.input_streams[0], SelectionXY)
            assert isinstance(expr_stream.input_streams[1], Lasso)
            assert isinstance(expr_stream.input_streams[2], Selection1D)
            assert expr_stream.bbox is None
            assert expr_stream.selection_expr is None

            # Simulate interactive update by triggering source stream
            expr_stream.input_streams[0].event(bounds=(1, 1, 3, 4))

            # Check SelectionExpr values
            assert repr(expr_stream.selection_expr) == repr(
                ((hv.dim("x") >= 1) & (hv.dim("x") <= 3))
                & ((hv.dim("y") >= 1) & (hv.dim("y") <= 4))
            )
            assert expr_stream.bbox == {"x": (1, 3), "y": (1, 4)}

    def test_selection_expr_stream_1D_elements(self):
        element_type_1D = [hv.Scatter]
        for element_type in element_type_1D:
            # Create SelectionExpr on element
            element = element_type(([1, 2, 3], [1, 5, 10]))
            expr_stream = SelectionExpr(element)

            # Check stream properties
            assert len(expr_stream.input_streams) == 1
            assert isinstance(expr_stream.input_streams[0], SelectionXY)
            assert expr_stream.bbox is None
            assert expr_stream.selection_expr is None

            # Simulate interactive update by triggering source stream
            expr_stream.input_streams[0].event(bounds=(1, 1, 3, 4))

            # Check SelectionExpr values
            assert repr(expr_stream.selection_expr) == repr(
                (hv.dim("x") >= 1) & (hv.dim("x") <= 3)
            )
            assert expr_stream.bbox == {"x": (1, 3)}

    def test_selection_expr_stream_invert_axes_2D_elements(self):
        element_type_2D = [hv.Points]
        for element_type in element_type_2D:
            # Create SelectionExpr on element
            element = element_type(([1, 2, 3], [1, 5, 10])).opts(invert_axes=True)
            expr_stream = SelectionExpr(element)

            # Check stream properties
            assert len(expr_stream.input_streams) == 3
            assert isinstance(expr_stream.input_streams[0], SelectionXY)
            assert isinstance(expr_stream.input_streams[1], Lasso)
            assert isinstance(expr_stream.input_streams[2], Selection1D)
            assert expr_stream.bbox is None
            assert expr_stream.selection_expr is None

            # Simulate interactive update by triggering source stream
            expr_stream.input_streams[0].event(bounds=(1, 1, 3, 4))

            # Check SelectionExpr values
            assert repr(expr_stream.selection_expr) == repr(
                ((hv.dim("y") >= 1) & (hv.dim("y") <= 3))
                & ((hv.dim("x") >= 1) & (hv.dim("x") <= 4))
            )
            assert expr_stream.bbox == {"y": (1, 3), "x": (1, 4)}

    def test_selection_expr_stream_invert_axes_1D_elements(self):
        element_type_1D = [hv.Scatter]
        for element_type in element_type_1D:
            # Create SelectionExpr on element
            element = element_type(([1, 2, 3], [1, 5, 10])).opts(invert_axes=True)
            expr_stream = SelectionExpr(element)

            # Check stream properties
            assert len(expr_stream.input_streams) == 1
            assert isinstance(expr_stream.input_streams[0], SelectionXY)
            assert expr_stream.bbox is None
            assert expr_stream.selection_expr is None

            # Simulate interactive update by triggering source stream
            expr_stream.input_streams[0].event(bounds=(1, 1, 3, 4))

            # Check SelectionExpr values
            assert repr(expr_stream.selection_expr) == repr(
                (hv.dim("x") >= 1) & (hv.dim("x") <= 4)
            )
            assert expr_stream.bbox == {"x": (1, 4)}

    def test_selection_expr_stream_invert_xaxis_yaxis_2D_elements(self):
        element_type_2D = [hv.Points]
        for element_type in element_type_2D:
            # Create SelectionExpr on element
            element = element_type(([1, 2, 3], [1, 5, 10])).opts(
                invert_xaxis=True,
                invert_yaxis=True,
            )
            expr_stream = SelectionExpr(element)

            # Check stream properties
            assert len(expr_stream.input_streams) == 3
            assert isinstance(expr_stream.input_streams[0], SelectionXY)
            assert isinstance(expr_stream.input_streams[1], Lasso)
            assert isinstance(expr_stream.input_streams[2], Selection1D)
            assert expr_stream.bbox is None
            assert expr_stream.selection_expr is None

            # Simulate interactive update by triggering source stream
            expr_stream.input_streams[0].event(bounds=(3, 4, 1, 1))

            # Check SelectionExpr values
            assert repr(expr_stream.selection_expr) == repr(
                ((hv.dim("x") >= 1) & (hv.dim("x") <= 3))
                & ((hv.dim("y") >= 1) & (hv.dim("y") <= 4))
            )
            assert expr_stream.bbox == {"x": (1, 3), "y": (1, 4)}

    def test_selection_expr_stream_invert_xaxis_yaxis_1D_elements(self):
        element_type_1D = [hv.Scatter]
        for element_type in element_type_1D:
            # Create SelectionExpr on element
            element = element_type(([1, 2, 3], [1, 5, 10])).opts(
                invert_xaxis=True,
                invert_yaxis=True,
            )
            expr_stream = SelectionExpr(element)

            # Check stream properties
            assert len(expr_stream.input_streams) == 1
            assert isinstance(expr_stream.input_streams[0], SelectionXY)
            assert expr_stream.bbox is None
            assert expr_stream.selection_expr is None

            # Simulate interactive update by triggering source stream
            expr_stream.input_streams[0].event(bounds=(3, 4, 1, 1))

            # Check SelectionExpr values
            assert repr(expr_stream.selection_expr) == repr(
                (hv.dim("x") >= 1) & (hv.dim("x") <= 3)
            )
            assert expr_stream.bbox == {"x": (1, 3)}

    def test_selection_expr_stream_hist(self):
        # Create SelectionExpr on element
        hist = hv.Histogram(([1, 2, 3, 4, 5], [1, 5, 2, 3, 7]))
        expr_stream = SelectionExpr(hist)

        # Check stream properties
        assert len(expr_stream.input_streams) == 1
        assert isinstance(expr_stream.input_streams[0], SelectionXY)
        assert expr_stream.bbox is None
        assert expr_stream.selection_expr is None

        # Simulate interactive update by triggering source stream.
        # Select second and forth bar.
        expr_stream.input_streams[0].event(bounds=(1.5, 2.5, 4.6, 6))
        assert repr(expr_stream.selection_expr) == repr(
            (hv.dim("x") >= 1.5) & (hv.dim("x") <= 4.6)
        )
        assert expr_stream.bbox == {"x": (1.5, 4.6)}

        # Select third, forth, and fifth bar.  Make sure there is special
        # handling when last bar is selected to include values exactly on the
        # upper edge in the selection
        expr_stream.input_streams[0].event(bounds=(2.5, -10, 8, 10))
        assert repr(expr_stream.selection_expr) == repr((hv.dim("x") >= 2.5) & (hv.dim("x") <= 8))
        assert expr_stream.bbox == {"x": (2.5, 8)}

    def test_selection_expr_stream_hist_invert_axes(self):
        # Create SelectionExpr on element
        hist = hv.Histogram(([1, 2, 3, 4, 5], [1, 5, 2, 3, 7])).opts(invert_axes=True)
        expr_stream = SelectionExpr(hist)

        # Check stream properties
        assert len(expr_stream.input_streams) == 1
        assert isinstance(expr_stream.input_streams[0], SelectionXY)
        assert expr_stream.bbox is None
        assert expr_stream.selection_expr is None

        # Simulate interactive update by triggering source stream.
        # Select second and forth bar.
        expr_stream.input_streams[0].event(bounds=(2.5, 1.5, 6, 4.6))
        assert repr(expr_stream.selection_expr) == repr(
            (hv.dim("x") >= 1.5) & (hv.dim("x") <= 4.6)
        )
        assert expr_stream.bbox == {"x": (1.5, 4.6)}

        # Select third, forth, and fifth bar.  Make sure there is special
        # handling when last bar is selected to include values exactly on the
        # upper edge in the selection
        expr_stream.input_streams[0].event(bounds=(-10, 2.5, 10, 8))
        assert repr(expr_stream.selection_expr) == repr((hv.dim("x") >= 2.5) & (hv.dim("x") <= 8))
        assert expr_stream.bbox == {"x": (2.5, 8)}

    def test_selection_expr_stream_hist_invert_xaxis_yaxis(self):
        # Create SelectionExpr on element
        hist = hv.Histogram(([1, 2, 3, 4, 5], [1, 5, 2, 3, 7])).opts(
            invert_xaxis=True,
            invert_yaxis=True,
        )
        expr_stream = SelectionExpr(hist)

        # Check stream properties
        assert len(expr_stream.input_streams) == 1
        assert isinstance(expr_stream.input_streams[0], SelectionXY)
        assert expr_stream.bbox is None
        assert expr_stream.selection_expr is None

        # Simulate interactive update by triggering source stream.
        # Select second and forth bar.
        expr_stream.input_streams[0].event(bounds=(4.6, 6, 1.5, 2.5))
        assert repr(expr_stream.selection_expr) == repr(
            (hv.dim("x") >= 1.5) & (hv.dim("x") <= 4.6)
        )
        assert expr_stream.bbox == {"x": (1.5, 4.6)}

        # Select third, forth, and fifth bar.  Make sure there is special
        # handling when last bar is selected to include values exactly on the
        # upper edge in the selection
        expr_stream.input_streams[0].event(bounds=(8, 10, 2.5, -10))
        assert repr(expr_stream.selection_expr) == repr((hv.dim("x") >= 2.5) & (hv.dim("x") <= 8))
        assert expr_stream.bbox == {"x": (2.5, 8)}

    @shapely_skip
    def test_selection_expr_stream_polygon_index_cols(self):
        poly = hv.Polygons(
            [
                [(0, 0, "a"), (2, 0, "a"), (1, 1, "a")],
                [(2, 0, "b"), (4, 0, "b"), (3, 1, "b")],
                [(1, 1, "c"), (3, 1, "c"), (2, 2, "c")],
            ],
            vdims=["cat"],
        )

        events = []
        expr_stream = SelectionExpr(poly, index_cols=["cat"])
        expr_stream.add_subscriber(lambda **kwargs: events.append(kwargs))

        # Check stream properties
        assert len(expr_stream.input_streams) == 3
        assert isinstance(expr_stream.input_streams[0], SelectionXY)
        assert isinstance(expr_stream.input_streams[1], Lasso)
        assert isinstance(expr_stream.input_streams[2], Selection1D)
        assert expr_stream.bbox is None
        assert expr_stream.selection_expr is None

        fmt = lambda x: list(map(np.str_, x)) if NUMPY_GE_2_0_0 else x

        expr_stream.input_streams[2].event(index=[0, 1])
        assert repr(expr_stream.selection_expr) == repr(hv.dim("cat").isin(fmt(["a", "b"])))
        assert expr_stream.bbox is None
        assert len(events) == 1

        # Ensure bounds event does not trigger another update
        expr_stream.input_streams[0].event(bounds=(0, 0, 4, 1))
        assert repr(expr_stream.selection_expr) == repr(hv.dim("cat").isin(fmt(["a", "b"])))
        assert len(events) == 1

        # Ensure geometry event does trigger another update
        expr_stream.input_streams[1].event(geometry=np.array([(0, 0), (4, 0), (4, 2), (0, 2)]))
        assert repr(expr_stream.selection_expr) == repr(hv.dim("cat").isin(fmt(["a", "b", "c"])))
        assert len(events) == 2

        # Ensure index event does trigger another update
        expr_stream.input_streams[2].event(index=[1, 2])
        assert repr(expr_stream.selection_expr) == repr(hv.dim("cat").isin(fmt(["b", "c"])))
        assert expr_stream.bbox is None
        assert len(events) == 3

    def test_selection_expr_stream_dynamic_map_2D_elements(self):
        element_type_2D = [hv.Points]
        for element_type in element_type_2D:  # Scatter,
            # Create SelectionExpr on element
            dmap = Dynamic(element_type(([1, 2, 3], [1, 5, 10])))
            expr_stream = SelectionExpr(dmap)

            # Check stream properties
            assert len(expr_stream.input_streams) == 3
            assert isinstance(expr_stream.input_streams[0], SelectionXY)
            assert expr_stream.bbox is None
            assert expr_stream.selection_expr is None

            # Simulate interactive update by triggering source stream
            expr_stream.input_streams[0].event(bounds=(1, 1, 3, 4))

            # Check SelectionExpr values
            assert repr(expr_stream.selection_expr) == repr(
                ((hv.dim("x") >= 1) & (hv.dim("x") <= 3))
                & ((hv.dim("y") >= 1) & (hv.dim("y") <= 4))
            )
            assert expr_stream.bbox == {"x": (1, 3), "y": (1, 4)}

    def test_selection_expr_stream_dynamic_map_1D_elements(self):
        element_type_1D = [hv.Scatter]
        for element_type in element_type_1D:
            # Create SelectionExpr on element
            dmap = Dynamic(element_type(([1, 2, 3], [1, 5, 10])))
            expr_stream = SelectionExpr(dmap)

            # Check stream properties
            assert len(expr_stream.input_streams) == 1
            assert isinstance(expr_stream.input_streams[0], SelectionXY)
            assert expr_stream.bbox is None
            assert expr_stream.selection_expr is None

            # Simulate interactive update by triggering source stream
            expr_stream.input_streams[0].event(bounds=(1, 1, 3, 4))

            # Check SelectionExpr values
            assert repr(expr_stream.selection_expr) == repr(
                (hv.dim("x") >= 1) & (hv.dim("x") <= 3)
            )
            assert expr_stream.bbox == {"x": (1, 3)}


class TestSelection1DMask:
    def setup_method(self):
        self.mask = np.array([True, False, True, True, False])

    def test_mask_event_computes_index_when_read(self):
        stream = Selection1D()
        stream.event(mask=self.mask)
        assert stream._index_from_mask
        assert stream.index == [0, 2, 3]
        assert not stream._index_from_mask
        assert_data_equal(stream.mask, self.mask)

    def test_mask_constructor(self):
        stream = Selection1D(mask=self.mask)
        assert stream.index == [0, 2, 3]

    def test_index_event_clears_mask(self):
        stream = Selection1D()
        stream.event(mask=self.mask)
        stream.event(index=[1])
        assert stream.index == [1]
        assert stream.mask is None

    def test_mask_event_replaces_index(self):
        stream = Selection1D()
        stream.event(index=[1])
        stream.event(mask=self.mask)
        assert stream.index == [0, 2, 3]

    def test_mask_none_event_clears_selection(self):
        stream = Selection1D()
        stream.event(mask=self.mask)
        stream.event(mask=None)
        assert stream.index == []
        assert stream.mask is None

    def test_reset_clears_mask(self):
        stream = Selection1D()
        stream.event(mask=self.mask)
        stream.reset()
        assert stream.index == []
        assert stream.mask is None

    def test_invalid_mask(self):
        stream = Selection1D()
        with pytest.raises(ValueError, match="1D boolean array"):
            stream.event(mask=np.array([0, 1]))

    def test_contents_computes_index(self):
        stream = Selection1D()
        stream.event(mask=self.mask)
        contents = stream.contents
        assert contents["index"] == [0, 2, 3]
        assert_data_equal(contents["mask"], self.mask)

    def test_renamed_mask(self):
        stream = Selection1D(rename={"index": "rows", "mask": "row_mask"})
        received = {}
        stream.add_subscriber(lambda row_mask: received.update(row_mask=row_mask))
        stream.event(mask=self.mask)
        assert_data_equal(received["row_mask"], self.mask)
        assert stream._index_from_mask

    def test_subscriber_taking_index(self):
        stream = Selection1D()
        received = {}
        stream.add_subscriber(lambda index: received.update(index=index))
        stream.event(mask=self.mask)
        assert received == {"index": [0, 2, 3]}

    def test_subscriber_taking_mask_does_not_compute_index(self):
        stream = Selection1D()
        received = {}
        stream.add_subscriber(lambda mask: received.update(mask=mask))
        stream.event(mask=self.mask)
        assert_data_equal(received["mask"], self.mask)
        assert stream._index_from_mask

    def test_subscriber_taking_kwargs(self):
        stream = Selection1D()
        received = {}
        stream.add_subscriber(lambda **kwargs: received.update(kwargs))
        stream.event(mask=self.mask)
        assert received["index"] == [0, 2, 3]
        assert_data_equal(received["mask"], self.mask)

    def test_param_watcher_on_index_sees_mask_events(self):
        stream = Selection1D()
        received = []
        stream.param.watch(lambda event: received.append(event.new), "index")
        stream.event(mask=self.mask)
        stream.event(mask=~self.mask)
        assert received == [[0, 2, 3], [1, 4]]
        assert not stream._index_from_mask

    def test_param_watcher_on_mask_does_not_compute_index(self):
        stream = Selection1D()
        received = []
        stream.param.watch(lambda event: received.append(event.new), "mask")
        stream.event(mask=self.mask)
        assert_data_equal(received[-1], self.mask)
        assert stream._index_from_mask

    def test_index_subscriber_with_index_event(self):
        stream = Selection1D()
        received = {}
        stream.add_subscriber(lambda index: received.update(index=index))
        stream.event(index=[0, 1])
        assert received == {"index": [0, 1]}

    def test_dynamicmap_callback_taking_index(self):
        stream = Selection1D()
        dmap = hv.DynamicMap(lambda index: hv.Points(([0] * len(index), index)), streams=[stream])
        stream.event(mask=self.mask)
        assert dmap[()].dimension_values(1).tolist() == [0, 2, 3]

    def test_dynamicmap_callback_taking_mask(self):
        stream = Selection1D()
        received = []

        def callback(mask):
            received.append(mask)
            return hv.Points([])

        dmap = hv.DynamicMap(callback, streams=[stream])
        stream.event(mask=self.mask)
        dmap[()]
        assert_data_equal(received[-1], self.mask)
        assert stream._index_from_mask

    def test_dynamicmap_callback_taking_index_and_mask(self):
        stream = Selection1D()
        received = []

        def callback(index, mask):
            received.append((index, mask))
            return hv.Points([])

        dmap = hv.DynamicMap(callback, streams=[stream])
        stream.event(index=[1])
        dmap[()]
        assert received[-1] == ([1], None)
        stream.event(mask=self.mask)
        dmap[()]
        assert received[-1][0] == [0, 2, 3]

    def test_dynamicmap_callback_without_selection_parameters(self):
        with pytest.raises(KeyError, match="missing keywords"):
            hv.DynamicMap(lambda x: hv.Points([]), streams=[Selection1D()])

    def test_dynamicmap_memoizes_on_mask(self):
        stream = Selection1D()
        calls = []

        def callback(mask):
            calls.append(mask)
            return hv.Points([])

        dmap = hv.DynamicMap(callback, streams=[stream])
        stream.event(mask=self.mask)
        dmap[()]
        dmap[()]
        assert len(calls) == 1
        stream.event(mask=~self.mask)
        dmap[()]
        assert len(calls) == 2
        assert_data_equal(calls[-1], ~self.mask)

    def test_dynamicmap_callback_taking_kwargs(self):
        stream = Selection1D()
        received = []

        def callback(**kwargs):
            received.append(kwargs)
            return hv.Points([])

        dmap = hv.DynamicMap(callback, streams=[stream])
        stream.event(mask=self.mask)
        dmap[()]
        assert received[-1]["index"] == [0, 2, 3]
        assert_data_equal(received[-1]["mask"], self.mask)

    def test_apply_function_taking_index(self):
        stream = Selection1D()
        points = hv.Points(np.arange(10).reshape(5, 2))
        selected = points.apply(lambda el, index: el.iloc[index], streams=[stream])
        stream.event(mask=self.mask)
        assert len(selected[()]) == 3

    def test_apply_function_taking_mask(self):
        stream = Selection1D()
        points = hv.Points(np.arange(10).reshape(5, 2))
        selected = points.apply(
            lambda el, mask: el if mask is None else el.iloc[np.flatnonzero(mask)],
            streams=[stream],
        )
        stream.event(mask=self.mask)
        assert len(selected[()]) == 3
        assert stream._index_from_mask

    def test_plot_refresh_does_not_compute_index(self):
        stream = Selection1D()
        received = []

        def callback(mask):
            received.append(mask)
            return hv.Points([])

        dmap = hv.DynamicMap(callback, streams=[stream])
        hv.renderer("bokeh").get_plot(dmap)
        stream.event(mask=self.mask)
        assert_data_equal(received[-1], self.mask)
        assert stream._index_from_mask

    def test_selection_expr_with_mask(self):
        hv.extension("bokeh")
        points = hv.Points(
            pd.DataFrame({"x": [0, 1, 2, 3, 4], "y": [0, 1, 2, 3, 4], "cat": list("abcab")}),
            vdims=["cat"],
        )
        expr_stream = SelectionExpr(points, index_cols=["cat"])
        selection1d = expr_stream.input_streams[2]
        assert isinstance(selection1d, Selection1D)

        selection1d.event(index=[1, 2])
        index_expr = repr(expr_stream.selection_expr)
        selection1d.event(mask=np.array([False, True, True, False, False]))
        assert repr(expr_stream.selection_expr) == index_expr
        assert selection1d._index_from_mask

    def test_mask_event_does_not_build_index_list(self):
        import tracemalloc

        n = 10_000_000
        mask = np.ones(n, dtype=bool)
        stream = Selection1D()
        received = []
        stream.add_subscriber(lambda mask: received.append(mask.sum()))
        tracemalloc.start()
        try:
            stream.event(mask=mask)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert received == [n]
        # The index as a list of ints would take hundreds of MB
        assert peak < 2 * mask.nbytes
