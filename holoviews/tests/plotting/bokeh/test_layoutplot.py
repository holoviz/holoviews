from __future__ import annotations

import datetime as dt
import re

import numpy as np
from bokeh.models import Div, GlyphRenderer, GridPlot, Plot, Spacer, Tabs, Title, Toolbar
from bokeh.models.layouts import TabPanel
from bokeh.plotting import figure

import holoviews as hv
from holoviews.streams import Stream
from holoviews.testing import assert_data_equal

from ...utils import LoggingComparison
from .test_plot import TestBokehPlot, bokeh_renderer


class TestLayoutPlot(LoggingComparison, TestBokehPlot):
    def test_layout_update_visible(self):
        hmap = hv.HoloMap({i: hv.Curve(np.arange(i), label="A") for i in range(1, 3)})
        hmap2 = hv.HoloMap({i: hv.Curve(np.arange(i), label="B") for i in range(3, 5)})
        plot = bokeh_renderer.get_plot(hmap + hmap2)
        subplot1, subplot2 = (p for k, p in sorted(plot.subplots.items()))
        subplot1 = subplot1.subplots["main"]
        subplot2 = subplot2.subplots["main"]
        assert subplot1.handles["glyph_renderer"].visible
        assert not subplot2.handles["glyph_renderer"].visible
        plot.update((4,))
        assert not subplot1.handles["glyph_renderer"].visible
        assert subplot2.handles["glyph_renderer"].visible

    def test_layout_framewise_norm(self):
        img1 = hv.Image(np.mgrid[0:5, 0:5][0]).opts(framewise=True)
        img2 = hv.Image(np.mgrid[0:5, 0:5][0] * 10).opts(framewise=True)
        plot = bokeh_renderer.get_plot(img1 + img2)
        img1_plot, img2_plot = (sp.subplots["main"] for sp in plot.subplots.values())
        img1_cmapper = img1_plot.handles["color_mapper"]
        img2_cmapper = img2_plot.handles["color_mapper"]
        assert img1_cmapper.low == 0
        assert img2_cmapper.low == 0
        assert img1_cmapper.high == 40
        assert img2_cmapper.high == 40

    def test_layout_framewise_matching_norm_update(self):
        img1 = hv.Image(np.mgrid[0:5, 0:5][0], vdims="z").opts(framewise=True, axiswise=True)
        stream = Stream.define("zscale", value=1)()
        transform = hv.dim("z") * stream.param.value
        img2 = (
            hv.Image(np.mgrid[0:5, 0:5][0], vdims="z")
            .apply.transform(z=transform)
            .opts(framewise=True, axiswise=True)
        )
        plot = bokeh_renderer.get_plot(img1 + img2)
        img1_plot = plot.subplots[(0, 0)].subplots["main"]
        img2_plot = plot.subplots[(0, 1)].subplots["main"]
        img1_cmapper = img1_plot.handles["color_mapper"]
        img2_cmapper = img2_plot.handles["color_mapper"]
        assert img1_cmapper.low == 0
        assert img2_cmapper.low == 0
        assert img1_cmapper.high == 4
        assert img2_cmapper.high == 4
        stream.update(value=10)
        assert img1_cmapper.high == 4
        assert img2_cmapper.high == 40
        stream.update(value=2)
        assert img1_cmapper.high == 4
        assert img2_cmapper.high == 8

    def test_layout_framewise_nonmatching_norm_update(self):
        img1 = hv.Image(np.mgrid[0:5, 0:5][0], vdims="z").opts(framewise=True)
        stream = Stream.define("zscale", value=1)()
        transform = hv.dim("z2") * stream.param.value
        img2 = (
            hv.Image(np.mgrid[0:5, 0:5][0], vdims="z2")
            .apply.transform(z2=transform)
            .opts(framewise=True)
        )
        plot = bokeh_renderer.get_plot(img1 + img2)
        img1_plot = plot.subplots[(0, 0)].subplots["main"]
        img2_plot = plot.subplots[(0, 1)].subplots["main"]
        img1_cmapper = img1_plot.handles["color_mapper"]
        img2_cmapper = img2_plot.handles["color_mapper"]
        assert img1_cmapper.low == 0
        assert img2_cmapper.low == 0
        assert img1_cmapper.high == 4
        assert img2_cmapper.high == 4
        stream.update(value=10)
        assert img1_cmapper.high == 4
        assert img2_cmapper.high == 40
        stream.update(value=2)
        assert img1_cmapper.high == 4
        assert img2_cmapper.high == 8

    def test_layout_title(self, rng):
        hmap1 = hv.HoloMap({a: hv.Image(rng.random((10, 10))) for a in range(3)})
        hmap2 = hv.HoloMap({a: hv.Image(rng.random((10, 10))) for a in range(3)})
        plot = bokeh_renderer.get_plot(hmap1 + hmap2)
        title = plot.handles["title"]
        assert isinstance(title, Div)
        text = (
            '<span style="color:black;font-family:Arial;font-style:bold;'
            'font-weight:bold;font-size:12pt">Default: 0</span>'
        )
        assert title.text == text

    def test_layout_title_format(self):
        title_str = "Label: {label}, group: {group}, dims: {dimensions}, type: {type}"
        layout = hv.NdLayout(
            {
                "Element 1": hv.Scatter(
                    [],
                    label="ONE",
                    group="first",
                ),
                "Element 2": hv.Scatter(
                    [],
                    label="TWO",
                    group="second",
                ),
            },
            kdims="MYDIM",
            label="the_label",
            group="the_group",
        ).opts(hv.opts.NdLayout(title=title_str), hv.opts.Scatter(title=title_str))
        # Title of NdLayout
        title = bokeh_renderer.get_plot(layout).handles["title"]
        assert isinstance(title, Div)
        text = "Label: the_label, group: the_group, dims: , type: NdLayout"
        assert re.split(">|</", title.text)[1] == text
        # Titles of subplots
        plot = hv.render(layout)
        titles = {title.text for title in list(plot.select({"type": Title}))}
        titles_correct = {
            "Label: ONE, group: first, dims: MYDIM: Element 1, type: Scatter",
            "Label: TWO, group: second, dims: MYDIM: Element 2, type: Scatter",
        }
        assert titles_correct == titles

    def test_layout_title_fontsize(self, rng):
        hmap1 = hv.HoloMap({a: hv.Image(rng.random((10, 10))) for a in range(3)})
        hmap2 = hv.HoloMap({a: hv.Image(rng.random((10, 10))) for a in range(3)})
        layout = hv.Layout([hmap1, hmap2]).opts(fontsize={"title": "12pt"})
        plot = bokeh_renderer.get_plot(layout)
        title = plot.handles["title"]
        assert isinstance(title, Div)
        text = (
            '<span style="color:black;font-family:Arial;font-style:bold;'
            'font-weight:bold;font-size:12pt">Default: 0</span>'
        )
        assert title.text == text

    def test_layout_title_show_title_false(self, rng):
        hmap1 = hv.HoloMap({a: hv.Image(rng.random((10, 10))) for a in range(3)})
        hmap2 = hv.HoloMap({a: hv.Image(rng.random((10, 10))) for a in range(3)})
        layout = hv.Layout([hmap1, hmap2]).opts(show_title=False)
        plot = bokeh_renderer.get_plot(layout)
        assert "title" not in plot.handles

    def test_layout_title_update(self, rng):
        hmap1 = hv.HoloMap({a: hv.Image(rng.random((10, 10))) for a in range(3)})
        hmap2 = hv.HoloMap({a: hv.Image(rng.random((10, 10))) for a in range(3)})
        plot = bokeh_renderer.get_plot(hmap1 + hmap2)
        plot.update(1)
        title = plot.handles["title"]
        assert isinstance(title, Div)
        text = (
            '<span style="color:black;font-family:Arial;font-style:bold;'
            'font-weight:bold;font-size:12pt">Default: 1</span>'
        )
        assert title.text == text

    def test_layout_gridspaces(self):
        layout = (
            hv.GridSpace(
                {(i, j): hv.Curve(range(i + j)) for i in range(1, 3) for j in range(2, 4)}
            )
            + hv.GridSpace(
                {(i, j): hv.Curve(range(i + j)) for i in range(1, 3) for j in range(2, 4)}
            )
            + hv.Curve(range(10))
        ).cols(2)
        layout_plot = bokeh_renderer.get_plot(layout)
        plot = layout_plot.state

        assert isinstance(plot, GridPlot)
        assert len(plot.children) == 3
        assert isinstance(plot.toolbar, Toolbar)

        (grid1, *_), (grid2, *_), (fig, *_) = plot.children
        assert isinstance(grid1, GridPlot)
        assert isinstance(grid2, GridPlot)
        assert isinstance(fig, figure)

        assert len(grid1.children) == 3
        _, (inner_grid1, *_), _ = grid1.children
        assert isinstance(inner_grid1, GridPlot)

        assert len(grid2.children) == 3
        _, (inner_grid2, *_), _ = grid2.children
        assert isinstance(inner_grid2, GridPlot)

        for grid in [inner_grid1, inner_grid2]:
            assert len(grid.children) == 4
            for gfig, *_ in grid.children:
                assert isinstance(gfig, figure)

    def test_layout_instantiate_subplots(self, rng):
        layout = (
            hv.Curve(range(10))
            + hv.Curve(range(10))
            + hv.Image(rng.random((10, 10)))
            + hv.Curve(range(10))
            + hv.Curve(range(10))
        )
        plot = bokeh_renderer.get_plot(layout)
        positions = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)]
        assert sorted(plot.subplots.keys()) == positions

    def test_layout_instantiate_subplots_transposed(self, rng):
        layout = (
            hv.Curve(range(10))
            + hv.Curve(range(10))
            + hv.Image(rng.random((10, 10)))
            + hv.Curve(range(10))
            + hv.Curve(range(10))
        )
        plot = bokeh_renderer.get_plot(layout.opts(transpose=True))
        positions = [(0, 0), (0, 1), (1, 0), (2, 0), (3, 0)]
        assert sorted(plot.subplots.keys()) == positions

    def test_empty_adjoint_plot(self):
        adjoint = hv.Curve([0, 1, 1, 2, 3]) << hv.Empty() << hv.Curve([0, 1, 1, 0, 1])
        plot = bokeh_renderer.get_plot(adjoint)
        adjoint_plot = plot.subplots[(0, 0)]
        assert len(adjoint_plot.subplots) == 3
        grid = plot.state
        (f1, *_), (f2, *_), (s1, *_) = grid.children
        assert isinstance(grid, GridPlot)
        assert isinstance(s1, Spacer)
        assert s1.width == 0
        assert s1.height == 0
        assert f1.height == f2.height
        assert f1.height == 300

    def test_empty_adjoint_plot_with_renderer(self):
        # https://github.com/holoviz/holoviews/pull/5584
        scatter = hv.Scatter(range(10))
        adjoin_layout_plot = scatter << hv.Empty() << scatter.hist(adjoin=False)

        # To render the plot
        bokeh_renderer(adjoin_layout_plot)

    def test_layout_plot_with_adjoints(self):
        layout = (hv.Curve([]) + hv.Curve([]).hist()).cols(1)
        plot = bokeh_renderer.get_plot(layout)
        grid = plot.state
        toolbar = grid.toolbar
        assert isinstance(toolbar, Toolbar)
        assert isinstance(grid, GridPlot)
        for fig, _, _ in grid.children:
            assert isinstance(fig, figure)
        output = [
            len([r for r in f.renderers if isinstance(r, GlyphRenderer)])
            for f, _, _ in grid.children
        ]
        assert output == [1, 1, 1]

    def test_layout_plot_tabs_with_adjoints(self):
        layout = (hv.Curve([]) + hv.Curve([]).hist()).opts(tabs=True)
        plot = bokeh_renderer.get_plot(layout)
        assert isinstance(plot.state, Tabs)
        panel1, panel2 = plot.state.tabs
        assert isinstance(panel1, TabPanel)
        assert isinstance(panel2, TabPanel)
        assert panel1.title == "Curve I"
        assert panel2.title == "AdjointLayout I"

    def test_layout_shared_source_synced_update(self, rng):
        hmap = hv.HoloMap(
            {
                i: hv.Dataset(
                    {chr(65 + j): rng.random(i + 2) for j in range(4)},
                    kdims=["A", "B", "C", "D"],
                )
                for i in range(3)
            }
        )

        # Create two holomaps of points sharing the same data source
        hmap1 = hmap.map(lambda x: hv.Points(x.clone(kdims=["A", "B"])), hv.Dataset)
        hmap2 = hmap.map(lambda x: hv.Points(x.clone(kdims=["D", "C"])), hv.Dataset)

        # Pop key (1,) for one of the HoloMaps and make Layout
        hmap2.pop((1,))
        layout = (hmap1 + hmap2).opts(shared_datasource=True)

        # Get plot
        plot = bokeh_renderer.get_plot(layout)

        # Check plot created shared data source and recorded expected columns
        sources = plot.handles.get("shared_sources", [])
        source_cols = plot.handles.get("source_cols", {})
        assert len(sources) == 1
        source = sources[0]
        data = source.data
        cols = source_cols[id(source)]
        assert set(cols) == {"A", "B", "C", "D"}

        # Ensure the source contains the expected columns
        assert set(data.keys()) == {"A", "B", "C", "D"}

        # Update to key (1,) and check the source contains data
        # corresponding to hmap1 and filled in NaNs for hmap2,
        # which was popped above
        plot.update((1,))
        assert_data_equal(data["A"], hmap1[1].dimension_values(0))
        assert_data_equal(data["B"], hmap1[1].dimension_values(1))
        assert_data_equal(data["C"], np.full_like(hmap1[1].dimension_values(0), np.nan))
        assert_data_equal(data["D"], np.full_like(hmap1[1].dimension_values(0), np.nan))

    def test_shared_axes(self, rng):
        curve = hv.Curve(
            range(10),
        )
        img = hv.Image(rng.random((10, 10)))
        plot = bokeh_renderer.get_plot(curve + img)
        plot1 = plot.subplots[(0, 0)].subplots["main"]
        plot2 = plot.subplots[(0, 1)].subplots["main"]
        x_range1, y_range1 = plot1.handles["x_range"], plot1.handles["y_range"]
        x_range2, y_range2 = plot2.handles["x_range"], plot2.handles["y_range"]
        assert x_range1 is x_range2
        assert y_range1 is y_range2

    def test_shared_axes_different_dimension_names(self, rng):
        curve = hv.Curve(range(10), ("x1", "foo"), ("y1", "bar"))
        img = hv.Image(rng.random((10, 10)), [("x2", "foo"), ("y2", "bar")])
        plot = bokeh_renderer.get_plot(curve + img)
        plot1 = plot.subplots[(0, 0)].subplots["main"]
        plot2 = plot.subplots[(0, 1)].subplots["main"]
        x_range1, y_range1 = plot1.handles["x_range"], plot1.handles["y_range"]
        x_range2, y_range2 = plot2.handles["x_range"], plot2.handles["y_range"]
        assert x_range1 is x_range2
        assert y_range1 is y_range2

    def test_shared_axes_categorical(self):
        xs = [f"cat{i}" for i in range(5)]
        c1 = hv.Curve((xs, [1, 2, 3, 4, 5]), "x", "y1")
        c2 = hv.Curve((xs, [5, 4, 3, 2, 1]), "x", "y2")

        layout = (c1 + c2).opts(shared_axes=True)
        model = hv.render(layout, backend="bokeh")

        figs = list(model.select(dict(type=Plot)))
        assert len({id(f.x_range) for f in figs}) == 1

    def test_shared_axes_disable(self, rng):
        curve = hv.Curve(range(10))
        img = hv.Image(rng.random((10, 10))).opts(shared_axes=False)
        plot = bokeh_renderer.get_plot(curve + img)
        plot = plot.subplots[(0, 1)].subplots["main"]
        x_range, y_range = plot.handles["x_range"], plot.handles["y_range"]
        assert (x_range.start, x_range.end) == (-0.5, 0.5)
        assert (y_range.start, y_range.end) == (-0.5, 0.5)

    def test_shared_axes_multi_y(self):
        c1 = hv.Curve([1, 2, 3], "x", "y1")
        c2 = hv.Curve([3, 2, 1], "x", "y2")
        c3 = hv.Curve([1, 4, 9], "x", "y2")
        overlay = (c1 * c2).opts(multi_y=True) + c3
        plot = bokeh_renderer.get_plot(overlay)
        plot1 = plot.subplots[(0, 0)].subplots["main"]
        plot2 = plot.subplots[(0, 1)].subplots["main"]
        x_range1, y_range1 = plot1.handles["x_range"], plot1.handles["y_range"]
        x_range2, y_range2 = plot2.handles["x_range"], plot2.handles["y_range"]
        assert x_range1 is x_range2
        assert y_range1 is not y_range2

    def test_layout_empty_subplots(self, rng):
        layout = (
            hv.Curve(range(10))
            + hv.NdOverlay()
            + hv.HoloMap()
            + hv.HoloMap({1: hv.Image(rng.random((10, 10)))})
        )
        plot = bokeh_renderer.get_plot(layout)
        assert len(plot.subplots.values()) == 2
        self.log_handler.assert_contains("WARNING", "skipping subplot")
        self.log_handler.assert_contains("WARNING", "skipping subplot")

    def test_layout_set_toolbar_location(self):
        layout = (hv.Curve([]) + hv.Points([])).opts(toolbar="left")
        plot = bokeh_renderer.get_plot(layout)
        assert isinstance(plot.state, GridPlot)
        assert isinstance(plot.state.toolbar, Toolbar)

    def test_layout_disable_toolbar(self):
        layout = (hv.Curve([]) + hv.Points([])).opts(toolbar=None)
        plot = bokeh_renderer.get_plot(layout)
        assert isinstance(plot.state, GridPlot)
        assert len(plot.state.children) == 2

    def test_layout_merge_tools_preserves_active_drag(self):
        from bokeh.models import BoxZoomTool, ToolProxy

        a = hv.Curve([1, 2, 3]).opts(active_tools=["box_zoom"])
        b = hv.Curve([3, 2, 1]).opts(active_tools=["box_zoom"])
        plot = bokeh_renderer.get_plot(a + b)
        active = plot.state.toolbar.active_drag
        assert isinstance(active, ToolProxy)
        assert active in plot.state.toolbar.tools
        assert all(isinstance(t, BoxZoomTool) for t in active.tools)
        assert len(active.tools) == 2

    def test_layout_merge_tools_preserves_active_scroll_and_drag_across_subplots(self):
        from bokeh.models import BoxZoomTool, ToolProxy, WheelZoomTool

        a = hv.Curve([1, 2, 3]).opts(active_tools=["box_zoom"])
        b = hv.Curve([3, 2, 1]).opts(active_tools=["wheel_zoom"])
        plot = bokeh_renderer.get_plot(a + b)
        toolbar = plot.state.toolbar
        assert isinstance(toolbar.active_drag, ToolProxy)
        assert toolbar.active_drag in toolbar.tools
        assert all(isinstance(t, BoxZoomTool) for t in toolbar.active_drag.tools)
        assert isinstance(toolbar.active_scroll, ToolProxy)
        assert toolbar.active_scroll in toolbar.tools
        assert all(isinstance(t, WheelZoomTool) for t in toolbar.active_scroll.tools)

    def test_layout_merge_tools_preserves_empty_active_tools(self):
        a = hv.Curve([1, 2, 3]).opts(active_tools=[])
        b = hv.Curve([3, 2, 1]).opts(active_tools=[])
        plot = bokeh_renderer.get_plot(a + b)
        assert plot.state.toolbar.active_drag is None

    def test_layout_shared_inverted_yaxis(self):
        layout = (hv.Curve([]) + hv.Curve([])).opts("Curve", invert_yaxis=True)
        plot = bokeh_renderer.get_plot(layout)
        subplot = next(iter(plot.subplots.values())).subplots["main"]
        assert subplot.handles["y_range"].start == 1
        assert subplot.handles["y_range"].end == 0

    def test_layout_dimensioned_stream_title_update(self):
        stream = Stream.define("Test", test=0)()
        dmap = hv.DynamicMap(lambda test: hv.Curve([]), kdims=["test"], streams=[stream])
        layout = dmap + hv.Curve([])
        plot = bokeh_renderer.get_plot(layout)
        assert "test: 0" in plot.handles["title"].text
        stream.event(test=1)
        assert "test: 1" in plot.handles["title"].text
        plot.cleanup()
        assert stream._subscribers == []

    def test_layout_axis_link_matching_name_label(self):
        layout = hv.Curve([1, 2, 3], vdims=("a", "A")) + hv.Curve([1, 2, 3], vdims=("a", "A"))
        plot = bokeh_renderer.get_plot(layout)
        p1, p2 = (sp.subplots["main"] for sp in plot.subplots.values())
        assert p1.handles["y_range"] is p2.handles["y_range"]

    def test_layout_axis_not_linked_mismatching_label(self):
        layout = hv.Curve([1, 2, 3], vdims=("a", "A")) + hv.Curve([1, 2, 3], vdims=("a", "B"))
        plot = bokeh_renderer.get_plot(layout)
        p1, p2 = (sp.subplots["main"] for sp in plot.subplots.values())
        assert p1.handles["y_range"] is not p2.handles["y_range"]

    def test_layout_axis_linked_unit_and_no_unit(self):
        layout = hv.Curve([1, 2, 3], vdims=hv.Dimension("length", unit="m")) + hv.Curve(
            [1, 2, 3], vdims="length"
        )
        plot = bokeh_renderer.get_plot(layout)
        p1, p2 = (sp.subplots["main"] for sp in plot.subplots.values())
        assert p1.handles["y_range"] is p2.handles["y_range"]

    def test_layout_axis_not_linked_mismatching_unit(self):
        layout = hv.Curve([1, 2, 3], vdims=hv.Dimension("length", unit="m")) + hv.Curve(
            [1, 2, 3], vdims=hv.Dimension("length", unit="cm")
        )
        plot = bokeh_renderer.get_plot(layout)
        p1, p2 = (sp.subplots["main"] for sp in plot.subplots.values())
        assert p1.handles["y_range"] is not p2.handles["y_range"]

    def test_dimensioned_streams_with_dynamic_callback_returns_layout(self, rng):
        stream = Stream.define("aname", aname="a")()

        def cb(aname):
            x = np.linspace(0, 1, 10)
            y = rng.standard_normal(10)
            curve = hv.Curve((x, y), group=aname)
            hist = hv.Histogram(y)
            return (curve + hist).opts(shared_axes=False)

        m = hv.DynamicMap(cb, kdims=["aname"], streams=[stream])
        p = bokeh_renderer.get_plot(m)
        T = "XYZT"
        stream.event(aname=T)
        assert "aname: " + T in p.handles["title"].text == p.handles["title"].text
        p.cleanup()
        assert stream._subscribers == []

    def test_layout_shared_axes_disabled(self):
        layout = (hv.Curve([1, 2, 3]) + hv.Curve([10, 20, 30])).opts(shared_axes=False)
        plot = bokeh_renderer.get_plot(layout)
        cp1, cp2 = plot.subplots[(0, 0)].subplots["main"], plot.subplots[(0, 1)].subplots["main"]
        assert cp1.handles["y_range"] is not cp2.handles["y_range"]
        assert cp1.handles["y_range"].start == 1
        assert cp1.handles["y_range"].end == 3
        assert cp2.handles["y_range"].start == 10
        assert cp2.handles["y_range"].end == 30

    def test_layout_categorical_numeric_type_axes_not_linked(self):
        curve1 = hv.Curve([1, 2, 3])
        curve2 = hv.Curve([("A", 0), ("B", 1), ("C", 2)])
        layout = curve1 + curve2
        plot = bokeh_renderer.get_plot(layout)
        cp1, cp2 = plot.subplots[(0, 0)].subplots["main"], plot.subplots[(0, 1)].subplots["main"]
        assert cp1.handles["x_range"] is not cp2.handles["x_range"]
        assert cp1.handles["y_range"] is cp2.handles["y_range"]

    def test_layout_datetime_numeric_type_axes_not_linked(self):
        curve1 = hv.Curve([1, 2, 3])
        curve2 = hv.Curve(
            [
                (dt.datetime(2020, 1, 1), 0),
                (dt.datetime(2020, 1, 2), 1),
                (dt.datetime(2020, 1, 3), 2),
            ]
        )
        layout = curve1 + curve2
        plot = bokeh_renderer.get_plot(layout)
        cp1, cp2 = plot.subplots[(0, 0)].subplots["main"], plot.subplots[(0, 1)].subplots["main"]
        assert cp1.handles["x_range"] is not cp2.handles["x_range"]
        assert cp1.handles["y_range"] is cp2.handles["y_range"]
