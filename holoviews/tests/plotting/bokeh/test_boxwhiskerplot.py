from __future__ import annotations

import datetime as dt

import numpy as np
from bokeh.models import CategoricalColorMapper, ColumnDataSource, LinearColorMapper

import holoviews as hv
from holoviews.plotting.bokeh.util import property_to_dict
from holoviews.testing import assert_data_equal

from .test_plot import TestBokehPlot, bokeh_renderer


class TestBoxWhiskerPlot(TestBokehPlot):
    def test_box_whisker_datetime(self, rng):
        times = np.arange(dt.datetime(2017, 1, 1), dt.datetime(2017, 2, 1), dt.timedelta(days=1))
        box = hv.BoxWhisker((times, rng.random(len(times))), kdims=["Date"])
        plot = bokeh_renderer.get_plot(box)
        formatted = [box.kdims[0].pprint_value(t) for t in times]
        assert all(
            cds.data["index"][0] in formatted
            for cds in plot.state.select(ColumnDataSource)
            if len(cds.data.get("index", []))
        )

    def test_box_whisker_hover(self, rng):
        xs, ys = rng.integers(0, 5, 100), rng.standard_normal(100)
        box = hv.BoxWhisker((xs, ys), "A").sort().opts(tools=["hover"])
        plot = bokeh_renderer.get_plot(box)
        src = plot.handles["vbar_1_source"]
        ys = box.aggregate(function=np.median).dimension_values("y")
        hover_tool = plot.handles["hover"]
        assert_data_equal(src.data["y"], ys)
        assert plot.handles["vbar_1_glyph_renderer"] in hover_tool.renderers
        assert plot.handles["vbar_2_glyph_renderer"] in hover_tool.renderers
        assert plot.handles["circle_1_glyph_renderer"] in hover_tool.renderers

    def test_box_whisker_multi_level(self, rng):
        box = hv.BoxWhisker(
            (["A", "B"] * 15, [3, 10, 1] * 10, rng.standard_normal(30)),
            ["Group", "Category"],
            "Value",
        )
        plot = bokeh_renderer.get_plot(box)
        x_range = plot.handles["x_range"]
        assert x_range.factors == [
            ("A", "1"),
            ("A", "3"),
            ("A", "10"),
            ("B", "1"),
            ("B", "3"),
            ("B", "10"),
        ]

    def test_box_whisker_padding_square(self):
        curve = hv.BoxWhisker([1, 2, 3]).opts(padding=0.1)
        plot = bokeh_renderer.get_plot(curve)
        y_range = plot.handles["y_range"]
        assert y_range.start == 0.8
        assert y_range.end == 3.2

    ###########################
    #    Styling mapping      #
    ###########################

    def test_box_whisker_linear_color_op(self):
        a = np.repeat(np.arange(5), 5)
        b = np.repeat(np.arange(5), 5)
        box = hv.BoxWhisker((a, b, np.arange(25)), ["a", "b"], "d").opts(box_color="b")
        plot = bokeh_renderer.get_plot(box)
        source = plot.handles["vbar_1_source"]
        cmapper = plot.handles["box_color_color_mapper"]
        glyph = plot.handles["vbar_1_glyph"]
        assert_data_equal(source.data["box_color"], np.arange(5))
        assert isinstance(cmapper, LinearColorMapper)
        assert cmapper.low == 0
        assert cmapper.high == 4
        assert property_to_dict(glyph.fill_color) == {"field": "box_color", "transform": cmapper}

    def test_box_whisker_categorical_color_op(self):
        a = np.repeat(np.arange(5), 5)
        b = np.repeat(["A", "B", "C", "D", "E"], 5)
        box = hv.BoxWhisker((a, b, np.arange(25)), ["a", "b"], "d").opts(box_color="b")
        plot = bokeh_renderer.get_plot(box)
        source = plot.handles["vbar_1_source"]
        glyph = plot.handles["vbar_1_glyph"]
        cmapper = plot.handles["box_color_color_mapper"]
        np.testing.assert_array_equal(source.data["box_color"], b[::5])
        assert isinstance(cmapper, CategoricalColorMapper)
        assert cmapper.factors == ["A", "B", "C", "D", "E"]
        assert property_to_dict(glyph.fill_color) == {"field": "box_color", "transform": cmapper}

    def test_box_whisker_alpha_op(self):
        a = np.repeat(np.arange(5), 5)
        b = np.repeat(np.arange(5) / 10.0, 5)
        box = hv.BoxWhisker((a, b, np.arange(25)), ["a", "b"], "d").opts(box_alpha="b")
        plot = bokeh_renderer.get_plot(box)
        source = plot.handles["vbar_1_source"]
        glyph = plot.handles["vbar_1_glyph"]
        assert_data_equal(source.data["box_alpha"], np.arange(5) / 10.0)
        assert property_to_dict(glyph.fill_alpha) == {"field": "box_alpha"}

    def test_box_whisker_line_width_op(self):
        a = np.repeat(np.arange(5), 5)
        b = np.repeat(np.arange(5), 5)
        box = hv.BoxWhisker((a, b, np.arange(25)), ["a", "b"], "d").opts(box_line_width="b")
        plot = bokeh_renderer.get_plot(box)
        source = plot.handles["vbar_1_source"]
        glyph = plot.handles["vbar_1_glyph"]
        assert_data_equal(source.data["box_line_width"], np.arange(5))
        assert property_to_dict(glyph.line_width) == {"field": "box_line_width"}

    def test_box_whisker_legend_no_duplicates(self, rng):
        values = rng.uniform(10, 20, size=100)
        names = rng.choice(["A", "B", "C"], size=100)
        box = hv.BoxWhisker((names, values), "name", "value").opts(
            box_color="name", cmap="Set1", show_legend=True
        )
        plot = bokeh_renderer.get_plot(box)
        legend_items = plot.state.legend[0].items
        legend_labels = [item.label.field for item in legend_items]

        assert len(legend_labels) == len(set(legend_labels))

    def test_box_whisker_ndoverlay_legend(self):
        box1 = hv.BoxWhisker([(1, 2), (1, 4)], "DUT", "y")
        box2 = hv.BoxWhisker([(2, 9), (2, 12)], "DUT", "y")
        overlay = hv.NdOverlay({"box1": box1, "box2": box2}).opts(
            hv.opts.BoxWhisker(show_legend=True)
        )
        plot = bokeh_renderer.get_plot(overlay)
        assert len(plot.state.legend) == 1
        legend_items = plot.state.legend[0].items
        assert [item.label.value for item in legend_items] == ["box1", "box2"]
        # Each legend entry should include both box halves and whiskers (not only the top VBar)
        assert all(len(item.renderers) > 1 for item in legend_items)
