from __future__ import annotations

import sys
from io import BytesIO

import numpy as np
import panel as pn
import param
import pytest
from bokeh.io import curdoc
from bokeh.themes.theme import Theme
from panel.widgets import DiscreteSlider, FloatSlider, Player
from pyviz_comms import CommManager

import holoviews as hv
from holoviews.plotting import Renderer
from holoviews.plotting.bokeh import BokehRenderer
from holoviews.streams import Stream


@pytest.mark.usefixtures("bokeh_backend")
class BokehRendererTest:
    def setup_method(self):
        self.image1 = hv.Image(np.array([[0, 1], [2, 3]]), label="Image1")
        self.image2 = hv.Image(np.array([[1, 0], [4, -2]]), label="Image2")
        self.map1 = hv.HoloMap({1: self.image1, 2: self.image2}, label="TestMap")
        self.renderer = BokehRenderer.instance()
        self.nbcontext = Renderer.notebook_context
        self.comm_manager = Renderer.comm_manager
        with param.logging_level("ERROR"):
            Renderer.notebook_context = False
            Renderer.comm_manager = CommManager

    def teardown_method(self):
        with param.logging_level("ERROR"):
            Renderer.notebook_context = self.nbcontext
            Renderer.comm_manager = self.comm_manager

    def test_save_html(self):
        bytesio = BytesIO()
        self.renderer.save(self.image1, bytesio)

    def test_render_get_plot_server_doc(self):
        renderer = self.renderer.instance(mode="server")
        plot = renderer.get_plot(self.image1)
        assert plot.document is curdoc()

    def test_get_size_single_plot(self):
        plot = self.renderer.get_plot(self.image1)
        w, h = self.renderer.get_size(plot)
        assert (w, h) == (300, 300)

    def test_get_size_row_plot(self):
        plot = self.renderer.get_plot(self.image1 + self.image2)
        w, h = self.renderer.get_size(plot)
        assert (w, h) == (600, 300)

    def test_get_size_column_plot(self):
        plot = self.renderer.get_plot((self.image1 + self.image2).cols(1))
        w, h = self.renderer.get_size(plot)
        assert (w, h) == (300, 600)

    def test_get_size_grid_plot(self):
        grid = hv.GridSpace({(i, j): self.image1 for i in range(3) for j in range(3)})
        plot = self.renderer.get_plot(grid)
        w, h = self.renderer.get_size(plot)
        assert (w, h) == (446, 437)

    def test_get_size_table(self):
        table = hv.Table(range(10), kdims=["x"])
        plot = self.renderer.get_plot(table)
        w, h = self.renderer.get_size(plot)
        assert (w, h) == (400, 300)

    def test_get_size_tables_in_layout(self):
        table = hv.Table(range(10), kdims=["x"])
        plot = self.renderer.get_plot(table + table)
        w, h = self.renderer.get_size(plot)
        assert (w, h) == (800, 300)

    def test_theme_rendering(self):
        attrs = {"figure": {"outline_line_color": "#444444"}}
        theme = Theme(json={"attrs": attrs})
        self.renderer.theme = theme
        plot = self.renderer.get_plot(hv.Curve([]))
        self.renderer.components(plot, "html")
        assert plot.state.outline_line_color == "#444444"

    @pytest.mark.parametrize("key", ["Plot", "Figure", "figure"])
    def test_render_applies_theme_plot_and_title_attrs(self, key):
        from bokeh.document import Document

        theme = Theme(
            json={
                "attrs": {
                    key: {
                        "background_fill_color": "#112233",
                        "border_fill_color": "#223344",
                        "outline_line_color": "#445566",
                        "outline_line_alpha": 0.5,
                    },
                    "Title": {"text_color": "#abcdef"},
                }
            }
        )
        self.renderer.theme = theme
        fig = self.renderer.get_plot_state(hv.Curve([1, 2, 3]).opts(title="Themed"))
        assert fig.background_fill_color == "#112233"
        assert fig.border_fill_color == "#223344"
        assert fig.outline_line_color == "#445566"
        assert fig.outline_line_alpha == 0.5
        assert fig.title.text_color == "#abcdef"

        # Attaching to a new Document with default theme preserves rendered theme colors
        doc = Document()
        doc.add_root(fig)
        assert fig.background_fill_color == "#112233"
        assert fig.border_fill_color == "#223344"

    def test_render_theme_respects_explicit_bgcolor_and_show_frame(self):
        self.renderer.theme = "dark_minimal"
        themed = self.renderer.get_plot_state(hv.Curve([1, 2, 3]))
        assert themed.background_fill_color != "#ffffff"

        overridden = self.renderer.get_plot_state(
            hv.Curve([1, 2, 3]).opts(bgcolor="red", show_frame=False)
        )
        assert overridden.background_fill_color == "red"
        assert overridden.outline_line_alpha == 0

    @pytest.mark.skipif(sys.platform == "linux", reason="2025-03: Flaky test on Linux")
    def test_render_to_png(self):
        pytest.importorskip("selenium")
        curve = hv.Curve([])
        renderer = BokehRenderer.instance(fig="png")
        png, info = renderer(curve)
        assert isinstance(png, bytes)
        assert info["file-ext"] == "png"

    def test_render_static(self):
        curve = hv.Curve([])
        obj, _ = self.renderer._validate(curve, None)
        assert isinstance(obj, pn.pane.HoloViews)
        assert obj.center is True
        assert obj.renderer is self.renderer
        assert obj.backend == "bokeh"

    def test_render_holomap_individual(self):
        hmap = hv.HoloMap({i: hv.Curve([1, 2, i]) for i in range(5)})
        obj, _ = self.renderer._validate(hmap, None)
        assert isinstance(obj, pn.pane.HoloViews)
        assert obj.center is True
        assert obj.widget_location == "right"
        assert obj.widget_type == "individual"
        widgets = obj.layout.select(DiscreteSlider)
        assert len(widgets) == 1
        slider = widgets[0]
        assert slider.options == {str(i): i for i in range(5)}

    def test_render_holomap_embedded(self):
        hmap = hv.HoloMap({i: hv.Curve([1, 2, i]) for i in range(5)})
        data, _ = self.renderer.components(hmap)
        assert 'State"' in data["text/html"]

    def test_render_holomap_not_embedded(self):
        hmap = hv.HoloMap({i: hv.Curve([1, 2, i]) for i in range(5)})
        data, _ = self.renderer.instance(widget_mode="live").components(hmap)
        assert 'State"' not in data["text/html"]

    def test_render_holomap_scrubber(self):
        hmap = hv.HoloMap({i: hv.Curve([1, 2, i]) for i in range(5)})
        obj, _ = self.renderer._validate(hmap, "scrubber")
        assert isinstance(obj, pn.pane.HoloViews)
        assert obj.center is True
        assert obj.widget_location == "bottom"
        assert obj.widget_type == "scrubber"
        widgets = obj.layout.select(Player)
        assert len(widgets) == 1
        player = widgets[0]
        assert player.start == 0
        assert player.end == 4

    def test_render_holomap_scrubber_fps(self):
        hmap = hv.HoloMap({i: hv.Curve([1, 2, i]) for i in range(5)})
        obj, _ = self.renderer.instance(fps=2)._validate(hmap, "scrubber")
        assert isinstance(obj, pn.pane.HoloViews)
        widgets = obj.layout.select(Player)
        assert len(widgets) == 1
        player = widgets[0]
        assert player.interval == 500

    def test_render_holomap_individual_widget_position(self):
        hmap = hv.HoloMap({i: hv.Curve([1, 2, i]) for i in range(5)})
        obj, _ = self.renderer.instance(widget_location="top")._validate(hmap, None)
        assert isinstance(obj, pn.pane.HoloViews)
        assert obj.center is True
        assert obj.widget_location == "top"
        assert obj.widget_type == "individual"

    @pytest.mark.filterwarnings("ignore:Attempted to send message over Jupyter Comm")
    def test_render_dynamicmap_with_dims(self):
        dmap = hv.DynamicMap(lambda y: hv.Curve([1, 2, y]), kdims=["y"]).redim.range(y=(0.1, 5))
        obj, _ = self.renderer._validate(dmap, None)
        self.renderer.components(obj)
        [(plot, _pane)] = obj._plots.values()
        cds = plot.handles["cds"]

        assert cds.data["y"][2] == 0.1
        slider = obj.layout.select(FloatSlider)[0]
        slider.value = 3.1
        assert cds.data["y"][2] == 3.1

    @pytest.mark.filterwarnings("ignore:Attempted to send message over Jupyter Comm")
    def test_render_dynamicmap_with_stream(self):
        stream = Stream.define("Custom", y=2)()
        dmap = hv.DynamicMap(lambda y: hv.Curve([1, 2, y]), kdims=["y"], streams=[stream])
        obj, _ = self.renderer._validate(dmap, None)
        self.renderer.components(obj)
        [(plot, _pane)] = obj._plots.values()
        cds = plot.handles["cds"]

        assert cds.data["y"][2] == 2
        stream.event(y=3)
        assert cds.data["y"][2] == 3

    @pytest.mark.filterwarnings("ignore:Attempted to send message over Jupyter Comm")
    def test_render_dynamicmap_with_stream_dims(self):
        stream = Stream.define("Custom", y=2)()
        dmap = hv.DynamicMap(
            lambda x, y: hv.Curve([x, 1, y]), kdims=["x", "y"], streams=[stream]
        ).redim.values(x=[1, 2, 3])
        obj, _ = self.renderer._validate(dmap, None)
        self.renderer.components(obj)
        [(plot, _pane)] = obj._plots.values()
        cds = plot.handles["cds"]

        assert cds.data["y"][2] == 2
        stream.event(y=3)
        assert cds.data["y"][2] == 3

        assert cds.data["y"][0] == 1
        slider = obj.layout.select(DiscreteSlider)[0]
        slider.value = 3
        assert cds.data["y"][0] == 3
