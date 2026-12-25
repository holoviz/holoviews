from ..core import HoloMap
from ..core.data import DataConversion, Dataset
from ..core.element import Element
from .annotation import (
    Annotation,
    Arrow,
    Div,
    HLine,
    HLines,
    HSpan,
    HSpans,
    Labels,
    Slope,
    Spline,
    Text,
    VectorizedAnnotation,
    VLine,
    VLines,
    VSpan,
    VSpans,
)
from .chart import (
    OHLC,
    Area,
    Bars,
    Chart,  # noqa: F401
    Curve,
    Donut,
    ErrorBars,
    Histogram,
    Scatter,
    Spikes,
    Spread,
    Waterfall,
)
from .chart3d import Path3D, Scatter3D, Surface, TriSurface
from .geom import Geometry, Points, Rectangles, Segments, VectorField
from .graphs import (
    Chord,
    EdgePaths,
    Graph,
    Nodes,
    TriMesh,
)
from .path import Bounds, Box, Contours, Dendrogram, Ellipse, Path, Polygons
from .raster import HSV, RGB, HeatMap, Image, ImageStack, QuadMesh, Raster
from .sankey import Sankey
from .stats import Bivariate, BoxWhisker, Distribution, HexTiles, Violin
from .tabular import ItemTable, Table
from .tiles import Tiles, stamen_sources, tile_sources
from .util import circular_layout


class ElementConversion(DataConversion):
    """ElementConversion is a subclass of DataConversion providing
    concrete methods to convert a Dataset to specific Element
    types.

    """

    def bars(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Bars | HoloMap:
        return self(Bars, kdims, vdims, groupby, **kwargs)

    def box(self, kdims=None, vdims=None, groupby=None, **kwargs) -> BoxWhisker | HoloMap:
        return self(BoxWhisker, kdims, vdims, groupby, **kwargs)

    def bivariate(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Bivariate | HoloMap:
        return self(Bivariate, kdims, vdims, groupby, **kwargs)

    def curve(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Curve | HoloMap:
        return self(Curve, kdims, vdims, groupby, **kwargs)

    def errorbars(self, kdims=None, vdims=None, groupby=None, **kwargs) -> ErrorBars | HoloMap:
        return self(ErrorBars, kdims, vdims, groupby, **kwargs)

    def distribution(self, dim=None, groupby=None, **kwargs) -> Distribution | HoloMap:
        if groupby is None:
            groupby = []
        if dim is None:
            if self._element.vdims:
                dim = self._element.vdims[0]
            else:
                raise ValueError(
                    "Must supply an explicit value dimension if no value dimensions are defined "
                )
        if groupby:
            reindexed = self._element.reindex(groupby, [dim])
            kwargs["kdims"] = dim
            kwargs["vdims"] = None
            return reindexed.groupby(groupby, HoloMap, Distribution, **kwargs)
        else:
            element = self._element
            params = dict(kdims=[element.get_dimension(dim)], label=element.label)
            if element.group != element.param["group"].default:
                params["group"] = element.group
            return Distribution((element.dimension_values(dim),), **dict(params, **kwargs))

    def donut(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Donut | HoloMap:
        return self(Donut, kdims, vdims, groupby, **kwargs)

    def heatmap(self, kdims=None, vdims=None, groupby=None, **kwargs) -> HeatMap | HoloMap:
        return self(HeatMap, kdims, vdims, groupby, **kwargs)

    def image(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Image | HoloMap:
        return self(Image, kdims, vdims, groupby, **kwargs)

    def points(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Points | HoloMap:
        return self(Points, kdims, vdims, groupby, **kwargs)

    def raster(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Raster:
        heatmap = self.heatmap(kdims, vdims, **kwargs)
        return Raster(heatmap.data, **self._element.param.values(onlychanged=True))

    def scatter(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Scatter | HoloMap:
        return self(Scatter, kdims, vdims, groupby, **kwargs)

    def scatter3d(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Scatter3D | HoloMap:
        return self(Scatter3D, kdims, vdims, groupby, **kwargs)

    def spikes(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Spikes | HoloMap:
        return self(Spikes, kdims, vdims, groupby, **kwargs)

    def spread(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Spread | HoloMap:
        return self(Spread, kdims, vdims, groupby, **kwargs)

    def surface(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Surface:
        heatmap = self.heatmap(kdims, vdims, **kwargs)
        return Surface(heatmap.data, **self._element.param.values(onlychanged=True))

    def trisurface(self, kdims=None, vdims=None, groupby=None, **kwargs) -> TriSurface | HoloMap:
        return self(TriSurface, kdims, vdims, groupby, **kwargs)

    def vectorfield(self, kdims=None, vdims=None, groupby=None, **kwargs) -> VectorField | HoloMap:
        return self(VectorField, kdims, vdims, groupby, **kwargs)

    def violin(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Violin | HoloMap:
        return self(Violin, kdims, vdims, groupby, **kwargs)

    def waterfall(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Waterfall | HoloMap:
        return self(Waterfall, kdims, vdims, groupby, **kwargs)

    def labels(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Labels | HoloMap:
        return self(Labels, kdims, vdims, groupby, **kwargs)

    def chord(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Chord | HoloMap:
        return self(Chord, kdims, vdims, groupby, **kwargs)

    def hextiles(self, kdims=None, vdims=None, groupby=None, **kwargs) -> HexTiles | HoloMap:
        return self(HexTiles, kdims, vdims, groupby, **kwargs)

    def area(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Area | HoloMap:
        return self(Area, kdims, vdims, groupby, **kwargs)

    def table(self, kdims=None, vdims=None, groupby=None, **kwargs) -> Table | HoloMap:
        return self(Table, kdims, vdims, groupby, **kwargs)


Dataset._conversion_interface = ElementConversion


__all__ = [
    "HSV",
    "OHLC",
    "RGB",
    "Annotation",
    "Area",
    "Arrow",
    "Bars",
    "Bivariate",
    "Bounds",
    "Box",
    "BoxWhisker",
    "Chord",
    "Contours",
    "Curve",
    "Dataset",
    "Dendrogram",
    "Distribution",
    "Div",
    "Donut",
    "EdgePaths",
    "Element",
    "Ellipse",
    "ErrorBars",
    "Geometry",
    "Graph",
    "HLine",
    "HLines",
    "HSpan",
    "HSpans",
    "HeatMap",
    "HexTiles",
    "Histogram",
    "Image",
    "ImageStack",
    "ItemTable",
    "Labels",
    "Nodes",
    "Path",
    "Path3D",
    "Points",
    "Polygons",
    "QuadMesh",
    "Raster",
    "Rectangles",
    "Sankey",
    "Scatter",
    "Scatter3D",
    "Segments",
    "Slope",
    "Spikes",
    "Spline",
    "Spread",
    "Surface",
    "Table",
    "Text",
    "Tiles",
    "TriMesh",
    "TriSurface",
    "VLine",
    "VLines",
    "VSpan",
    "VSpans",
    "VectorField",
    "VectorizedAnnotation",
    "Violin",
    "Waterfall",
    "circular_layout",
    "stamen_sources",
    "tile_sources",
]

elements_list = sorted(set(__all__) - {"stamen_sources", "tile_sources", "circular_layout"})
