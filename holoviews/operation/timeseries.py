from __future__ import annotations

import numpy as np
import param

from ..core import Element, Operation
from ..core.data import PandasInterface
from ..core.util import _PANDAS_FUNC_LOOKUP
from ..element import Scatter


class RollingBase(param.Parameterized):
    """Parameters shared between `rolling` and `rolling_outlier_std`."""

    center = param.Boolean(
        default=True,
        doc="""
        Whether to set the x-coordinate at the center or right edge
        of the window.""",
    )

    min_periods = param.Integer(
        default=None,
        allow_None=True,
        doc="""
        Minimum number of observations in window required to have a
        value (otherwise result is NaN).""",
    )

    rolling_window = param.Integer(
        default=10,
        doc="The window size over which to operate.",
    )

    def _roll_kwargs(self):
        return {
            "window": self.p.rolling_window,
            "center": self.p.center,
            "min_periods": self.p.min_periods,
        }


class rolling(Operation, RollingBase):
    """Applies a function over a rolling window."""

    window_type = param.Selector(
        default=None,
        allow_None=True,
        objects=[
            "boxcar",
            "triang",
            "blackman",
            "hamming",
            "bartlett",
            "parzen",
            "bohman",
            "blackmanharris",
            "nuttall",
            "barthann",
            "kaiser",
            "gaussian",
            "general_gaussian",
            "slepian",
        ],
        doc="The shape of the window to apply",
    )

    function = param.Callable(
        default=np.mean,
        doc="The function to apply over the rolling window.",
    )

    def _process_layer(self, element, key=None):
        xdim = element.kdims[0].name
        dims = [d.name for d in element.dimensions()]
        df = PandasInterface.as_dframe(element)[dims]
        df = df.set_index(xdim).rolling(win_type=self.p.window_type, **self._roll_kwargs())
        method = _PANDAS_FUNC_LOOKUP.get(self.p.function)
        if self.p.window_type is not None:
            if self.p.function not in (np.mean, np.sum):
                raise ValueError(
                    "Rolling window function only supports "
                    "mean and sum when custom window_type is supplied"
                )
            rolled = getattr(df, method)()
        elif self.p.min_periods is None and method in (
            "sum",
            "mean",
            "median",
            "min",
            "max",
            "std",
            "var",
        ):
            kwargs = {"ddof": 0} if method in ("std", "var") else {}
            rolled = getattr(df, method)(**kwargs)
        else:
            rolled = df.apply(self.p.function, raw=True)
        return element.clone(rolled.reset_index())

    def _process(self, element, key=None):
        return element.map(self._process_layer, Element)


class resample(Operation):
    """Resamples a timeseries of dates with a frequency and function."""

    closed = param.Selector(
        default=None,
        objects=["left", "right"],
        doc="Which side of bin interval is closed",
        allow_None=True,
    )

    function = param.Callable(
        default=np.mean,
        doc="Function for computing new values out of existing ones.",
    )

    label = param.Selector(
        default="right",
        doc="The bin edge to label the bin with.",
    )

    rule = param.String(
        default="D",
        doc="A string representing the time interval over which to apply the resampling",
    )

    def _process_layer(self, element, key=None):
        dims = [d.name for d in element.dimensions()]
        df = PandasInterface.as_dframe(element)[dims]
        xdim = element.kdims[0].name
        resample_kwargs = {"rule": self.p.rule, "label": self.p.label, "closed": self.p.closed}
        df = df.set_index(xdim).resample(**resample_kwargs)
        fn = _PANDAS_FUNC_LOOKUP.get(self.p.function, self.p.function)
        return element.clone(df.apply(fn).reset_index())

    def _process(self, element, key=None):
        return element.map(self._process_layer, Element)


class rolling_outlier_std(Operation, RollingBase):
    """Detect outliers using the standard deviation within a rolling window.

    Outliers are the array elements outside `sigma` standard deviations from
    the smoothed trend line, as calculated from the trend line residuals.

    The rolling window is controlled by parameters shared with the
    `rolling` operation via the base class RollingBase, to make it
    simpler to use the same settings for both.

    """

    sigma = param.Number(
        default=2.0,
        doc="Minimum sigma before a value is considered an outlier.",
    )

    def _process_layer(self, element, key=None):
        # convert element to DataFrame
        df = PandasInterface.as_dframe(element)
        xdim = element.kdims[0].name
        vdim = element.vdims[0].name
        df = df.set_index(xdim)
        # rolling mean of the signal
        avg = df[vdim].rolling(**self._roll_kwargs()).mean()
        residual = df[vdim] - avg
        # rolling std of residuals
        std = residual.rolling(**self._roll_kwargs()).std()
        with np.errstate(invalid="ignore"):
            outliers = np.abs(residual) > (std * self.p.sigma)
        # filter DataFrame to outliers only
        outlier_df = df[outliers].reset_index()
        return element.clone(outlier_df, new_type=Scatter)

    def _process(self, element, key=None):
        return element.map(self._process_layer, Element)
