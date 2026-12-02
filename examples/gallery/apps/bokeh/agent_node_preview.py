"""Show a live HoloViews scientific preview in place of an agent node.

Run with ``bokeh serve --show agent_node_preview.py`` from this directory.
"""

import numpy as np
import panel as pn
import holoviews as hv
from holoviews.streams import Stream

hv.extension("bokeh")
pn.extension()

Compute = Stream.define("Compute", node=0, step=0)
compute = Compute()


def computation_preview(node, step):
    """Return a small scientific view for the selected node's calculation."""
    x = np.linspace(0, 10, 200)
    if node == 0:
        y = np.exp(-x / (2 + step))
        return hv.Curve((x, y), "Iteration", "Residual", label="Convergence").opts(
            width=360, height=220, tools=["hover"], ylim=(0, 1.05)
        )
    if node == 1:
        y = np.sin(x * (0.5 + step / 10))
        return hv.Curve((x, y), "Time", "Amplitude", label="Signal").opts(
            width=360, height=220, tools=["hover"]
        )
    y = np.exp(-((x - (5 + step / 10)) ** 2) / 2)
    return hv.Curve((x, y), "Position", "Density", label="Distribution").opts(
        width=360, height=220, tools=["hover"]
    )


preview = hv.DynamicMap(
    computation_preview,
    streams=[compute],
    kdims=[],
)

node_names = ["Optimizer", "Signal transform", "Density estimate"]
node_contents = []
node_cards = []
for name in node_names:
    content = pn.Column(pn.pane.Markdown("Ready — no preview is active."), height=250)
    node_contents.append(content)
    node_cards.append(
        pn.Card(content, title=name, width=390, collapsed=False, header_background="#172b4d")
    )

selector = pn.widgets.Select(name="Computation node", options=node_names)
run = pn.widgets.Button(name="Preview computation", button_type="primary")
step = 0
active_node = None


def toggle_preview(event):
    global active_node, step
    if active_node is not None:
        node_contents[active_node].objects = [
            pn.pane.Markdown("Ready — no preview is active.")
        ]
        active_node = None
        run.name = "Preview computation"
        return

    active_node = node_names.index(selector.value)
    step += 1
    compute.event(node=active_node, step=step)
    node_contents[active_node].objects = [preview]
    run.name = "Restore node"


run.on_click(toggle_preview)

app = pn.Column(
    pn.pane.Markdown(
        "# Agent node scientific preview\n"
        "Select a node to inspect its calculation. The HoloViews plot occupies "
        "the node body while the preview is active; click **Restore node** to "
        "return the original node content."
    ),
    pn.Row(selector, run),
    pn.Row(*node_cards),
    sizing_mode="stretch_width",
)

app.servable(title="Agent Node Scientific Preview")
