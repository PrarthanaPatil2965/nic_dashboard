"""Consistent visual identity: SSA = cyan/teal, HHO = amber/orange."""
SSA_COLOR = "#22d3ee"
HHO_COLOR = "#fb923c"
ALGO_COLORS = {"SSA": SSA_COLOR, "HHO": HHO_COLOR}
FOOD_COLOR = "#fde047"
STRATEGY_COLORS = {0: "#a78bfa", 1: "#c084fc", 2: "#4ade80", 3: "#f87171", 4: "#facc15", 5: "#fb7185", -1: "#64748b"}
BG = "#0b1020"
PANEL = "#131a2e"
GRID = "#26304d"
TEXT = "#e5e9f5"


def style(fig, title=None, height=420, xtitle=None, ytitle=None, legend=True):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=PANEL, plot_bgcolor=BG, height=height,
        font=dict(family="Inter, Segoe UI, sans-serif", color=TEXT, size=13),
        margin=dict(l=55, r=20, t=55 if title else 20, b=50), showlegend=legend,
        legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)"))
    if title:
        fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=16)))
    if xtitle is not None:
        fig.update_xaxes(title_text=xtitle)
    if ytitle is not None:
        fig.update_yaxes(title_text=ytitle)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig
