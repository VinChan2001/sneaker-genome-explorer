from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px

from .config import VizConfig


def build_interactive_map(config: VizConfig) -> Path:
    cfg = config
    df = pd.read_csv(cfg.cluster_csv)

    hover_data = {col: True for col in cfg.hover_cols if col in df.columns}
    fig = px.scatter(
        df,
        x="proj_x",
        y="proj_y",
        color=cfg.color_by if cfg.color_by in df.columns else None,
        hover_data=hover_data,
        title=cfg.title,
        height=800,
    )
    fig.update_layout(
        template="plotly_white",
        legend=dict(itemsizing="constant"),
        xaxis_title="Projection X",
        yaxis_title="Projection Y",
    )

    cfg.output_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(cfg.output_html)
    return cfg.output_html
