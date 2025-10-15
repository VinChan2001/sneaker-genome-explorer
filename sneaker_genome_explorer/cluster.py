from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

from .config import ClusteringConfig


def _load_embeddings(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def cluster_embeddings(config: ClusteringConfig) -> Path:
    cfg = config
    bundle = _load_embeddings(cfg.embeddings_path)
    embeddings = bundle["embeddings"]
    metadata = pd.DataFrame(
        {
            "path": bundle["paths"].astype(str),
            "relative_path": bundle["relative_paths"].astype(str),
            "label": bundle["labels"].astype(str),
            "brand": bundle["brands"].astype(str),
            "model": bundle["models"].astype(str),
            "class_id": bundle["class_ids"].astype(int),
        }
    )

    kmeans = KMeans(
        n_clusters=cfg.n_clusters,
        random_state=cfg.random_state,
        n_init="auto",
    )
    cluster_ids = kmeans.fit_predict(embeddings)
    metadata["cluster_id"] = cluster_ids

    if cfg.use_umap:
        import umap  # Deferred import

        reducer = umap.UMAP(
            n_components=2,
            metric="cosine",
            random_state=cfg.random_state,
        )
        embedding_2d = reducer.fit_transform(embeddings)
        method = "umap"
    else:
        reducer = TSNE(
            n_components=2,
            metric="cosine",
            perplexity=cfg.perplexity,
            max_iter=cfg.max_iter,
            random_state=cfg.random_state,
        )
        embedding_2d = reducer.fit_transform(embeddings)
        method = "tsne"

    metadata["proj_x"] = embedding_2d[:, 0]
    metadata["proj_y"] = embedding_2d[:, 1]
    metadata["embedding_dim"] = embeddings.shape[1]

    metadata.to_csv(cfg.output_path, index=False)

    summary = {
        "config": asdict(cfg),
        "projection_method": method,
        "cluster_counts": metadata["cluster_id"].value_counts().to_dict(),
        "inertia": float(kmeans.inertia_),
    }
    summary_path = cfg.output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, default=str))

    centers_path = cfg.output_path.with_suffix(".centers.npy")
    np.save(centers_path, kmeans.cluster_centers_)

    return cfg.output_path
