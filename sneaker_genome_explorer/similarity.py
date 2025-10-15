from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from annoy import AnnoyIndex

from .config import EmbeddingConfig, SimilarityConfig
from .embedding import EmbeddingExtractor


def _load_embeddings(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def build_similarity_index(config: SimilarityConfig) -> Path:
    cfg = config
    bundle = _load_embeddings(cfg.embeddings_path)
    embeddings = bundle["embeddings"].astype(np.float32)

    dim = embeddings.shape[1]
    index = AnnoyIndex(dim, metric="angular")
    for idx, vector in enumerate(embeddings):
        index.add_item(idx, vector.tolist())
    index.build(cfg.n_trees)
    index.save(str(cfg.index_path))

    metadata_path = cfg.embeddings_path.with_suffix(".metadata.csv")
    if metadata_path.exists():
        metadata = pd.read_csv(metadata_path)
    else:
        metadata = pd.DataFrame(
            {
                "path": bundle["paths"].astype(str),
                "label": bundle["labels"].astype(str),
                "brand": bundle["brands"].astype(str),
                "model": bundle["models"].astype(str),
                "class_id": bundle["class_ids"].astype(int),
            }
        )

    metadata.insert(0, "embedding_idx", range(len(metadata)))

    cluster_df = None
    if cfg.include_clusters:
        cluster_path = cfg.cluster_csv
        if cluster_path is None:
            candidate = cfg.index_path.with_name("cluster_results.csv")
            if candidate.exists():
                cluster_path = candidate
        if cluster_path and Path(cluster_path).exists():
            cluster_df = pd.read_csv(cluster_path)
            cluster_cols = [
                "path",
                "cluster_id",
                "proj_x",
                "proj_y",
                "embedding_dim",
            ]
            cluster_df = cluster_df[cluster_cols]
            metadata = metadata.merge(
                cluster_df, on="path", how="left", suffixes=("", "_cluster")
            )

    metadata.to_csv(cfg.metadata_path, index=False)
    meta_summary = {
        "config": asdict(cfg),
        "num_items": int(len(metadata)),
        "dimension": int(dim),
        "has_clusters": cluster_df is not None,
    }
    cfg.metadata_path.with_suffix(".json").write_text(
        json.dumps(meta_summary, indent=2, default=str)
    )
    return cfg.index_path


class SneakerSimilarityEngine:
    """Utility for running nearest-neighbour queries on the sneaker index."""

    def __init__(
        self,
        embeddings_path: Path,
        index_path: Path,
        metadata_csv: Path | None = None,
        device: str | None = None,
    ) -> None:
        self.embeddings_path = Path(embeddings_path).expanduser()
        self.index_path = Path(index_path).expanduser()
        self.metadata_csv = (
            Path(metadata_csv).expanduser()
            if metadata_csv is not None
            else self.embeddings_path.with_suffix(".metadata.csv")
        )

        bundle = _load_embeddings(self.embeddings_path)
        self.embeddings = bundle["embeddings"].astype(np.float32)
        self.paths = bundle["paths"].astype(str)
        self.labels = bundle["labels"].astype(str)
        self.brands = bundle["brands"].astype(str)
        self.models = bundle["models"].astype(str)
        self.class_ids = bundle["class_ids"].astype(int)
        self.model_name = str(bundle["model_name"])
        self.pretrained = str(bundle["pretrained"])
        self.dim = int(self.embeddings.shape[1])

        self.index = AnnoyIndex(self.dim, metric="angular")
        self.index.load(str(self.index_path))

        self.metadata = None
        if self.metadata_csv.exists():
            self.metadata = pd.read_csv(self.metadata_csv)

        dummy_config = EmbeddingConfig(
            data_root=Path("."),
            output_path=Path("artifacts/.tmp_embeddings.npz"),
            model_name=self.model_name,
            pretrained=self.pretrained,
            batch_size=1,
            device=device,
            force_overwrite=True,
        )
        self.encoder = EmbeddingExtractor(dummy_config)

    def _package_results(self, idxs: np.ndarray, distances: np.ndarray) -> pd.DataFrame:
        rows = []
        for rank, (idx, distance) in enumerate(zip(idxs, distances), start=1):
            row = {
                "rank": rank,
                "distance": float(distance),
                "path": self.paths[idx],
                "label": self.labels[idx],
                "brand": self.brands[idx],
                "model": self.models[idx],
                "class_id": int(self.class_ids[idx]),
                "embedding_idx": int(idx),
            }
            if self.metadata is not None:
                meta_row = self.metadata[self.metadata["embedding_idx"] == idx]
                if not meta_row.empty:
                    row.update({k: v for k, v in meta_row.iloc[0].to_dict().items() if k not in row})
            rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def _cosine_distances(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
        similarities = matrix @ vector
        similarities = np.clip(similarities, -1.0, 1.0)
        distances = 1.0 - similarities
        return distances

    def query_image(self, image_path: Path, top_k: int = 6) -> pd.DataFrame:
        vector = self.encoder.encode_single_image(Path(image_path))
        distances = self._cosine_distances(self.embeddings, vector)
        top_k = min(top_k, len(distances))
        nearest = np.argpartition(distances, top_k - 1)[:top_k]
        sorted_idxs = nearest[np.argsort(distances[nearest])]
        return self._package_results(sorted_idxs, distances[sorted_idxs])

    def query_by_index(self, idx: int, top_k: int = 6) -> pd.DataFrame:
        if idx < 0 or idx >= len(self.embeddings):
            raise IndexError(f"Index {idx} out of bounds for embeddings with length {len(self.embeddings)}")
        query = self.embeddings[idx]
        distances = self._cosine_distances(self.embeddings, query)
        top_k = min(top_k, len(distances))
        nearest = np.argpartition(distances, top_k - 1)[:top_k]
        sorted_idxs = nearest[np.argsort(distances[nearest])]
        return self._package_results(sorted_idxs, distances[sorted_idxs])
