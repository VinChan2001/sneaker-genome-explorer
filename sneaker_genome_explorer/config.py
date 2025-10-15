from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass(slots=True)
class EmbeddingConfig:
    """Configuration for generating sneaker embeddings."""

    data_root: Path
    output_path: Path = Path("artifacts/embeddings.npz")
    model_name: str = "ViT-B-32"
    pretrained: str = "laion2b_s34b_b79k"
    batch_size: int = 32
    num_workers: int = 4
    device: Optional[str] = None
    normalize: bool = True
    force_overwrite: bool = False

    def __post_init__(self) -> None:
        self.data_root = Path(self.data_root).expanduser().resolve()
        self.output_path = Path(self.output_path).expanduser()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)


@dataclass(slots=True)
class ClusteringConfig:
    """Configuration for clustering sneaker embeddings."""

    embeddings_path: Path
    output_path: Path = Path("artifacts/cluster_results.csv")
    n_clusters: int = 20
    perplexity: float = 30.0
    random_state: int = 42
    max_iter: int = 1000
    use_umap: bool = False

    def __post_init__(self) -> None:
        self.embeddings_path = Path(self.embeddings_path).expanduser()
        self.output_path = Path(self.output_path).expanduser()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)


@dataclass(slots=True)
class SimilarityConfig:
    """Configuration for building a similarity index."""

    embeddings_path: Path
    index_path: Path = Path("artifacts/sneaker_annoy.index")
    metadata_path: Path = Path("artifacts/sneaker_metadata.csv")
    cluster_csv: Optional[Path] = None
    n_trees: int = 50
    include_clusters: bool = True

    def __post_init__(self) -> None:
        self.embeddings_path = Path(self.embeddings_path).expanduser()
        self.index_path = Path(self.index_path).expanduser()
        self.metadata_path = Path(self.metadata_path).expanduser()
        if self.cluster_csv is not None:
            self.cluster_csv = Path(self.cluster_csv).expanduser()
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)


@dataclass(slots=True)
class GradCAMConfig:
    """Configuration for generating Grad-CAM saliency maps."""

    output_dir: Path = Path("artifacts/explanations")
    layer: str = "layer4"
    image_size: int = 224
    device: Optional[str] = None
    save_overlay: bool = True
    alpha: float = 0.45

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir).expanduser()
        self.output_dir.mkdir(parents=True, exist_ok=True)


@dataclass(slots=True)
class VizConfig:
    """Configuration for creating interactive exploration dashboards."""

    cluster_csv: Path
    output_html: Path = Path("artifacts/sneaker_map.html")
    title: str = "Sneaker Genome Explorer"
    color_by: str = "cluster_id"
    hover_cols: tuple[str, ...] = field(
        default_factory=lambda: ("label", "brand", "model", "path", "cluster_id")
    )

    def __post_init__(self) -> None:
        self.cluster_csv = Path(self.cluster_csv).expanduser()
        self.output_html = Path(self.output_html).expanduser()
        self.output_html.parent.mkdir(parents=True, exist_ok=True)
