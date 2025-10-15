from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
import open_clip
import torch
from PIL import Image
from tqdm import tqdm

from .config import EmbeddingConfig
from .data import build_metadata_frame, iter_sneaker_records


def _batch_iter(sequence: Sequence[Path], batch_size: int) -> Iterator[list[Path]]:
    current: list[Path] = []
    for item in sequence:
        current.append(item)
        if len(current) == batch_size:
            yield current
            current = []
    if current:
        yield current


class EmbeddingExtractor:
    """Extract image embeddings for the sneaker dataset using OpenCLIP."""

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.device = torch.device(
            config.device
            if config.device
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            config.model_name,
            pretrained=config.pretrained,
        )
        self.model.eval().to(self.device)

    def _encode_paths(self, paths: Sequence[Path]) -> np.ndarray:
        images = []
        for path in paths:
            image = Image.open(path).convert("RGB")
            tensor = self.preprocess(image)
            images.append(tensor)
        batch = torch.stack(images, dim=0).to(self.device)
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=self.device.type == "cuda"):
            features = self.model.encode_image(batch)
        if self.config.normalize:
            features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy()

    def extract(self) -> Path:
        cfg = self.config
        output_path = cfg.output_path
        if output_path.exists() and not cfg.force_overwrite:
            raise FileExistsError(
                f"{output_path} already exists. Use force_overwrite=True to regenerate."
            )

        records = list(iter_sneaker_records(cfg.data_root))
        if not records:
            raise RuntimeError(f"No images found under {cfg.data_root}")

        metadata = build_metadata_frame(records)
        metadata["relative_path"] = metadata["path"].apply(
            lambda p: str(Path(p).relative_to(cfg.data_root))
        )

        embeddings: list[np.ndarray] = []
        paths = [Path(p) for p in metadata["path"]]
        total_batches = (len(paths) + cfg.batch_size - 1) // cfg.batch_size
        for batch_paths in tqdm(
            _batch_iter(paths, cfg.batch_size),
            desc="Embedding sneakers",
            total=total_batches,
        ):
            embeddings.append(self._encode_paths(batch_paths))

        embedding_matrix = np.concatenate(embeddings, axis=0)
        np.savez_compressed(
            output_path,
            embeddings=embedding_matrix.astype(np.float32),
            paths=np.array(metadata["path"], dtype=object),
            relative_paths=np.array(metadata["relative_path"], dtype=object),
            labels=np.array(metadata["label"], dtype=object),
            brands=np.array(metadata["brand"], dtype=object),
            models=np.array(metadata["model"], dtype=object),
            class_ids=np.array(metadata["class_id"], dtype=np.int32),
            model_name=np.array(cfg.model_name),
            pretrained=np.array(cfg.pretrained),
        )

        metadata_path = output_path.with_suffix(".metadata.csv")
        metadata.to_csv(metadata_path, index=False)
        config_path = output_path.with_suffix(".config.json")
        config_path.write_text(json.dumps(asdict(cfg), indent=2, default=str))

        return output_path

    def encode_single_image(self, image_path: Path) -> np.ndarray:
        return self._encode_paths([Path(image_path)])[0]


def generate_embeddings(config: EmbeddingConfig) -> Path:
    extractor = EmbeddingExtractor(config)
    return extractor.extract()
