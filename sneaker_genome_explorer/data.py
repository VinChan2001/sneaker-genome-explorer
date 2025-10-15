from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import pandas as pd


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(slots=True)
class SneakerRecord:
    """Represents a single sneaker image and its metadata."""

    path: Path
    label: str
    brand: str
    model: str
    class_id: int

    def to_dict(self) -> dict[str, str | int]:
        return {
            "path": str(self.path),
            "label": self.label,
            "brand": self.brand,
            "model": self.model,
            "class_id": self.class_id,
        }


def _canonicalize_model(raw: str) -> str:
    return raw.replace("_", " ").replace("-", " ").strip().title()


def _parse_label(class_folder: str) -> tuple[str, str]:
    parts = class_folder.split("_", 1)
    if len(parts) == 1:
        return parts[0].title(), ""
    brand = parts[0].title()
    model = _canonicalize_model(parts[1])
    return brand, model


def iter_sneaker_records(
    data_root: Path, extensions: Sequence[str] | None = None
) -> Iterator[SneakerRecord]:
    """Yield SneakerRecord objects for all images under ``data_root``."""
    extensions = tuple(e.lower() for e in (extensions or IMAGE_EXTENSIONS))
    data_root = Path(data_root)

    class_folders = sorted(
        path
        for path in data_root.glob("*")
        if path.is_dir() and not path.name.startswith(".")
    )

    for class_id, class_dir in enumerate(class_folders):
        brand, model = _parse_label(class_dir.name)
        label = class_dir.name
        for image_path in sorted(class_dir.rglob("*")):
            if image_path.suffix.lower() not in extensions:
                continue
            yield SneakerRecord(
                path=image_path,
                label=label,
                brand=brand,
                model=model,
                class_id=class_id,
            )


def build_metadata_frame(records: Iterable[SneakerRecord]) -> pd.DataFrame:
    """Convert a sequence of SneakerRecord objects into a DataFrame."""
    rows = [record.to_dict() for record in records]
    return pd.DataFrame(rows)


def save_metadata(metadata: pd.DataFrame, output_path: Path) -> None:
    """Persist metadata both as CSV and JSON (for lighter-weight usage)."""
    output_path = Path(output_path)
    metadata.to_csv(output_path, index=False)
    json_path = output_path.with_suffix(".json")
    json_path.write_text(metadata.to_json(orient="records", indent=2))
