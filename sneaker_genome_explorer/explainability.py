from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torchvision import models
from torchvision.models.feature_extraction import create_feature_extractor

from .config import GradCAMConfig


def _resnet_preprocess(image_size: int):
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    preprocess = weights.transforms()
    return preprocess, weights.meta["categories"]


class GradCAMGenerator:
    """Generate Grad-CAM heatmaps for sneaker images using ResNet50."""

    def __init__(self, config: GradCAMConfig):
        self.config = config
        self.device = torch.device(
            config.device
            if config.device
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.preprocess, self.categories = _resnet_preprocess(config.image_size)

        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        return_nodes = {
            config.layer: "target_layer",
            "fc": "logits",
        }
        self.model = create_feature_extractor(model, return_nodes=return_nodes).to(
            self.device
        )
        self.model.eval()

    def _tensorize(self, image_path: Path) -> torch.Tensor:
        image = Image.open(image_path).convert("RGB")
        return self.preprocess(image).unsqueeze(0).to(self.device)

    def _decode_prediction(self, logits: torch.Tensor, class_idx: int) -> str:
        if 0 <= class_idx < len(self.categories):
            return self.categories[class_idx]
        return f"class_{class_idx}"

    def generate(
        self,
        image_path: Path,
        class_idx: Optional[int] = None,
        output_path: Optional[Path] = None,
    ) -> dict[str, Path | str | float | int]:
        cfg = self.config
        image_path = Path(image_path).expanduser()
        tensor = self._tensorize(image_path)
        tensor.requires_grad_(True)

        with torch.enable_grad():
            outputs = self.model(tensor)
            activations = outputs["target_layer"]
            logits = outputs["logits"]
            activations.retain_grad()

            if class_idx is None:
                class_idx = int(logits.argmax(dim=1))

            score = logits[0, class_idx]
            self.model.zero_grad(set_to_none=True)
            score.backward()

            feature_grads = activations.grad

        if feature_grads is None:
            raise RuntimeError("Expected gradients for target layer, got None.")

        pooled_grads = feature_grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((pooled_grads * activations).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(
            cam, size=tensor.shape[-2:], mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        original = Image.open(image_path).convert("RGB")
        orig_array = np.array(original).astype(np.float32)

        heatmap_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(
            original.size, resample=Image.BILINEAR
        )
        heatmap_norm = np.array(heatmap_img).astype(np.float32) / 255.0
        if heatmap_norm.ndim == 2:
            heatmap_norm = np.expand_dims(heatmap_norm, axis=-1)

        heatmap = np.zeros_like(orig_array)
        heatmap[..., 0] = heatmap_norm[..., 0] * 255
        heatmap[..., 1] = heatmap_norm[..., 0] * 80
        heatmap[..., 2] = heatmap_norm[..., 0] * 40

        overlay = (cfg.alpha * heatmap + (1 - cfg.alpha) * orig_array).clip(0, 255)
        overlay_img = Image.fromarray(overlay.astype(np.uint8))

        if output_path is None:
            filename = image_path.stem + "_gradcam.png"
            output_path = cfg.output_dir / filename
        else:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

        overlay_img.save(output_path)

        class_name = self._decode_prediction(logits.squeeze(), class_idx)
        metadata = {
            "input": str(image_path),
            "output": str(output_path),
            "class_idx": int(class_idx),
            "class_name": class_name,
            "config": asdict(cfg),
        }
        meta_path = output_path.with_suffix(".json")
        meta_path.write_text(json.dumps(metadata, indent=2, default=str))

        if cfg.save_overlay:
            heatmap_path = output_path.with_suffix(".heatmap.npy")
            np.save(heatmap_path, heatmap_norm[..., 0].astype(np.float32))

        return metadata


def generate_gradcam(config: GradCAMConfig, image_path: Path) -> dict[str, Path | str]:
    generator = GradCAMGenerator(config)
    return generator.generate(image_path)
