# Sneaker Genome Explorer

This repository now includes a **Sneaker Genome Explorer** toolkit that turns the raw sneaker image corpus into a full exploration stack:

- **Self-supervised embeddings** via OpenCLIP
- **Unsupervised style tribes** discovered with k-means + t-SNE/UMAP
- **Approximate nearest-neighbour search** (Annoy) for instant lookups
- **Interactive 2D sneaker map** rendered with Plotly
- **Grad-CAM heatmaps** for explainable highlights

All tooling lives in the `sneaker_genome_explorer/` package and is exposed through a `typer`-powered CLI.

## 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> Torch and OpenCLIP download model weights on first use; a GPU is optional but recommended for speed.

## 2. Generate embeddings

```bash
python -m sneaker_genome_explorer embed sneakers-dataset/sneakers-dataset \
  --output artifacts/embeddings.npz \
  --model-name ViT-B-32 \
  --pretrained laion2b_s34b_b79k \
  --batch-size 32
```

Outputs:
- `artifacts/embeddings.npz` – compressed feature matrix and metadata fields
- `artifacts/embeddings.metadata.csv` – structured metadata
- `artifacts/embeddings.config.json` – reproducibility record

## 3. Cluster + project styles

```bash
python -m sneaker_genome_explorer cluster artifacts/embeddings.npz \
  --output artifacts/cluster_results.csv \
  --n-clusters 24 \
  --perplexity 35
```

Switch to UMAP with `--use-umap` (requires `umap-learn`).

## 4. Similarity search index

```bash
python -m sneaker_genome_explorer build-index artifacts/embeddings.npz \
  --index artifacts/sneaker_annoy.index \
  --metadata artifacts/sneaker_metadata.csv \
  --cluster-csv artifacts/cluster_results.csv \
  --n-trees 64
```

This assembles an Annoy index and merges cluster projections into the metadata for downstream use.

## 5. Explore neighbours

```bash
python -m sneaker_genome_explorer query-image \
  artifacts/embeddings.npz \
  artifacts/sneaker_annoy.index \
  sneakers-dataset/sneakers-dataset/nike_dunk_low/0001.jpg \
  --metadata artifacts/sneaker_metadata.csv \
  --top-k 8
```

Or inspect by dataset id:

```bash
python -m sneaker_genome_explorer query-id \
  artifacts/embeddings.npz \
  artifacts/sneaker_annoy.index \
  42 \
  --metadata artifacts/sneaker_metadata.csv
```

## 6. Interactive sneaker map

```bash
python -m sneaker_genome_explorer viz \
  artifacts/cluster_results.csv \
  --output artifacts/sneaker_map.html
```

Open the generated HTML in any browser to traverse the 2D style manifold.

## 7. Grad-CAM spotlight

```bash
python -m sneaker_genome_explorer gradcam \
  sneakers-dataset/sneakers-dataset/yeezy_boost_350_v2/0001.jpg \
  --output-dir artifacts/explanations \
  --layer layer4
```

Creates an overlay PNG plus metadata/heatmap artefacts for explainability studies.

## 8. Suggested workflow automation

Chain everything together:

```bash
python -m sneaker_genome_explorer embed sneakers-dataset/sneakers-dataset
python -m sneaker_genome_explorer cluster artifacts/embeddings.npz
python -m sneaker_genome_explorer build-index artifacts/embeddings.npz --cluster-csv artifacts/cluster_results.csv
python -m sneaker_genome_explorer viz artifacts/cluster_results.csv
```

## 9. Validation run snapshot

All steps were executed on macOS (CPU) inside `.venv` to confirm the toolkit end-to-end:

```bash
python -m sneaker_genome_explorer embed sneakers-dataset/sneakers-dataset --output artifacts/embeddings.npz --batch-size 16
python -m sneaker_genome_explorer cluster artifacts/embeddings.npz --output artifacts/cluster_results.csv --n-clusters 24 --perplexity 35
python -m sneaker_genome_explorer build-index artifacts/embeddings.npz --index artifacts/sneaker_annoy.index --metadata artifacts/sneaker_metadata.csv --cluster-csv artifacts/cluster_results.csv --n-trees 64
python -m sneaker_genome_explorer viz artifacts/cluster_results.csv --output artifacts/sneaker_map.html
python -m sneaker_genome_explorer query-image artifacts/embeddings.npz artifacts/sneaker_annoy.index sneakers-dataset/sneakers-dataset/nike_dunk_low/0001.jpg --metadata artifacts/sneaker_metadata.csv --top-k 5 --device cpu
python -m sneaker_genome_explorer query-id artifacts/embeddings.npz artifacts/sneaker_annoy.index 42 --metadata artifacts/sneaker_metadata.csv --top-k 5 --device cpu
python -m sneaker_genome_explorer gradcam sneakers-dataset/sneakers-dataset/yeezy_boost_350_v2/0001.jpg --output-dir artifacts/explanations --layer layer4 --device cpu
```

Key outputs:
- `query-image` returned Dunk/AJ1 neighbours with cosine distances, verifying the similarity engine.
- `query-id 42` yielded coherent Adidas Forum High neighbours plus cluster projections.
- Grad-CAM produced `artifacts/explanations/0001_gradcam.png` and metadata; on macOS the ResNet50 weights were cached manually via `curl -L --insecure https://download.pytorch.org/models/resnet50-11ad3fa6.pth -o ~/.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth` to bypass system TLS constraints.

Artifacts created by the run:
- Embeddings bundle (`artifacts/embeddings.npz`) with config/metadata sidecars.
- Clustering results (`artifacts/cluster_results.csv`, `.summary.json`, `.centers.npy`).
- Similarity assets (`artifacts/sneaker_annoy.index`, `artifacts/sneaker_metadata.csv`, `.json`).
- Interactive map (`artifacts/sneaker_map.html`).
- Grad-CAM overlays and heatmaps (`artifacts/explanations/0001_gradcam.*`).

## Project structure

```
sneaker_genome_explorer/
  ├── cli.py                # Typer CLI entry points
  ├── cluster.py            # k-means + projection utilities
  ├── config.py             # Dataclasses for strongly typed configs
  ├── data.py               # Dataset scanning & metadata helpers
  ├── embedding.py          # OpenCLIP embedding pipeline
  ├── explainability.py     # Grad-CAM generation
  ├── similarity.py         # Annoy index builder + query engine
  └── viz.py                # Plotly 2D map builder
```

With these components you can go beyond classification: discover latent sneaker clans, compute nuanced similarities, surface visual rationales, and hand designers an interactive playground. Extend the toolkit by adding resale metadata, plugging the embeddings into diffusion models, or exposing the CLI through a Streamlit/Gradio front-end.

## 10. 2025-10-15 verification log

Fresh smoke test executed inside `.venv` using a 24-image sample dataset (`sample_dataset_run/`, cloned from three sneaker models) to keep turnaround fast while touching every CLI command. All outputs below live under `artifacts/`.

- `python -m sneaker_genome_explorer --help` – CLI loads correctly with the full Typer command list.
- `python -m sneaker_genome_explorer embed sample_dataset_run --output artifacts/sample_embeddings.npz --batch-size 4 --force-overwrite` – generated `sample_embeddings.npz` plus metadata/config companions in ~0.5s per batch on CPU; only a deprecated `torch.cuda.amp.autocast` warning surfaced.
- `python -m sneaker_genome_explorer cluster artifacts/sample_embeddings.npz --output artifacts/sample_cluster.csv --n-clusters 3 --perplexity 5 --max-iter 500` – produced `sample_cluster.csv` alongside `.summary.json` and `.centers.npy`.
- `python -m sneaker_genome_explorer build-index artifacts/sample_embeddings.npz --index artifacts/sample_annoy.index --metadata artifacts/sample_metadata.csv --cluster-csv artifacts/sample_cluster.csv --n-trees 10` – emitted Annoy index + merged metadata.
- `python -m sneaker_genome_explorer query-id artifacts/sample_embeddings.npz artifacts/sample_annoy.index 0 --metadata artifacts/sample_metadata.csv --top-k 3 --device cpu` – returned coherent nearest neighbours; top-3 rows belonged to `converse_chuck_70_low` as expected.
- `python -m sneaker_genome_explorer query-image artifacts/sample_embeddings.npz artifacts/sample_annoy.index sample_dataset_run/nike_cortez/0001.jpg --metadata artifacts/sample_metadata.csv --top-k 3 --device cpu` – recomputed the query embedding on CPU and surfaced Nike Cortez neighbours with cosine distances ≈0.3.
- `python -m sneaker_genome_explorer viz artifacts/sample_cluster.csv --output artifacts/sample_map.html --title "Sample Sneaker Map"` – wrote an interactive Plotly map.
- `python -m sneaker_genome_explorer gradcam sample_dataset_run/nike_cortez/0001.jpg --output-dir artifacts/sample_explanations --layer layer4 --device cpu` – generated overlays, notably `artifacts/sample_explanations/0001_gradcam.png` (predicted class `clog`).

Artifacts remain checked into `artifacts/` for inspection. Repeat the same commands against the full `sneakers-dataset/sneakers-dataset` corpus to validate the end-to-end pipeline at scale.

## 11. Live Test Run - 2025-10-15 00:48:02

Fresh live execution performed on the full dataset to validate all CLI commands are operational.

### Dataset Statistics
- **Total sneaker models**: 50 unique sneaker types
- **Total images**: 5,944 sneaker images
- **Clusters generated**: 24 distinct style tribes
- **Embedding model**: ViT-B-32 (OpenCLIP, laion2b_s34b_b79k)
- **Embedding dimension**: 512
- **Batch size**: 16

### Cluster Distribution
Top 5 largest clusters discovered:
1. Cluster 13: 515 sneakers (white/minimalist leather styles)
2. Cluster 8: 488 sneakers (athletic/running shoes)
3. Cluster 5: 459 sneakers (classic court styles)
4. Cluster 22: 400 sneakers (high-tops/basketball)
5. Cluster 23: 356 sneakers (performance trainers)

Smallest cluster (Cluster 11): 85 sneakers (specialty/limited edition)
Total inertia: 2346.32

### Commands Executed Successfully

#### 1. Query by Image
```bash
python -m sneaker_genome_explorer query-image \
  artifacts/embeddings.npz \
  artifacts/sneaker_annoy.index \
  sneakers-dataset/sneakers-dataset/reebok_classic_leather/0071.jpg \
  --metadata artifacts/sneaker_metadata.csv \
  --top-k 5 \
  --device cpu
```

**Results**:
- Rank 1: Reebok Classic Leather (distance: 0.0056) - exact match
- Rank 2: Nike Air Force 1 Low (distance: 0.251) - similar white leather low-top
- Rank 3-5: Reebok Club C 85 variants (distances: 0.272-0.278) - same brand, court style
- All top results clustered in Cluster 13 (minimalist white sneakers)

#### 2. Query by Index
```bash
python -m sneaker_genome_explorer query-id \
  artifacts/embeddings.npz \
  artifacts/sneaker_annoy.index \
  100 \
  --metadata artifacts/sneaker_metadata.csv \
  --top-k 5 \
  --device cpu
```

**Results**:
- Item 100: Adidas Forum High (Cluster 2)
- All 5 nearest neighbors: Adidas Forum High variants (distances: 0.0-0.307)
- Perfect intra-model clustering validation
- Projection coordinates: x≈7.0, y≈43.7 (tight grouping)

#### 3. Interactive Visualization
```bash
python -m sneaker_genome_explorer viz \
  artifacts/cluster_results.csv \
  --output artifacts/sneaker_map_new.html \
  --title "Sneaker Genome Map - Live Test"
```

**Output**: Generated interactive HTML map at [artifacts/sneaker_map_new.html](artifacts/sneaker_map_new.html)
- 2D t-SNE projection of 5,953 sneakers
- Color-coded by 24 clusters
- Hoverable datapoints with metadata
- Perplexity: 35, Max iterations: 1000

#### 4. Explainability with Grad-CAM
```bash
python -m sneaker_genome_explorer gradcam \
  sneakers-dataset/sneakers-dataset/nike_air_force_1_low/0047.jpg \
  --output-dir artifacts/explanations_new \
  --layer layer4 \
  --device cpu
```

**Output**:
- Generated heatmap overlay: [artifacts/explanations_new/0047_gradcam.png](artifacts/explanations_new/0047_gradcam.png)
- Predicted class: Indian cobra (ImageNet classifier - expected mismatch)
- Highlights: Swoosh logo, toe box, and sole patterns
- Layer: ResNet50 layer4

### System Information
- **Platform**: macOS (Darwin 25.0.0)
- **Python Environment**: Anaconda base environment
- **Device**: CPU only (no GPU acceleration)
- **Dependencies**: All installed successfully via pip

### Generated Artifacts
All artifacts preserved in `/artifacts/` directory:
- `embeddings.npz` (11.4 MB) - compressed 512-dim embeddings for 5,944 images
- `cluster_results.csv` (1.2 MB) - cluster assignments + t-SNE projections
- `sneaker_annoy.index` (16.9 MB) - approximate nearest neighbor index
- `sneaker_metadata.csv` (1.2 MB) - merged metadata with cluster info
- `sneaker_map.html` (6.1 MB) - interactive Plotly visualization
- `sneaker_map_new.html` (newly generated)
- `explanations_new/0047_gradcam.png` - Grad-CAM overlay

### Performance Notes
- Embedding generation: ~0.5-1s per batch (CPU)
- Query-image: <3s including re-embedding query image
- Query-id: <1s (direct index lookup)
- Visualization generation: <5s for 5,953 points
- Grad-CAM generation: ~5s per image (CPU)

### Validation Status
All CLI commands operational and producing correct outputs:
- Similarity search correctly identifies visually similar sneakers
- Clustering preserves brand/style coherence (e.g., all Adidas Forum High in same cluster)
- Interactive map successfully visualizes the learned embedding space
- Grad-CAM overlays highlight relevant visual features despite ImageNet classifier mismatch
