# design-similarity

Find near-copies of a garment design and flag brand logos in clothing photos.

Customers of tailoring services often share a reference photo of an outfit they want made. This project checks those photos in two ways:

1. **Design similarity** – how close is this design to known items? A vision backbone (DINOv2 / CLIP) is fine-tuned with a contrastive loss so photos of the same garment land close together, even across a studio shot and a phone photo. Matches are retrieved with a FAISS index.
2. **Logo detection** – a YOLO detector trained on a public logo dataset flags designer logos and branded prints.

The output is a similarity score, the closest matching images and any detected logos, intended for human review. It does not make legal judgements.

## Architecture

```mermaid
flowchart LR
    Q[reference photo] --> E[backbone + projection head]
    E --> F[FAISS gallery search]
    G[shop / catalogue images] --> GE[same model] --> F
    F --> S[top matches + cosine similarity]
    Q --> Y[YOLO logo detector]
    Y --> L[logo boxes]
    S --> C[check_design]
    L --> C
    C --> R[level, reasons, needs_review]
    S --> X[Grad-CAM on top match]
    R & X --> H[human review / Gradio demo]
```

Training is separate for the two parts: the embedding model is fine-tuned on DeepFashion consumer-to-shop pairs with InfoNCE or batch-hard triplet loss, and the detector on LogoDet-3K converted to YOLO format. Both run on Colab GPUs; scripts write a summary JSON to `results/` and `scripts/make_report.py` turns those into the tables below.

## Data

- DeepFashion Consumer-to-Shop Clothes Retrieval benchmark (similarity)
- LogoDet-3K (logo detection), extracted to `data/LogoDet-3K/<Category>/<Brand>/<n>.{jpg,xml}`

Expected layout for the retrieval data (the official release spells consumer images `comsumer_*.jpg`):

```
data/deepfashion_c2s/
    img/CLOTHING/<category>/id_XXXXXXXX/{comsumer_01.jpg, shop_01.jpg, ...}
    Eval/list_eval_partition.txt
    Anno/list_bbox_consumer2shop.txt      optional, used to crop to the garment
```

For evaluation the consumer photos of a split are the queries and that split's shop photos are the gallery.

## Usage

```python
from designsim.data import C2SIndex, PairDataset, ImageListDataset
from designsim.augment import phone_photo_transform, eval_transform

index = C2SIndex("data/deepfashion_c2s")
train = PairDataset(index, "train", phone_photo_transform(224))   # (consumer, shop, label)
query, gallery = index.retrieval_sets("test")
query_ds = ImageListDataset(index, query, eval_transform(224))
```

`designsim.synthetic.make_synthetic_c2s(path)` writes a tiny dataset in the same layout (procedurally drawn garments, with consumer shots placed on noisy backgrounds), which the tests use.

### Frozen baseline

```bash
python scripts/eval_baseline.py --backbone dinov2_vits14     # or clip_vit_b32
python scripts/eval_baseline.py --synthetic --backbone tiny  # smoke run, CPU, no downloads
```

Embeds the test split's consumer photos and shop photos with a frozen backbone, searches with an exact FAISS inner-product index and writes `results/baseline_<backbone>.json`. On a laptop CPU this is slow (~45k images through a ViT); [`notebooks/baseline_retrieval.ipynb`](notebooks/baseline_retrieval.ipynb) runs both backbones on a Colab GPU.

The pieces can also be used directly:

```python
from designsim.embed import build_backbone, embed_dataset
from designsim.index import GalleryIndex

model = build_backbone("dinov2_vits14")
g = embed_dataset(model, gallery_ds)              # L2-normalised (N, 384) float32
index = GalleryIndex(g.vectors.shape[1])          # "flat" (exact), "ivf" or "hnsw"
index.add(g.vectors, g.ids, g.paths)
index.save("models/gallery")                      # writes gallery.index + gallery.json
hits = index.search(query_vec, k=10)              # scores, row indices, item ids
```

### Choosing an index type

```bash
python scripts/bench_index.py --gallery models/gallery        # a flat gallery from build_gallery.py
python scripts/bench_index.py --synthetic --n-gallery 50000   # smoke run on clustered random vectors
```

Treats exact `flat` search as ground truth and reports, for IVF (`nprobe` 4/16/64) and HNSW (`efSearch` 16/64/256), the share of the exact top-10 recovered, build time and per-query latency. Queries are gallery vectors with small Gaussian noise. Writes `results/index_bench.json`.

On the ~22k-image DeepFashion shop gallery exact search is already sub-millisecond per query, so `flat` stays the default; the approximate indexes only pay off for catalogues in the millions. As a rough guide from the synthetic run (50k x 384, CPU): HNSW needs `efSearch` around 256 to get above 0.99 recall, at which point it is no faster than brute force at this size.

### Fine-tuning

```bash
python scripts/train.py --backbone dinov2_vits14 --loss infonce --epochs 10 --batch-size 128
python scripts/train.py --backbone dinov2_vits14 --resume models/finetune/last.pt   # continue a run
python scripts/train.py --synthetic --backbone tiny --epochs 2                      # CPU smoke run
```

The model is the backbone plus a projection head (`Linear -> BN -> GELU -> Linear`, 256-d, L2-normalised). The backbone is frozen for the first epoch so the randomly initialised head doesn't push large gradients into pretrained weights, then the last 4 transformer blocks are unfrozen with a 50x lower learning rate than the head.

Each batch holds B (consumer, shop) pairs. Two losses are available:

- `infonce` (default): consumer-to-shop and shop-to-consumer cross-entropy over cosine similarities at temperature 0.05. Every other item in the batch is a negative, and the softmax weights the hard ones most. Duplicate items in a batch are treated as positives, not negatives.
- `triplet`: batch-hard triplet loss over all 2B embeddings: for each anchor the furthest positive and the closest negative, with a 0.2 margin or soft margin (`--margin none`).

Training uses AdamW, linear warmup then cosine decay, gradient clipping and bf16/fp16 autocast on CUDA. `last.pt` holds the full training state for resuming (Colab sessions get cut off); `best.pt` is the model with the best val Recall@1. The script then scores `best.pt` on the test split and writes `results/finetune_<backbone>_<loss>.json`.

Training augmentations try to turn a clean shop image into something that looks like a customer's phone photo: random crops, perspective, colour jitter, blur and JPEG re-encoding.

GPU runs: [`notebooks/finetune.ipynb`](notebooks/finetune.ipynb) trains on Colab with checkpoints on Drive (with a resume cell for cut-off sessions), then runs the comparison below.

### Fine-tuned vs frozen

```bash
python scripts/compare_models.py --checkpoint models/finetune/best.pt   # writes results/compare_<backbone>.json
python scripts/compare_models.py --table-only                           # README table + results/recall_at_k.png
```

Both models embed the same test queries and gallery. Besides overall Recall@1/10, the comparison reports recall per garment category (from the image path) and counts the queries the fine-tuned model fixes (frozen misses at rank 1, fine-tuned hits) and breaks, with sample paths of each for inspection. A gain that comes from a few categories, or a large number of broken queries hidden under a net gain, shows up there and not in the headline number.

### Logo detection

```bash
pip install -r requirements-detect.txt
python scripts/convert_logodet.py --root data/LogoDet-3K --categories Clothes --out data/logos_clothes
python scripts/train_logo_detector.py --data data/logos_clothes/data.yaml --model yolo11s.pt --name clothes_brands
python scripts/train_logo_detector.py --synthetic        # CPU smoke run
```

The converter reads LogoDet-3K's VOC XML files (`<Category>/<Brand>/<n>.xml`), converts boxes to normalised YOLO format (clipped to the image, degenerate boxes dropped, image size read from the file when the XML omits it), and splits each brand's images 80/10/10 so every brand is in all three splits. Class labels come from the brand folder rather than the XML object name, which is occasionally inconsistent. `--single-class` maps every box to one `logo` class.

Training wraps ultralytics YOLO11 with a few changes from the COCO defaults: no horizontal flips (a mirrored logo is not the same logo), stronger scale jitter and small rotations for logos printed on fabric, cosine LR, early stopping on validation mAP@0.5:0.95. The best checkpoint is scored on the test split and `results/logo_detection_<name>.json` records mAP@0.5, mAP@0.5:0.95, precision, recall, inference speed and the best and worst brands. On Colab use [`notebooks/logo_detection.ipynb`](notebooks/logo_detection.ipynb).

### Detection evaluation

```bash
python scripts/eval_logo_detector.py --weights runs/logos/clothes_single/weights/best.pt \
    --data data/logos_clothes_single/data.yaml --name clothes_single
python scripts/eval_logo_detector.py ... --negatives data/plain_garments    # adds the false alarm rate
```

Runs the detector over the test split at a low confidence, writes one YOLO text file per image and recomputes the metrics from those files (`designsim.logos.evaluate`, COCO-style matching and 101-point AP; agrees with pycocotools to within 1e-3). On top of mAP@0.5 and mAP@0.5:0.95 it reports:

- AP by logo size relative to the image (small < 1% of the area, medium 1-10%, large above). Chest prints and small embroidered marks are the hard case, and they disappear in an overall average dominated by larger logos.
- image-level rates at the review threshold: the share of images with a logo where anything is flagged, and, with `--negatives`, the share of logo-free photos where something is flagged anyway. LogoDet-3K has no logo-free images, so that number needs a separate folder.

Results go to `results/logo_eval_<name>.json`.

### Design check

`check_design` runs both parts on one photo:

```python
from designsim.check import DesignChecker, check_design

checker = DesignChecker.from_files(
    "models/finetune/best.pt", "models/gallery",
    detector_weights="runs/logos/clothes_single/weights/best.pt",
)
result = check_design("reference.jpg", checker)
result.to_dict()
# {"similarity": 0.91, "level": "high",
#  "matches": [{"item_id": "id_00012345", "path": "img/...", "similarity": 0.91}, ...],
#  "logos": [{"box": [112.0, 80.5, 160.2, 121.0], "confidence": 0.82, "label": "logo"}],
#  "reasons": ["high similarity to item id_00012345 (0.91)", "1 logo(s) detected: logo"],
#  "needs_review": true}
```

The gallery is built once with the same model:

```bash
python scripts/build_gallery.py --checkpoint models/finetune/best.pt --root data/deepfashion_c2s --out models/gallery
python scripts/build_gallery.py --checkpoint models/finetune/best.pt --images-dir data/catalogue --out models/catalogue
python scripts/check_design.py reference.jpg --checkpoint models/finetune/best.pt --gallery models/gallery \
    --detector runs/logos/clothes_single/weights/best.pt
```

With `--images-dir`, each sub-folder is one design (`<dir>/<item>/<n>.jpg`). Passing `--backbone dinov2_vits14` instead of a checkpoint uses the frozen backbone.

The output lists reasons for review; it does not decide anything on its own.

### Calibrating the levels

The similarity levels (`high` >= 0.85, `medium` >= 0.7 cosine) are defaults. Cosine scales differ between models, so calibrate them for the one in use:

```bash
python scripts/calibrate_thresholds.py --checkpoint models/finetune/best.pt   # writes results/calibration_<backbone>.json
python scripts/check_design.py reference.jpg --checkpoint models/finetune/best.pt --gallery models/gallery \
    --calibration results/calibration_dinov2_vits14.json
```

`high` is the lowest top-1 similarity above which 90% of the val queries' best matches are the right item, `medium` the same at 60% (counting the `high` ones too). The file also reports the share of queries and precision per level on the test split, which the thresholds have not seen. Loading a file made with a different model is an error.

In the benchmark every query has its item in the gallery, which is optimistic: many real reference photos show a design that is not in the catalogue. `--absent-share` (default 0.5) removes the items of that share of queries from the gallery first, so their best match is always wrong. Set it to the share of unknown designs you expect. The thresholds also depend on gallery size, since a larger gallery has more chances of a close wrong match; the val gallery is smaller than a full catalogue, so treat them as a lower bound there.

### What drives a match (Grad-CAM)

A reviewer needs to see why two garments came out similar: the overall silhouette, a print, or just the background. `designsim.explain` backpropagates the cosine similarity between the query and a matched gallery embedding into the backbone's last feature map, and does the same with the roles swapped, giving one heatmap per side.

```bash
python scripts/explain_match.py reference.jpg --checkpoint models/finetune/best.pt \
    --gallery models/gallery --image-root data/deepfashion_c2s --n 3 --out results/explain/reference.png
```

```python
from designsim.explain import explain_matches, save_explanation_grid

explanations = explain_matches(checker, "reference.jpg", image_root="data/deepfashion_c2s", n=3)
save_explanation_grid(explanations, "results/explain/reference.png")
```

For the ViT backbones the map comes from the input of the last block's attention (`norm1` in DINOv2, `ln_1` in CLIP): after the last block only the CLS token is used, so the patch tokens there get no gradient. `--method hirescam` multiplies gradients and activations per location instead of averaging gradients per channel first; it is noisier but only highlights regions that actually change the score, which plain Grad-CAM does not guarantee.

### Demo

A Gradio app around the same checker: upload a photo, get the review level and reasons, the closest designs, logo boxes and a Grad-CAM view of the top match.

```bash
pip install -r requirements-demo.txt
python scripts/demo.py --checkpoint models/finetune/best.pt --gallery models/gallery \
    --image-root data/deepfashion_c2s --detector runs/logos/clothes_single/weights/best.pt
python scripts/demo.py --synthetic     # untrained tiny model on generated images, no downloads
```

On Colab, add `--share` for a public link. The processing is in `designsim.demo.run_check`, which returns plain Python objects and is tested without Gradio.

### Example outputs

```bash
python scripts/make_examples.py --checkpoint models/finetune/best.pt --gallery models/gallery \
    --root data/deepfashion_c2s --detector runs/logos/clothes_single/weights/best.pt --n 6
python scripts/make_examples.py --synthetic     # tiny untrained model, no downloads
```

Samples consumer photos of distinct test items (or takes photo paths as arguments), runs the design check and saves one figure per photo to `results/examples/`: the photo with logo boxes, the top matches with their cosine similarity and the Grad-CAM pair for the top match. `examples.json` records the check output and, for sampled photos, whether the top match is the right garment. The fine-tuning notebook runs this at the end.

## Evaluation

- Retrieval: Recall@K (top-K accuracy, as in the DeepFashion paper) and mAP@100 on the consumer-to-shop test split
- Detection: mAP@0.5 and mAP@0.5:0.95, AP by logo size, image-level detection and false alarm rates

## Project layout

```
src/designsim/  package code (logos/ for detection)
scripts/        evaluation and training entry points
tests/          unit tests (run on tiny sample data)
notebooks/      training runs (Colab) and analysis
data/           local data (not committed)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Results

Generated from `results/*.json` by `python scripts/make_report.py`; rerun it after adding result files from a GPU run.

<!-- results:start -->
Consumer-to-shop retrieval, test split (consumer photos as queries, shop photos as gallery):

| Model | Recall@1 | Recall@10 | Recall@20 | mAP@100 |
|---|---|---|---|---|
| DINOv2 ViT-S/14, frozen | – | – | – | – |
| CLIP ViT-B/32, frozen | – | – | – | – |
| DINOv2 ViT-S/14 + head, fine-tuned (infonce) | – | – | – | – |
| DINOv2 ViT-S/14 + head, fine-tuned (triplet) | – | – | – | – |

Logo detection, LogoDet-3K Clothes test split:

| Logo detector | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Inference ms/img |
|---|---|---|---|---|---|
| YOLO11s, LogoDet-3K Clothes, per brand | – | – | – | – | – |
| YOLO11s, LogoDet-3K Clothes, single class | – | – | – | – | – |

Detection by logo size (relative to the image area) and at image level, at the review threshold:

| Detector, test split | AP@0.5 small | AP@0.5 medium | AP@0.5 large | Images flagged (with logo) | False alarms (no logo) |
|---|---|---|---|---|---|
| clothes_single | – | – | – | – | – |

Numbers to be filled in from `results/` after the GPU runs.
<!-- results:end -->

## Status

Code complete; numbers from the GPU runs are being added. See [ROADMAP.md](ROADMAP.md).
