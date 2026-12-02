# design-similarity

Find near-copies of a garment design and flag brand logos in clothing photos.

Customers of tailoring services often share a reference photo of an outfit they want made. This project checks those photos in two ways:

1. **Design similarity** – how close is this design to known items? A vision backbone (DINOv2 / CLIP) is fine-tuned with a contrastive loss so photos of the same garment land close together, even across a studio shot and a phone photo. Matches are retrieved with a FAISS index.
2. **Logo detection** – a YOLO detector trained on a public logo dataset flags designer logos and branded prints.

The output is a similarity score, the closest matching images and any detected logos, intended for human review. It does not make legal judgements.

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

## Evaluation

- Retrieval: Recall@K (top-K accuracy, as in the DeepFashion paper) and mAP@100 on the consumer-to-shop test split
- Detection: mAP@0.5 and mAP@0.5:0.95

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

| Model | Recall@1 | Recall@10 | Recall@20 | mAP@100 |
|---|---|---|---|---|
| DINOv2 ViT-S/14, frozen | – | – | – | – |
| CLIP ViT-B/32, frozen | – | – | – | – |
| DINOv2 ViT-S/14 + head, fine-tuned (infonce) | – | – | – | – |
| DINOv2 ViT-S/14 + head, fine-tuned (triplet) | – | – | – | – |

| Logo detector | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|
| YOLO11s, LogoDet-3K Clothes, per brand | – | – |
| YOLO11s, LogoDet-3K Clothes, single class | – | – |

Numbers to be filled in from `results/` after the GPU runs.

## Status

Work in progress. See [ROADMAP.md](ROADMAP.md).
