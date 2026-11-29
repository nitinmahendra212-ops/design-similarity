# design-similarity

Find near-copies of a garment design and flag brand logos in clothing photos.

Customers of tailoring services often share a reference photo of an outfit they want made. This project checks those photos in two ways:

1. **Design similarity** – how close is this design to known items? A vision backbone (DINOv2 / CLIP) is fine-tuned with a contrastive loss so photos of the same garment land close together, even across a studio shot and a phone photo. Matches are retrieved with a FAISS index.
2. **Logo detection** – a YOLO detector trained on a public logo dataset flags designer logos and branded prints.

The output is a similarity score, the closest matching images and any detected logos, intended for human review. It does not make legal judgements.

## Data

- DeepFashion Consumer-to-Shop Clothes Retrieval benchmark (similarity)
- LogoDet-3K (logo detection)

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

Training augmentations try to turn a clean shop image into something that looks like a customer's phone photo: random crops, perspective, colour jitter, blur and JPEG re-encoding.

## Evaluation

- Retrieval: Recall@K and mAP on the consumer-to-shop test split
- Detection: mAP@0.5 and mAP@0.5:0.95

## Project layout

```
src/designsim/  package code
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

| Model | Recall@1 | Recall@10 | Recall@20 | mAP |
|---|---|---|---|---|
| DINOv2 ViT-S/14, frozen | – | – | – | – |
| CLIP ViT-B/32, frozen | – | – | – | – |
| DINOv2 + projection head, fine-tuned | – | – | – | – |

| Logo detector | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|
| YOLO on LogoDet-3K | – | – |

Numbers to be filled in from `results/` after the GPU runs.

## Status

Work in progress. See [ROADMAP.md](ROADMAP.md).
