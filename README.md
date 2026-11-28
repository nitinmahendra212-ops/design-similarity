# design-similarity

Find near-copies of a garment design and flag brand logos in clothing photos.

Customers of tailoring services often share a reference photo of an outfit they want made. This project checks those photos in two ways:

1. **Design similarity** – how close is this design to known items? A vision backbone (DINOv2 / CLIP) is fine-tuned with a contrastive loss so photos of the same garment land close together, even across a studio shot and a phone photo. Matches are retrieved with a FAISS index.
2. **Logo detection** – a YOLO detector trained on a public logo dataset flags designer logos and branded prints.

The output is a similarity score, the closest matching images and any detected logos, intended for human review. It does not make legal judgements.

## Data

- DeepFashion Consumer-to-Shop Clothes Retrieval benchmark (similarity)
- LogoDet-3K (logo detection)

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

## Status

Work in progress. See [ROADMAP.md](ROADMAP.md).
