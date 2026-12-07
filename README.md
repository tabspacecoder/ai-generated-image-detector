# AI-generated image detector

Classifies a marketplace listing image as AI-generated (`1`) or authentic (`0`), using an ensemble of hand-crafted forensic features and fine-tuned deep networks. The challenge metric is F1.

Built for a machine learning challenge at Dublin City University, 2026, by Mugunth J Chandirasekaran and Razvan Gorea.

## Approach

We built two pipelines. Both are in [`source_code.ipynb`](source_code.ipynb).

- **Mugunth:** a 931-dimensional forensic feature vector fed to XGBoost and an MLP, ConvNeXt-Tiny with and without SRM filtering and local contrast normalisation, and a weighted ensemble.
- **Razvan:** 81 hand-crafted features with XGBoost, fine-tuned EfficientNet-B0 and SigLIP2, and an MLP fusion head.

## Results

F1 on a validation set of 960 images (80/20 stratified split of 4,800).

| Model | Validation F1 |
| --- | --- |
| XGBoost, 81 hand-crafted features | 0.7667 |
| ConvNeXt-Tiny with SRM and LCN | 0.8073 |
| XGBoost, forensic features | 0.8146 |
| ConvNeXt-Tiny | 0.8204 |
| EfficientNet-B0, fine-tuned | 0.8323 |
| MLP, forensic features | 0.8335 |
| SigLIP2, fine-tuned | 0.8458 |
| MLP fusion head (SigLIP2 + XGBoost) | 0.8625 |
| **Weighted ensemble (ConvNeXt, forensic ConvNeXt, forensic MLP)** | **0.8781** |

The ensemble weights (0.3, 0.4, 0.3) were grid-searched on the same validation set, so the ensemble score is likely somewhat optimistic.

## Files

| File | Contents |
| --- | --- |
| `source_code.ipynb` | Exploration, features, training, evaluation and inference, with outputs |
| [`AI Image Detection.pdf`](AI%20Image%20Detection.pdf) | Report |
| `submission.csv` | Test-set predictions (`image_id`, `prediction`) |

## Running it

The notebook was written for Google Colab with a GPU. The challenge images and labels (`train.csv`, `test.csv` and the image archive) and the trained weights are not included. To run it, supply your own copy and change the data paths near the top of the notebook.
