# pdc-a2-fa23-bcs-108

CSC334 Parallel and Distributed Computing, Assignment 2 (FA23-BCS-108).

Food-101 image classifier fine-tuned on Kaggle (GPU T4 x2), served from a Docker container, and retrained/redeployed by Jenkins whenever a new data batch is pushed to `data/`.

| Path | Purpose |
|---|---|
| `config/FA23-BCS-108.json` | Per-student split config |
| `split.py` | Instructor's split script (unchanged) |
| `data/` | Data batches (`batch_XX.csv`, columns `image_id,label`) |
| `kaggle/` | `train.py` and `kernel-metadata.json` for the Kaggle training run |
| `app/` | FastAPI web app (`/accuracy`, `/predict`) |
| `Dockerfile` | Image for the web app |

Live endpoints:
- Web app: https://food.taciturn2021.dpdns.org
- Jenkins job: https://jenkins.taciturn2021.dpdns.org/job/pdc-a2/
