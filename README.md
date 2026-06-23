# Vegetable Plant Disease Detector

An end-to-end computer vision application that identifies vegetable plant species from a photo and detects diseases — built with PyTorch, FastAPI, and Gradio.

**Live demo:** upload a photo of a tomato, potato, pepper, eggplant, zucchini, cucumber, carrot, or corn plant and get an instant diagnosis.

---

## What it does

| Input | Output |
|---|---|
| Photo of a vegetable plant | Species name + confidence |
| | Disease classification (for tomato, potato, pepper) |
| | Growing tips, disease risk, harvest guide |

- **Species model** — 76.8% val accuracy across 8 vegetable classes (~1,500 iNaturalist field photos)
- **Disease model** — 97.4% val accuracy across 15 disease classes (20,000+ PlantVillage images)

---

## Tech stack

| Layer | Technology |
|---|---|
| Deep learning | PyTorch, ResNet-18 transfer learning |
| Training data | iNaturalist API, PlantVillage (Kaggle) |
| Experiment tracking | MLflow |
| REST API | FastAPI + Uvicorn |
| Web / mobile UI | Gradio |
| Containerisation | Docker (CPU-only, 2-stage build) |
| CI | GitHub Actions |
| Testing | pytest |

---

## Architecture

Two separate ResNet-18 models fine-tuned independently:

**Species model** (`config_species.yaml`)
- Trained on ~200 Research Grade iNaturalist observations per species
- Classes: tomato, potato, bell pepper, eggplant, zucchini, cucumber, carrot, corn
- Final FC layer replaced: `512 → 8`

**Disease model** (`config_disease.yaml`)
- Trained on PlantVillage lab images
- 15 classes: 10 tomato diseases + 3 potato + 2 pepper
- Final FC layer replaced: `512 → 15`

Why two models? Species ID and disease detection are different tasks in kind. Combining them would require a single dataset covering every (species × disease) combination — which doesn't exist. Separating them lets each model be trained, evaluated, and swapped independently.

---

## Project structure

```
plant-app/
├── src/plant_app/
│   ├── config.py        # YAML → dataclass schema validation
│   ├── data.py          # PyTorch Dataset
│   ├── model.py         # ResNet-18 builder
│   ├── train.py         # Training loop + MLflow logging
│   ├── predict.py       # Inference functions
│   └── care_lookup.py   # Static growing info per species
├── api/
│   └── main.py          # FastAPI app (POST /analyze, GET /health)
├── tests/               # pytest suite (8 tests)
├── app.py               # Gradio web/mobile UI
├── data_setup.py        # Downloads iNat + organises PlantVillage
├── config_species.yaml
├── config_disease.yaml
├── Dockerfile
└── .github/workflows/ci.yml
```

---

## Quick start

```bash
git clone https://github.com/<your-username>/plant-app
cd plant-app
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

**Get training data:**
```bash
# Species images — downloads automatically from iNaturalist API
# Disease images — download PlantVillage from Kaggle, unzip to ~/plantvillage_raw/
python data_setup.py
```

**Train:**
```bash
python -m src.plant_app.train --config config_species.yaml
python -m src.plant_app.train --config config_disease.yaml
```

**Run the web UI:**
```bash
python app.py
# Opens at http://localhost:7860
# On mobile: open http://<your-mac-ip>:7860 on the same WiFi
```

**Run the REST API:**
```bash
uvicorn api.main:app --reload
# Swagger UI at http://localhost:8000/docs
```

**Run tests:**
```bash
pytest tests/ -v
```

**Track experiments:**
```bash
mlflow ui   # http://localhost:5000
```

**Docker:**
```bash
docker build -t plant-app .
docker run -p 8000:8000 plant-app
```

---

## Key design decisions

**Best-checkpoint saving** — training saves the model with the highest validation accuracy, not the final epoch. Prevents deploying an overfit checkpoint.

**Two-dataset problem solved** — iNaturalist provides diverse real-world species photos; PlantVillage provides controlled disease images. Data setup scripts handle both sources automatically.

**Inference-only transform** — prediction uses deterministic centre-crop + ImageNet normalisation (no random augmentation), so confidence scores are stable across repeated calls on the same image.

**CPU Docker image** — the Dockerfile uses the CPU-only PyTorch wheel (`+cpu`) to keep the image under 1 GB. GPU inference can be enabled by removing `+cpu` from the pip index URL.
