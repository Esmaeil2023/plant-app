"""
api/main.py — FastAPI app for plant-app.

One endpoint: POST /analyze
Accepts an uploaded image, returns species prediction + disease prediction
+ care info in a single JSON response.

The endpoint BODY is left as a TODO — write it yourself.
The scaffolding below gives you everything you need to call into.
"""

import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

from src.plant_app.predict import predict_species, predict_disease
from src.plant_app.care_lookup import get_care_info, DISEASE_SPECIES

app = FastAPI(
    title="Vegetable Plant Disease Detector API",
    description="Identifies vegetable plant species, detects diseases, and returns growing info.",
    version="0.2.0",
)


@app.get("/health")
def health():
    """Quick liveness check — returns 200 if the server is up."""
    return {"status": "ok"}


@app.post("/analyze")
async def analyze_plant(file: UploadFile = File(...)):
    """
    Accepts a plant photo and returns species, disease, and care information.

    How file upload works in FastAPI:
      - `UploadFile` is FastAPI's type for multipart file uploads.
      - `File(...)` means the field is required (the ... is FastAPI's way
        of marking a field as having no default, i.e. required).
      - The uploaded bytes live in `file.file`, a file-like object.
        We copy them to a temp file on disk so PIL can open them by path.

    What you need to implement in the body (TODO):
      1. Save the uploaded file to a temporary path on disk.
         (hint: use tempfile.NamedTemporaryFile or shutil.copyfileobj)
      2. Call predict_species(temp_path) → get species name + confidence.
      3. Call predict_disease(temp_path) → get disease class + confidence.
         Note: disease model only exists if you've trained it. Handle the
         FileNotFoundError gracefully if the model isn't there yet.
      4. Call get_care_info(species_name) → get watering/light/toxicity dict.
      5. Clean up the temp file.
      6. Return a JSONResponse combining all three results.

    Expected response shape:
      {
        "species": {"name": "monstera", "confidence": 0.94},
        "disease": {"name": "Tomato___healthy", "confidence": 0.81},
        "care": {
          "watering": "Every 1-2 weeks ...",
          "light": "Bright indirect light ...",
          "toxic_to": "Cats and dogs ..."
        }
      }
    """
    # Step 1: save the uploaded bytes to a temp file on disk.
    # PIL.Image.open() needs a file path, not a raw byte stream. FastAPI's
    # UploadFile gives us file.file (a SpooledTemporaryFile), so we copy
    # its contents into a real named temp file that has a path we can pass around.
    # delete=False because we need the file to persist after the `with` block closes.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        # Step 2: species prediction.
        # Returns {"species": "monstera", "confidence": 0.94}
        species_result = predict_species(tmp_path)

        # Step 3: disease prediction.
        # The disease model only exists if you've trained it on PlantVillage data.
        # We catch FileNotFoundError so the endpoint still works if only the
        # species model is trained — the disease field will say "unavailable".
        if species_result["species"] in DISEASE_SPECIES:
            try:
                disease_result = predict_disease(tmp_path)
            except FileNotFoundError:
                disease_result = {"disease": "model not trained", "confidence": 0.0}
        else:
            disease_result = {"disease": "not available for this species", "confidence": 0.0}

        care_result = get_care_info(species_result["species"])

    finally:
        # Step 5: always delete the temp file, even if an exception occurred above.
        # Without this, every API call would leak a file on disk.
        tmp_path.unlink(missing_ok=True)

    # Step 6: return all three results combined into one JSON response.
    # JSONResponse serialises the dict to JSON and sets Content-Type: application/json.
    return JSONResponse({
        "species": {
            "name":       species_result["species"],
            "confidence": species_result["confidence"],
        },
        "disease": {
            "name":       disease_result["disease"],
            "confidence": disease_result["confidence"],
        },
        "info": care_result,
    })
