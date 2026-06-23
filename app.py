"""
app.py — Gradio web UI for the vegetable plant disease detector.

Run with: python app.py
Add share=True in demo.launch() for a public https:// link.
"""

import tempfile
import gradio as gr
from src.plant_app.predict import predict_species, predict_disease
from src.plant_app.care_lookup import get_care_info, DISEASE_SPECIES


def analyze(image):
    if image is None:
        return "Upload a photo first.", "", "", "", ""

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        image.save(tmp.name)
        tmp_path = tmp.name

    # Species identification
    species_result = predict_species(tmp_path)
    species_key = species_result["species"]
    species_name = species_key.replace("_", " ").title()
    confidence = int(species_result["confidence"] * 100)
    species_text = f"{species_name} — {confidence}% confident"

    # Disease detection (only meaningful for tomato / potato / pepper)
    if species_key in DISEASE_SPECIES:
        try:
            disease_result = predict_disease(tmp_path)
            raw = disease_result["disease"]
            # Strip species prefix for display: "Tomato_Early_blight" → "Early blight"
            parts = raw.split("_", 1)
            disease_label = parts[1].replace("_", " ").title() if len(parts) == 2 else raw
            disease_conf = int(disease_result["confidence"] * 100)
            if "healthy" in raw.lower():
                disease_text = f"Healthy — no disease detected ({disease_conf}%)"
            else:
                disease_text = f"⚠ {disease_label} ({disease_conf}% confidence)"
        except FileNotFoundError:
            disease_text = "Disease model not trained yet"
    else:
        disease_text = "Disease detection not available for this species"

    # Growing info
    care = get_care_info(species_key)
    growing_text  = care["growing"]
    risk_text     = care["disease_risk"]
    harvest_text  = care["harvest"]

    return species_text, disease_text, growing_text, risk_text, harvest_text


with gr.Blocks(
    title="Vegetable ID + Disease Detector",
    theme=gr.themes.Soft(),
    css=".gradio-container { max-width: 640px; margin: auto; }",
) as demo:

    gr.Markdown("# 🥦 Vegetable Plant Identifier")
    gr.Markdown(
        "Point your camera at a **tomato, potato, pepper, eggplant, zucchini, "
        "cucumber, carrot, or corn** plant — get the species, a disease check, "
        "and growing tips."
    )

    image_input = gr.Image(type="pil", label="Plant photo", sources=["upload", "webcam"])
    identify_btn = gr.Button("Analyze Plant", variant="primary", size="lg")

    with gr.Column():
        species_out  = gr.Textbox(label="Species",          interactive=False)
        disease_out  = gr.Textbox(label="Disease check",    interactive=False)
        growing_out  = gr.Textbox(label="Growing tips",     interactive=False)
        risk_out     = gr.Textbox(label="Disease risk",     interactive=False)
        harvest_out  = gr.Textbox(label="Harvest guide",    interactive=False)

    identify_btn.click(
        fn=analyze,
        inputs=[image_input],
        outputs=[species_out, disease_out, growing_out, risk_out, harvest_out],
    )

    gr.Markdown(
        "_Disease detection is trained on lab images — results are indicative, "
        "not diagnostic. Consult a local extension service for confirmed disease treatment._"
    )


if __name__ == "__main__":
    demo.launch(share=False, inbrowser=True)
