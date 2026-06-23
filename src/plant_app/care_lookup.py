"""
care_lookup.py — growing info and disease guidance for supported vegetable species.
"""

# Maps species slug (matching config_species.yaml) to growing + disease info.
CARE_INFO: dict[str, dict[str, str]] = {
    "tomato": {
        "growing": "Full sun, 6-8h/day. Water deeply 2-3x per week. Stake or cage plants.",
        "disease_risk": "Susceptible to blight, leaf mold, mosaic virus. Remove affected leaves promptly.",
        "harvest": "Pick when fully colored and slightly soft to the touch. 60-85 days from transplant.",
    },
    "potato": {
        "growing": "Full sun. Hill soil around stems as they grow. Water consistently.",
        "disease_risk": "Prone to early and late blight. Rotate crops yearly to reduce soil pathogens.",
        "harvest": "Harvest after foliage dies back. 70-120 days depending on variety.",
    },
    "bell_pepper": {
        "growing": "Full sun, warm soil. Water evenly — inconsistent watering causes blossom end rot.",
        "disease_risk": "Bacterial spot is common in humid conditions. Avoid overhead watering.",
        "harvest": "Can harvest green or let ripen to red/yellow/orange. 60-90 days from transplant.",
    },
    "eggplant": {
        "growing": "Full sun, very warm soil. Water regularly. Mulch to retain moisture.",
        "disease_risk": "Watch for flea beetles and verticillium wilt. Rotate crops annually.",
        "harvest": "Harvest when skin is glossy and flesh gives slightly. 65-80 days from transplant.",
    },
    "zucchini": {
        "growing": "Full sun. Space plants 90cm apart — they spread. Water at the base.",
        "disease_risk": "Powdery mildew is common late season. Ensure good air circulation.",
        "harvest": "Best at 15-20cm long. Harvest frequently to encourage more production.",
    },
    "cucumber": {
        "growing": "Full sun, warm soil. Trellis to save space. Water consistently.",
        "disease_risk": "Susceptible to cucumber mosaic virus and downy mildew.",
        "harvest": "Pick before seeds harden — typically 50-70 days from sowing.",
    },
    "carrot": {
        "growing": "Full sun, loose deep soil. Thin to 5cm apart. Keep soil moist during germination.",
        "disease_risk": "Carrot fly and alternaria leaf blight. Use row covers to deter pests.",
        "harvest": "Pull when shoulder is 1-2cm wide at soil surface. 70-80 days from sowing.",
    },
    "corn": {
        "growing": "Full sun. Plant in blocks (not rows) for good pollination. Water at silking stage.",
        "disease_risk": "Gray leaf spot and northern corn leaf blight common in humid areas.",
        "harvest": "Ready when silk turns brown and kernels are milky when pierced. 60-100 days.",
    },
}

# Species that have a trained disease model — disease detection is meaningful only for these.
DISEASE_SPECIES = {"tomato", "potato", "bell_pepper"}


def get_care_info(species: str) -> dict[str, str]:
    return CARE_INFO.get(species, {
        "growing": "No growing info available for this species.",
        "disease_risk": "No disease data available.",
        "harvest": "No harvest info available.",
    })
