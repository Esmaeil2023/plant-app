"""
data_setup.py — fetches houseplant images from iNaturalist and organizes
PlantVillage disease data for the plant-app project.

RATE LIMITS (read before running):
- iNaturalist API: 100 requests/minute unauthenticated. This script uses
  per_page=200 with pagination, so ~1 request per page of results.
  The built-in time.sleep(1) between requests keeps us well under the limit.
- Each observation result contains a photo URL; downloading those images
  is against a CDN (not iNat's API), so no separate rate limit applies —
  but we sleep 0.2s between image downloads to be courteous.
- If you hit a 429 response, increase the SLEEP_BETWEEN_REQUESTS constant.
"""

import os
import time
import shutil
import requests
from pathlib import Path
from urllib.parse import urlencode

# ── Constants ──────────────────────────────────────────────────────────────────

INATURALIST_API = "https://api.inaturalist.org/v1/observations"

SPECIES = {
    "tomato":      "Solanum lycopersicum",
    "potato":      "Solanum tuberosum",
    "bell_pepper": "Capsicum annuum",
    "eggplant":    "Solanum melongena",
    "zucchini":    "Cucurbita pepo",
    "cucumber":    "Cucumis sativus",
    "carrot":      "Daucus carota",
    "corn":        "Zea mays",
}

TARGET_PER_SPECIES = 200          # aim for ~150-200; iNat availability varies
SLEEP_BETWEEN_REQUESTS = 1.2      # seconds between API pagination calls
SLEEP_BETWEEN_DOWNLOADS = 0.2     # seconds between image downloads

SPECIES_OUT = Path("data/raw/species")
DISEASE_OUT = Path("data/raw/disease")

# Mapping from our canonical class name → actual folder name in the Kaggle zip.
# Canonical names match config_disease.yaml exactly.
PLANTVILLAGE_WANTED: dict[str, str] = {
    "Tomato_healthy":               "Tomato_healthy",
    "Tomato_Bacterial_spot":        "Tomato_Bacterial_spot",
    "Tomato_Early_blight":          "Tomato_Early_blight",
    "Tomato_Late_blight":           "Tomato_Late_blight",
    "Tomato_Leaf_Mold":             "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot":    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites":          "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato_Target_Spot":           "Tomato__Target_Spot",
    "Tomato_YellowLeaf_Curl_Virus": "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato_mosaic_virus":          "Tomato__Tomato_mosaic_virus",
    "Potato_healthy":               "Potato___healthy",
    "Potato_Early_blight":          "Potato___Early_blight",
    "Potato_Late_blight":           "Potato___Late_blight",
    "Pepper_healthy":               "Pepper__bell___healthy",
    "Pepper_Bacterial_spot":        "Pepper__bell___Bacterial_spot",
}


# ── Part 1: iNaturalist download ───────────────────────────────────────────────

def fetch_inaturalist_images(species_slug: str, taxon_name: str, out_dir: Path,
                              target: int = TARGET_PER_SPECIES) -> int:
    """
    Downloads up to `target` Research-Grade observation photos for `taxon_name`
    into `out_dir`. Returns the count of images actually saved.

    How iNat pagination works:
      - Each API call returns up to 200 results (per_page=200).
      - We walk pages until we have enough images or run out of results.
      - quality_grade=research filters to community-verified observations only,
        which dramatically reduces misidentifications.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    page = 1

    print(f"\n[iNat] Fetching '{taxon_name}' → {out_dir}")

    while saved < target:
        params = {
            "taxon_name": taxon_name,
            "quality_grade": "research",
            "photos": "true",       # only observations that have photos
            "per_page": 200,
            "page": page,
            "order": "desc",
            "order_by": "created_at",
        }

        url = f"{INATURALIST_API}?{urlencode(params)}"
        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
        except requests.RequestException as e:
            print(f"  [WARN] API request failed (page {page}): {e}")
            break

        data = resp.json()
        results = data.get("results", [])

        if not results:
            print(f"  [INFO] No more results after page {page-1}.")
            break

        for obs in results:
            if saved >= target:
                break

            # Each observation can have multiple photos; we take the first.
            photos = obs.get("photos", [])
            if not photos:
                continue

            photo_url = photos[0].get("url", "")
            if not photo_url:
                continue

            # iNat thumb URLs contain "/square." — replace with "/original."
            # for a higher-resolution image (typically 1024px).
            photo_url = photo_url.replace("/square.", "/original.")

            img_name = f"{species_slug}_{obs['id']}.jpg"
            img_path = out_dir / img_name

            if img_path.exists():
                saved += 1
                continue

            try:
                img_resp = requests.get(photo_url, timeout=20)
                img_resp.raise_for_status()
                img_path.write_bytes(img_resp.content)
                saved += 1
                if saved % 25 == 0:
                    print(f"  {saved}/{target} saved …")
                time.sleep(SLEEP_BETWEEN_DOWNLOADS)
            except requests.RequestException as e:
                print(f"  [WARN] Image download failed ({photo_url}): {e}")

        page += 1
        time.sleep(SLEEP_BETWEEN_REQUESTS)

    print(f"  Done: {saved} images saved to {out_dir}")
    return saved


def download_all_species() -> dict[str, int]:
    """Iterates over all 8 species and downloads images for each."""
    counts: dict[str, int] = {}
    for slug, taxon in SPECIES.items():
        folder = SPECIES_OUT / slug
        n = fetch_inaturalist_images(slug, taxon, folder)
        counts[slug] = n
    return counts


# ── Part 2: PlantVillage organizer ────────────────────────────────────────────
#
# HOW TO GET PLANTVILLAGE:
#   1. Create a free Kaggle account at https://www.kaggle.com
#   2. Go to: https://www.kaggle.com/datasets/emmarex/plantdisease
#      (or search Kaggle for "PlantVillage plant disease")
#   3. Click "Download" — you'll get a ZIP (~1.5 GB).
#   4. Unzip it. You'll have a folder called "PlantVillage" (or similar)
#      containing subdirectories like "Tomato___Early_blight/", etc.
#   5. Pass the path to that unzipped folder to organize_plantvillage() below.
#
# Alternative (Kaggle CLI):
#   pip install kaggle
#   kaggle datasets download -d emmarex/plantdisease
#   unzip plantdisease.zip -d plantvillage_raw/

def organize_plantvillage(source_dir: str | Path) -> dict[str, int]:
    """
    Copies the subset of PlantVillage classes we care about (defined in
    PLANTVILLAGE_WANTED) from `source_dir` into data/raw/disease/<class_name>/.

    source_dir should be the top-level folder that contains subdirectories
    named like "Tomato___Early_blight", "Potato___healthy", etc.
    """
    source_dir = Path(source_dir)
    if not source_dir.exists():
        print(f"[ERROR] PlantVillage source directory not found: {source_dir}")
        print("        Run the Kaggle download first (see comments above).")
        return {}

    counts: dict[str, int] = {}

    for canonical_name, folder_name in PLANTVILLAGE_WANTED.items():
        src = source_dir / folder_name
        if not src.exists():
            print(f"  [WARN] Folder not found: {folder_name}")
            counts[canonical_name] = 0
            continue

        dst = DISEASE_OUT / canonical_name
        dst.mkdir(parents=True, exist_ok=True)

        copied = 0
        for img_file in src.iterdir():
            if img_file.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                shutil.copy2(img_file, dst / img_file.name)
                copied += 1

        print(f"  {canonical_name}: {copied} images → {dst}")
        counts[canonical_name] = copied

    return counts


# ── Part 3: Summary table ─────────────────────────────────────────────────────

def print_summary(species_counts: dict[str, int], disease_counts: dict[str, int]) -> None:
    """Prints a formatted table of image counts for a quick sanity check."""
    print("\n" + "=" * 55)
    print("  DATASET SUMMARY")
    print("=" * 55)

    print("\n  Species (iNaturalist)")
    print(f"  {'Folder':<25} {'Images':>8}")
    print(f"  {'-'*25} {'-'*8}")
    total_species = 0
    for name, count in sorted(species_counts.items()):
        print(f"  {name:<25} {count:>8}")
        total_species += count
    print(f"  {'TOTAL':<25} {total_species:>8}")

    print("\n  Disease classes (PlantVillage)")
    print(f"  {'Folder':<35} {'Images':>8}")
    print(f"  {'-'*35} {'-'*8}")
    total_disease = 0
    for name, count in sorted(disease_counts.items()):
        print(f"  {name:<35} {count:>8}")
        total_disease += count
    print(f"  {'TOTAL':<35} {total_disease:>8}")

    print("\n" + "=" * 55)
    print("  Spot-check reminder:")
    print("  Open data/raw/species/ and data/raw/disease/ in Finder.")
    print("  Look at 3-4 random images per folder — confirm labels match.")
    print("=" * 55 + "\n")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("=" * 55)
    print("  plant-app data_setup.py")
    print("=" * 55)

    # Step 1: iNaturalist species images
    print("\n[Step 1] Downloading vegetable plant images from iNaturalist …")
    species_counts = download_all_species()

    # Step 2: PlantVillage disease images
    # Edit this path to wherever you unzipped the Kaggle download.
    plantvillage_source = next(
        (p for p in [
            Path("plantvillage_raw/PlantVillage"),
            Path("plantvillage_raw/plantvillage/PlantVillage"),
            Path.home() / "plantvillage_raw/PlantVillage",
        ] if p.exists()),
        Path("plantvillage_raw/PlantVillage"),
    )

    print(f"\n[Step 2] Organizing PlantVillage data from: {plantvillage_source}")
    if not plantvillage_source.exists():
        print("  [SKIP] PlantVillage source not found.")
        print("  Download from Kaggle first (see comments in organize_plantvillage).")
        print(f"  Then re-run: python data_setup.py")
        disease_counts = {k: 0 for k in PLANTVILLAGE_WANTED}
    else:
        disease_counts = organize_plantvillage(plantvillage_source)

    # Step 3: Summary
    print_summary(species_counts, disease_counts)
