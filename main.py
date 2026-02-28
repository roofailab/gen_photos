"""
Synthetic real-estate exterior photo pipeline (Python) — Refactored for Vertex AI (Nano Banana)

What it does:
1) Defines nationwide exterior archetypes
2) Uses Gemini 3 to generate N prompt variants per archetype (structured JSON)
3) Calls Nano Banana Pro (Imagen 3) via Vertex AI to create images
4) Runs lightweight QC (optional): face detection + blur check
5) Saves JPEGs + writes a manifest JSONL with tags + prompt metadata

Dependencies:
  pip install google-genai pillow opencv-python numpy

Env:
  export GOOGLE_CLOUD_PROJECT="your-project-id"
  export GOOGLE_CLOUD_LOCATION="us-central1"
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import io
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import cv2

from google import genai
from google.genai import types

# ---------------- CONFIG ----------------

ARCHETYPES = [
    {
        "name": "urban_highrise_condo",
        "tags": {
            "density": "urban", "type": "condo", "region_vibe": "generic",
            "price_tier": "high", "size_category": "medium", "era": "modern",
            "garage": "none", "yard": "none"
        },
    },
    {
        "name": "urban_midrise_condo",
        "tags": {
            "density": "urban", "type": "condo", "region_vibe": "generic",
            "price_tier": "mid", "size_category": "small", "era": "modern",
            "garage": "none", "yard": "none"
        },
    },
    {
        "name": "historic_brick_condo",
        "tags": {
            "density": "urban", "type": "condo", "region_vibe": "generic",
            "price_tier": "mid", "size_category": "medium", "era": "historic",
            "garage": "none", "yard": "none"
        },
    },
    {
        "name": "rowhouse_townhouse_block",
        "tags": {
            "density": "urban", "type": "townhome", "region_vibe": "generic",
            "price_tier": "mid", "size_category": "medium", "era": "vintage",
            "garage": "none", "yard": "small"
        },
    },
    {
        "name": "suburban_townhome_hoa",
        "tags": {
            "density": "suburban", "type": "townhome", "region_vibe": "generic",
            "price_tier": "mid", "size_category": "medium", "era": "modern",
            "garage": "1car", "yard": "small"
        },
    },
    {
        "name": "suburban_sfh_2000s",
        "tags": {
            "density": "suburban", "type": "sfh", "region_vibe": "generic",
            "price_tier": "mid", "size_category": "medium", "era": "modern",
            "garage": "2car", "yard": "large"
        },
    },
    {
        "name": "new_construction_sfh",
        "tags": {
            "density": "suburban", "type": "sfh", "region_vibe": "generic",
            "price_tier": "high", "size_category": "large", "era": "new",
            "garage": "2car", "yard": "large"
        },
    },
    {
        "name": "ranch_style_sfh",
        "tags": {
            "density": "suburban", "type": "sfh", "region_vibe": "generic",
            "price_tier": "mid", "size_category": "medium", "era": "vintage",
            "garage": "2car", "yard": "large"
        },
    },
    {
        "name": "craftsman_bungalow",
        "tags": {
            "density": "suburban", "type": "sfh", "region_vibe": "generic",
            "price_tier": "mid", "size_category": "small", "era": "historic",
            "garage": "1car", "yard": "small"
        },
    },
    {
        "name": "rural_farmhouse",
        "tags": {
            "density": "rural", "type": "sfh", "region_vibe": "generic",
            "price_tier": "mid", "size_category": "large", "era": "vintage",
            "garage": "2car", "yard": "large"
        },
    },
    {
        "name": "mountain_cabin",
        "tags": {
            "density": "rural", "type": "sfh", "region_vibe": "mountain",
            "price_tier": "high", "size_category": "medium", "era": "established",
            "garage": "1car", "yard": "large"
        },
    },
    {
        "name": "desert_stucco_sfh",
        "tags": {
            "density": "suburban", "type": "sfh", "region_vibe": "desert",
            "price_tier": "mid", "size_category": "medium", "era": "modern",
            "garage": "2car", "yard": "small"
        },
    },
    {
        "name": "coastal_beach_home",
        "tags": {
            "density": "suburban", "type": "sfh", "region_vibe": "coastal",
            "price_tier": "luxury", "size_category": "large", "era": "modern",
            "garage": "2car", "yard": "small"
        },
    },
    {
        "name": "small_multifamily_duplex",
        "tags": {
            "density": "urban", "type": "multifamily", "region_vibe": "generic",
            "price_tier": "mid", "size_category": "medium", "era": "established",
            "garage": "none", "yard": "small"
        },
    },
    {
        "name": "vacant_land_lot",
        "tags": {
            "density": "rural", "type": "land", "region_vibe": "generic",
            "price_tier": "starter", "size_category": "large", "era": "none",
            "garage": "none", "yard": "none"
        },
    },
]

IMAGES_PER_ARCHETYPE = 12

OUT_DIR = Path("./synthetic_photos")
MANIFEST_PATH = OUT_DIR / "manifest.jsonl"

# Nano Banana / Imagen 3 models often prefer specific sizes
WIDTH = 1536
HEIGHT = 1024

MAX_IMAGE_ATTEMPTS = 4
SLEEP_BETWEEN_CALLS_SEC = 1.0

ENABLE_FACE_QC = False  # Redundant: API uses person_generation="dont_allow"
ENABLE_BLUR_QC = True

HAAR_FACE_XML = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# Model IDs
TEXT_MODEL = "gemini-2.5-flash"
IMAGE_MODEL = "imagen-3.0-generate-001" # This is the standard Vertex ID for Imagen 3

# ---------------- CLIENT SETUP ----------------

def get_client() -> genai.Client:
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
    
    #if not project:
    #    raise ValueError("GOOGLE_CLOUD_PROJECT environment variable is required for Vertex AI.")
    
    return genai.Client(
        vertexai=True,
     #   project=project,
     #   location=location
    )

# ---------------- DATA ----------------

@dataclasses.dataclass
class PromptItem:
    archetype: str
    idx: int
    filename: str
    prompt: str
    negative_prompt: str
    tags: Dict[str, str]
    seed: Optional[int] = None

@dataclasses.dataclass
class ImageResult:
    image_bytes: bytes
    content_type: str

# ---------------- UTIL ----------------

def stable_seed(*parts: str) -> int:
    h = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return int(h[:8], 16)

def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()

def ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

def pil_from_bytes(img_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")

# ---------------- LLM PROMPT BATCH ----------------

PROMPT_SYSTEM = (
    "You are an expert real estate photographer and prompt engineer.\n"
    "Generate a prompt for a synthetic real-estate EXTERIOR hero photo.\n"
    "Constraints:\n"
    "- Photorealistic, ultra-high-end professional real estate photography (architectural digest style).\n"
    "- Exterior hero photo only.\n"
    "- NO PEOPLE, NO ANIMALS.\n"
    "- No readable text, no watermarks, no logos.\n"
    "- Avoid recognizable landmarks/skylines.\n"
    "- Include technical specs: wide-angle 24mm, f/8, sharp focus, perfectly straight verticals.\n"
    "- Vary: lighting (golden hour, twilight, bright overcast), textures, landscaping.\n"
    "Return ONLY a JSON object: {\"prompt\": string, \"negative_prompt\": string}\n"
)


def llm_generate_single_prompt(
    client: genai.Client,
    archetype: str,
    idx: int,
    max_retries: int = 5,
) -> Dict[str, str]:
    """Generate a single prompt with rate limit handling."""
    user_request = f"Generate a unique prompt for archetype: {archetype}, variant #{idx}"

    for retry in range(max_retries):
        try:
            response = client.models.generate_content(
                model=TEXT_MODEL,
                contents=user_request,
                config=types.GenerateContentConfig(
                    system_instruction=PROMPT_SYSTEM,
                    response_mime_type="application/json",
                    temperature=0.9
                )
            )
            return json.loads(response.text)
        except Exception as e:
            err_str = str(e).lower()
            if "429" in str(e) or "rate limit" in err_str or "quota" in err_str:
                wait = (2 ** retry) + random.uniform(0, 1)
                print(f"    Rate limited, waiting {wait:.1f}s (retry {retry + 1}/{max_retries})")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Failed to generate prompt after {max_retries} retries")


def llm_generate_prompt_batch(
    client: genai.Client,
    archetypes: List[Dict[str, Any]],
    per_archetype: int,
) -> List[PromptItem]:
    """Generate prompts one LLM call at a time."""
    tag_map = {a["name"]: a["tags"] for a in archetypes}
    items: List[PromptItem] = []
    total = len(archetypes) * per_archetype

    for arch_info in archetypes:
        arch = arch_info["name"]
        for idx in range(1, per_archetype + 1):
            count = len(items) + 1
            print(f"    [{count}/{total}] {arch} #{idx:02d}", end=" ", flush=True)

            data = llm_generate_single_prompt(client, arch, idx)

            filename = f"{arch}_{idx:02d}.jpg"
            prompt = data["prompt"]
            items.append(
                PromptItem(
                    archetype=arch,
                    idx=idx,
                    filename=filename,
                    prompt=prompt,
                    negative_prompt=data.get("negative_prompt", ""),
                    tags=dict(tag_map.get(arch, {})),
                    seed=stable_seed(arch, str(idx)),
                )
            )
            preview = prompt[:80] + "..." if len(prompt) > 80 else prompt
            print(f"\n        {preview}")
            time.sleep(0.1)  # Minimal delay between calls

    return items

# ---------------- IMAGE GENERATION ----------------

def generate_images(client: genai.Client, prompt: str, num_images: int = 1) -> List[ImageResult]:
    """
    Calls Imagen 3 via Vertex AI, returns multiple images.
    """
    response = client.models.generate_images(
        model=IMAGE_MODEL,
        prompt=prompt,
        config=types.GenerateImagesConfig(
            number_of_images=num_images,
            aspect_ratio="4:3",  # Landscape ratio for real estate exteriors
            output_mime_type="image/jpeg",
            include_rai_reason=True,
            person_generation="dont_allow",  # No people in real estate photos
        )
    )

    return [
        ImageResult(image_bytes=img.image.image_bytes, content_type="image/jpeg")
        for img in response.generated_images
    ]


def generate_with_backoff(
    client: genai.Client,
    item: PromptItem,
    num_images: int = 1,
    max_retries: int = 6,
) -> List[ImageResult]:
    """Handles rate limits with exponential backoff."""
    for retry in range(max_retries):
        try:
            return generate_images(client, item.prompt, num_images)
        except Exception as e:
            err_str = str(e).lower()
            if "429" in str(e) or "rate limit" in err_str or "quota" in err_str:
                wait = (2 ** retry) + random.uniform(0, 1)
                print(f"Rate limited, waiting {wait:.1f}s (retry {retry + 1}/{max_retries}): {e}")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Failed after {max_retries} retries due to rate limiting")

# ---------------- QC (LIGHTWEIGHT) ----------------

def has_face(img: Image.Image) -> bool:
    face_cascade = cv2.CascadeClassifier(HAAR_FACE_XML)
    cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    return len(faces) > 0

def is_too_blurry(img: Image.Image) -> bool:
    cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    fm = cv2.Laplacian(gray, cv2.CV_64F).var()
    return fm < 80.0

def fails_qc(img_bytes: bytes) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    img = pil_from_bytes(img_bytes)

    if ENABLE_FACE_QC and has_face(img):
        reasons.append("face_detected")
    if ENABLE_BLUR_QC and is_too_blurry(img):
        reasons.append("blurry")

    return (len(reasons) > 0), reasons

# ---------------- SAVE + MANIFEST ----------------

def save_image_bytes(img_bytes: bytes, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(img_bytes)

def append_manifest(record: Dict[str, Any]) -> None:
    with MANIFEST_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

# ---------------- MAIN ----------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic real estate exterior photos"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate prompts only, skip image generation",
    )
    parser.add_argument(
        "--regenerate-prompts",
        action="store_true",
        help="Force regeneration of prompts even if prompt_batch.json exists",
    )
    parser.add_argument(
        "--per-archetype", "-n",
        type=int,
        default=IMAGES_PER_ARCHETYPE,
        help=f"Number of prompts per archetype (default: {IMAGES_PER_ARCHETYPE})",
    )
    parser.add_argument(
        "--images-per-prompt", "-i",
        type=int,
        default=1,
        choices=[1, 2, 3, 4],
        help="Number of images to generate per prompt (default: 1, max: 4)",
    )
    return parser.parse_args()


def load_prompt_batch(path: Path) -> List[PromptItem]:
    """Load prompt items from an existing JSON file."""
    with path.open("r", encoding="utf-8") as f:
        raw_items = json.load(f)
    return [
        PromptItem(
            archetype=p["archetype"],
            idx=p["idx"],
            filename=p["filename"],
            prompt=p["prompt"],
            negative_prompt=p["negative_prompt"],
            tags=p["tags"],
            seed=p.get("seed"),
        )
        for p in raw_items
    ]


def run(dry_run: bool = False, regenerate_prompts: bool = False, per_archetype: int = IMAGES_PER_ARCHETYPE, images_per_prompt: int = 1) -> None:
    ensure_dirs()

    try:
        client = get_client()
    except ValueError as e:
        print(f"FATAL: {e}")
        return

    prompt_batch_path = OUT_DIR / "prompt_batch.json"

    # Resume from existing prompt batch if available
    expected_count = per_archetype * len(ARCHETYPES)
    if prompt_batch_path.exists() and not regenerate_prompts:
        print(f"--- Resuming from existing {prompt_batch_path} ---")
        prompt_items = load_prompt_batch(prompt_batch_path)
        print(f"    Loaded {len(prompt_items)} prompts")
        if len(prompt_items) != expected_count:
            print(f"    WARNING: Expected {expected_count} prompts ({per_archetype} x {len(ARCHETYPES)} archetypes)")
            print(f"    Use --regenerate-prompts to create a new batch")
    else:
        print(f"--- Generating Prompt Batch with {TEXT_MODEL} ---")
        try:
            prompt_items = llm_generate_prompt_batch(
                client=client,
                archetypes=ARCHETYPES,
                per_archetype=per_archetype,
            )
        except json.JSONDecodeError as e:
            print(f"FATAL: LLM returned invalid JSON: {e}")
            return
        except KeyError as e:
            print(f"FATAL: LLM response missing expected key: {e}")
            return

        prompt_batch_path.write_text(
            json.dumps([dataclasses.asdict(p) for p in prompt_items], indent=2),
            encoding="utf-8",
        )
        print(f"    Saved {len(prompt_items)} prompts to {prompt_batch_path}")

    if dry_run:
        total_images = len(prompt_items) * images_per_prompt
        print("\n--- Dry Run: Prompts Preview ---")
        for item in prompt_items:
            print(f"\n[{item.archetype} #{item.idx:02d}] {item.filename}")
            print(f"  Prompt: {item.prompt[:100]}..." if len(item.prompt) > 100 else f"  Prompt: {item.prompt}")
            print(f"  Negative: {item.negative_prompt[:80]}..." if len(item.negative_prompt) > 80 else f"  Negative: {item.negative_prompt}")
        print(f"\n--- Dry run complete. {len(prompt_items)} prompts x {images_per_prompt} images = {total_images} total. ---")
        print(f"    Run without --dry-run to generate images.")
        return

    # Build list of all image paths we need to generate
    image_suffixes = ["a", "b", "c", "d"][:images_per_prompt]

    def get_image_filename(base_filename: str, suffix: str) -> str:
        if images_per_prompt == 1:
            return base_filename
        name, ext = base_filename.rsplit(".", 1)
        return f"{name}_{suffix}.{ext}"

    # Count how many already exist
    total_images = len(prompt_items) * images_per_prompt
    existing = 0
    for item in prompt_items:
        for suffix in image_suffixes:
            fname = get_image_filename(item.filename, suffix)
            if (OUT_DIR / item.archetype / fname).exists():
                existing += 1

    remaining = total_images - existing
    print(f"--- Generating Images with {IMAGE_MODEL} ---")
    print(f"    {images_per_prompt} image(s) per prompt, {total_images} total")
    print(f"    {existing} already exist, {remaining} remaining")

    img_count = 0
    for i, item in enumerate(prompt_items):
        # Check which images we still need for this prompt
        needed_suffixes = []
        for suffix in image_suffixes:
            fname = get_image_filename(item.filename, suffix)
            if not (OUT_DIR / item.archetype / fname).exists():
                needed_suffixes.append(suffix)

        if not needed_suffixes:
            img_count += images_per_prompt
            continue

        attempt = 0
        last_reasons: List[str] = []

        while attempt < MAX_IMAGE_ATTEMPTS and needed_suffixes:
            attempt += 1
            try:
                img_results = generate_with_backoff(client, item, num_images=len(needed_suffixes))

                saved_this_attempt = []
                for img_res, suffix in zip(img_results, needed_suffixes[:]):
                    fname = get_image_filename(item.filename, suffix)
                    out_path = OUT_DIR / item.archetype / fname

                    bad, reasons = fails_qc(img_res.image_bytes)

                    if not bad:
                        save_image_bytes(img_res.image_bytes, out_path)
                        append_manifest({
                            "ts": now_iso(),
                            "archetype": item.archetype,
                            "idx": item.idx,
                            "variant": suffix,
                            "filename": str(out_path.relative_to(OUT_DIR)),
                            "prompt": item.prompt,
                            "negative_prompt": item.negative_prompt,
                            "tags": item.tags,
                            "attempt": attempt,
                            "qc": {"passed": True, "reasons": []},
                            "width": WIDTH,
                            "height": HEIGHT,
                            "seed": item.seed,
                            "model": IMAGE_MODEL
                        })
                        saved_this_attempt.append(suffix)
                        img_count += 1
                        print(f"OK  [{img_count}/{total_images}] {item.archetype} {item.idx:02d}{suffix} -> {out_path}")
                    else:
                        last_reasons = reasons
                        print(f"QC_FAIL {item.archetype} {item.idx:02d}{suffix} (attempt {attempt}): {reasons}")

                # Remove successfully saved from needed list
                for suffix in saved_this_attempt:
                    needed_suffixes.remove(suffix)

                if needed_suffixes:
                    time.sleep(SLEEP_BETWEEN_CALLS_SEC)

            except RuntimeError as e:
                print(f"FATAL: {e}")
                print("    Run again later to resume.")
                return

            except Exception as e:
                print(f"ERROR {item.archetype} {item.idx:02d} (attempt {attempt}): {e}")
                time.sleep(SLEEP_BETWEEN_CALLS_SEC)

        # Log failures for images we couldn't generate
        for suffix in needed_suffixes:
            fname = get_image_filename(item.filename, suffix)
            out_path = OUT_DIR / item.archetype / fname
            append_manifest({
                "ts": now_iso(),
                "archetype": item.archetype,
                "idx": item.idx,
                "variant": suffix,
                "filename": str(out_path.relative_to(OUT_DIR)),
                "prompt": item.prompt,
                "negative_prompt": item.negative_prompt,
                "tags": item.tags,
                "attempt": attempt,
                "qc": {"passed": False, "reasons": last_reasons},
                "width": WIDTH,
                "height": HEIGHT,
                "seed": item.seed,
                "model": IMAGE_MODEL,
            })
            print(f"GIVE_UP {item.archetype} {item.idx:02d}{suffix} after {attempt} attempts")

    print("--- Done ---")


if __name__ == "__main__":
    args = parse_args()
    run(
        dry_run=args.dry_run,
        regenerate_prompts=args.regenerate_prompts,
        per_archetype=args.per_archetype,
        images_per_prompt=args.images_per_prompt,
    )