"""
State Hero Image Generator

Generates one hero image per US state (48 contiguous) for website landing pages.
Uses Gemini to generate state-appropriate prompts, Imagen 3 for generation,
then optimizes to WebP for web delivery.

Output: ./state_heroes/{STATE_CODE}_hero.webp
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from google import genai
from google.genai import types

# ---------------- CONFIG ----------------

# 48 contiguous US states (excluding Alaska and Hawaii)
STATES = [
    ("AL", "Alabama"),
    ("AZ", "Arizona"),
    ("AR", "Arkansas"),
    ("CA", "California"),
    ("CO", "Colorado"),
    ("CT", "Connecticut"),
    ("DE", "Delaware"),
    ("FL", "Florida"),
    ("GA", "Georgia"),
    ("ID", "Idaho"),
    ("IL", "Illinois"),
    ("IN", "Indiana"),
    ("IA", "Iowa"),
    ("KS", "Kansas"),
    ("KY", "Kentucky"),
    ("LA", "Louisiana"),
    ("ME", "Maine"),
    ("MD", "Maryland"),
    ("MA", "Massachusetts"),
    ("MI", "Michigan"),
    ("MN", "Minnesota"),
    ("MS", "Mississippi"),
    ("MO", "Missouri"),
    ("MT", "Montana"),
    ("NE", "Nebraska"),
    ("NV", "Nevada"),
    ("NH", "New Hampshire"),
    ("NJ", "New Jersey"),
    ("NM", "New Mexico"),
    ("NY", "New York"),
    ("NC", "North Carolina"),
    ("ND", "North Dakota"),
    ("OH", "Ohio"),
    ("OK", "Oklahoma"),
    ("OR", "Oregon"),
    ("PA", "Pennsylvania"),
    ("RI", "Rhode Island"),
    ("SC", "South Carolina"),
    ("SD", "South Dakota"),
    ("TN", "Tennessee"),
    ("TX", "Texas"),
    ("UT", "Utah"),
    ("VT", "Vermont"),
    ("VA", "Virginia"),
    ("WA", "Washington"),
    ("WV", "West Virginia"),
    ("WI", "Wisconsin"),
    ("WY", "Wyoming"),
]

OUT_DIR = Path("./state_heroes")
MANIFEST_PATH = OUT_DIR / "manifest.json"

# Imagen 3 supported aspect ratios - using 16:9 for hero images
ASPECT_RATIO = "16:9"

MAX_IMAGE_ATTEMPTS = 4
SLEEP_BETWEEN_CALLS_SEC = 1.0

# Target file size for WebP optimization
TARGET_SIZE_KB = 200

# Model IDs
TEXT_MODEL = "gemini-2.5-flash"
IMAGE_MODEL = "imagen-3.0-generate-001"

# ---------------- CLIENT SETUP ----------------

def get_client() -> genai.Client:
    return genai.Client(vertexai=True)

# ---------------- PROMPT GENERATION ----------------

PROMPT_SYSTEM = """\
You are an expert landscape and architectural photographer creating prompts for state hero images on a real estate website.

Generate a prompt for a wide landscape hero image representing the given US state. The image will have text overlaid on it, so follow these composition rules:

COMPOSITION REQUIREMENTS:
- Visual interest should be at the EDGES and CORNERS, not dead center
- The middle third of the image should avoid bright whites or strong focal points (text overlay area)
- Top third can be lighter (sky, clouds work well)
- Bottom third can be busier/darker

STYLE REQUIREMENTS:
- Photorealistic wide landscape, 16:9 aspect ratio
- Golden hour, dusk, or overcast lighting - NO harsh midday sun or bright whites
- Mid-to-dark overall exposure, slightly moody/atmospheric
- Warm, inviting, aspirational mood - "I want to live there"
- Moderate saturation - not oversaturated or flat
- NO people as main subjects
- NO readable text, signs, watermarks, or logos

SUBJECT OPTIONS (pick what's most iconic for the state):
- State-iconic landscapes (mountains, coastlines, deserts, forests, plains)
- Recognizable skylines or cityscapes (positioned to edges)
- Notable architecture or historic buildings
- Charming neighborhoods or small-town scenes

Return ONLY a JSON object with this exact structure:
{"prompt": "your detailed prompt here", "scene_type": "landscape|skyline|architecture|neighborhood"}
"""


def generate_state_prompt(
    client: genai.Client,
    state_code: str,
    state_name: str,
    max_retries: int = 5,
) -> Dict[str, str]:
    """Generate a prompt for a specific state."""
    user_request = f"Generate a hero image prompt for {state_name} ({state_code})"

    for retry in range(max_retries):
        try:
            response = client.models.generate_content(
                model=TEXT_MODEL,
                contents=user_request,
                config=types.GenerateContentConfig(
                    system_instruction=PROMPT_SYSTEM,
                    response_mime_type="application/json",
                    temperature=0.9,
                ),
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


# ---------------- IMAGE GENERATION ----------------

def generate_image(client: genai.Client, prompt: str) -> bytes:
    """Generate a single image with Imagen 3."""
    response = client.models.generate_images(
        model=IMAGE_MODEL,
        prompt=prompt,
        config=types.GenerateImagesConfig(
            number_of_images=1,
            aspect_ratio=ASPECT_RATIO,
            output_mime_type="image/jpeg",
            include_rai_reason=True,
            person_generation="dont_allow",
        ),
    )
    return response.generated_images[0].image.image_bytes


def generate_with_backoff(
    client: genai.Client,
    prompt: str,
    max_retries: int = 6,
) -> bytes:
    """Generate image with exponential backoff for rate limits."""
    for retry in range(max_retries):
        try:
            return generate_image(client, prompt)
        except Exception as e:
            err_str = str(e).lower()
            if "429" in str(e) or "rate limit" in err_str or "quota" in err_str:
                wait = (2 ** retry) + random.uniform(0, 1)
                print(f"    Rate limited, waiting {wait:.1f}s (retry {retry + 1}/{max_retries})")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Failed after {max_retries} retries due to rate limiting")


# ---------------- IMAGE OPTIMIZATION ----------------

def optimize_to_webp(jpeg_bytes: bytes, target_kb: int = TARGET_SIZE_KB) -> bytes:
    """Convert JPEG to WebP, optimizing to hit target file size."""
    img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")

    # Resize to exact target dimensions (1600x900)
    img = img.resize((1600, 900), Image.LANCZOS)

    # Binary search for optimal quality
    min_q, max_q = 20, 95
    best_bytes = None
    best_quality = max_q

    while min_q <= max_q:
        mid_q = (min_q + max_q) // 2
        buf = io.BytesIO()
        img.save(buf, "WEBP", quality=mid_q)
        size_kb = buf.tell() / 1024

        if size_kb <= target_kb:
            best_bytes = buf.getvalue()
            best_quality = mid_q
            min_q = mid_q + 1  # Try higher quality
        else:
            max_q = mid_q - 1  # Need lower quality

    # If even lowest quality is too big, use it anyway
    if best_bytes is None:
        buf = io.BytesIO()
        img.save(buf, "WEBP", quality=20)
        best_bytes = buf.getvalue()
        best_quality = 20

    return best_bytes, best_quality


# ---------------- MAIN ----------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate state hero images for website"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate prompts only, skip image generation",
    )
    parser.add_argument(
        "--states",
        type=str,
        help="Comma-separated state codes to generate (e.g., 'CA,TX,NY'). Default: all 48",
    )
    parser.add_argument(
        "--regenerate-prompts",
        action="store_true",
        help="Force regeneration of prompts even if they exist in manifest",
    )
    return parser.parse_args()


def load_manifest() -> Dict[str, Any]:
    """Load existing manifest or return empty dict."""
    if MANIFEST_PATH.exists():
        with MANIFEST_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {"states": {}}


def save_manifest(manifest: Dict[str, Any]) -> None:
    """Save manifest to disk."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def run(
    dry_run: bool = False,
    state_filter: Optional[List[str]] = None,
    regenerate_prompts: bool = False,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    client = get_client()
    manifest = load_manifest()

    # Filter states if specified
    states_to_process = STATES
    if state_filter:
        state_filter_upper = [s.upper() for s in state_filter]
        states_to_process = [(code, name) for code, name in STATES if code in state_filter_upper]
        if not states_to_process:
            print(f"ERROR: No valid state codes in filter: {state_filter}")
            return

    print(f"--- State Hero Image Generator ---")
    print(f"    States to process: {len(states_to_process)}")
    print(f"    Output directory: {OUT_DIR}")
    print()

    # Phase 1: Generate prompts
    print("--- Phase 1: Generating Prompts ---")
    for i, (code, name) in enumerate(states_to_process):
        existing = manifest.get("states", {}).get(code, {})

        if existing.get("prompt") and not regenerate_prompts:
            print(f"[{i+1}/{len(states_to_process)}] {code} - {name}: Using cached prompt")
            continue

        print(f"[{i+1}/{len(states_to_process)}] {code} - {name}: Generating prompt...", end=" ", flush=True)

        try:
            result = generate_state_prompt(client, code, name)
            prompt = result["prompt"]
            scene_type = result.get("scene_type", "unknown")

            if "states" not in manifest:
                manifest["states"] = {}
            manifest["states"][code] = {
                "state_name": name,
                "prompt": prompt,
                "scene_type": scene_type,
                "generated": False,
            }
            save_manifest(manifest)

            preview = prompt[:70] + "..." if len(prompt) > 70 else prompt
            print(f"OK ({scene_type})")
            print(f"        {preview}")
        except Exception as e:
            print(f"ERROR: {e}")

        time.sleep(0.2)  # Brief pause between LLM calls

    if dry_run:
        print("\n--- Dry Run Complete ---")
        print("Prompts saved to manifest. Run without --dry-run to generate images.")
        return

    # Phase 2: Generate images
    print("\n--- Phase 2: Generating Images ---")

    for i, (code, name) in enumerate(states_to_process):
        out_path = OUT_DIR / f"{code}_hero.webp"
        state_data = manifest.get("states", {}).get(code, {})

        if out_path.exists() and state_data.get("generated"):
            print(f"[{i+1}/{len(states_to_process)}] {code} - {name}: Already exists, skipping")
            continue

        prompt = state_data.get("prompt")
        if not prompt:
            print(f"[{i+1}/{len(states_to_process)}] {code} - {name}: No prompt found, skipping")
            continue

        print(f"[{i+1}/{len(states_to_process)}] {code} - {name}: Generating...", end=" ", flush=True)

        for attempt in range(MAX_IMAGE_ATTEMPTS):
            try:
                # Generate JPEG
                jpeg_bytes = generate_with_backoff(client, prompt)

                # Convert to optimized WebP
                webp_bytes, quality = optimize_to_webp(jpeg_bytes)
                size_kb = len(webp_bytes) / 1024

                # Save
                out_path.write_bytes(webp_bytes)

                # Update manifest
                manifest["states"][code]["generated"] = True
                manifest["states"][code]["file"] = str(out_path.name)
                manifest["states"][code]["size_kb"] = round(size_kb, 1)
                manifest["states"][code]["webp_quality"] = quality
                save_manifest(manifest)

                print(f"OK ({size_kb:.1f}KB, q={quality})")
                break

            except Exception as e:
                if attempt < MAX_IMAGE_ATTEMPTS - 1:
                    print(f"retry {attempt + 1}...", end=" ", flush=True)
                    time.sleep(SLEEP_BETWEEN_CALLS_SEC)
                else:
                    print(f"FAILED after {MAX_IMAGE_ATTEMPTS} attempts: {e}")

        time.sleep(SLEEP_BETWEEN_CALLS_SEC)

    # Summary
    print("\n--- Complete ---")
    generated = sum(1 for s in manifest.get("states", {}).values() if s.get("generated"))
    print(f"    Generated: {generated}/{len(states_to_process)} states")
    print(f"    Output: {OUT_DIR}/")


if __name__ == "__main__":
    args = parse_args()

    state_filter = None
    if args.states:
        state_filter = [s.strip() for s in args.states.split(",")]

    run(
        dry_run=args.dry_run,
        state_filter=state_filter,
        regenerate_prompts=args.regenerate_prompts,
    )
