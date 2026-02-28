"""
Generate thumbnails from synthetic real-estate photos.

Specs:
- 800×600 (4:3 aspect ratio, 2x retina for 400×300 display)
- WebP format at 80% quality
- Maintains directory structure from source

Usage:
    python thumbnails.py                    # Process all images
    python thumbnails.py --dry-run          # Preview without writing
    python thumbnails.py --quality 75       # Custom quality (1-100)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

# ---------------- CONFIG ----------------

SOURCE_DIR = Path("./synthetic_photos")
THUMB_DIR = Path("./synthetic_photos_thumbnails")

THUMB_WIDTH = 800
THUMB_HEIGHT = 600
WEBP_QUALITY = 80  # 75-80 is good balance for property photos


# ---------------- THUMBNAIL GENERATION ----------------

def create_thumbnail(src_path: Path, dst_path: Path, quality: int = WEBP_QUALITY) -> None:
    """
    Create a 800×600 WebP thumbnail from source image.

    Uses LANCZOS resampling for high-quality downscaling.
    Crops to 4:3 center if source aspect ratio differs.
    """
    with Image.open(src_path) as img:
        img = img.convert("RGB")

        # Calculate crop box for 4:3 aspect ratio (center crop)
        src_w, src_h = img.size
        target_ratio = THUMB_WIDTH / THUMB_HEIGHT  # 4:3 = 1.333...
        src_ratio = src_w / src_h

        if src_ratio > target_ratio:
            # Source is wider than target - crop sides
            new_w = int(src_h * target_ratio)
            left = (src_w - new_w) // 2
            img = img.crop((left, 0, left + new_w, src_h))
        elif src_ratio < target_ratio:
            # Source is taller than target - crop top/bottom
            new_h = int(src_w / target_ratio)
            top = (src_h - new_h) // 2
            img = img.crop((0, top, src_w, top + new_h))

        # Resize to target dimensions
        img = img.resize((THUMB_WIDTH, THUMB_HEIGHT), Image.LANCZOS)

        # Save as WebP
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst_path, "WEBP", quality=quality)


def find_source_images(src_dir: Path) -> list[Path]:
    """Find all JPEG images in source directory tree."""
    return sorted(src_dir.glob("**/*.jpg"))


def get_thumbnail_path(src_path: Path, src_dir: Path, dst_dir: Path) -> Path:
    """Convert source image path to thumbnail path (.jpg -> .webp)."""
    rel_path = src_path.relative_to(src_dir)
    return dst_dir / rel_path.with_suffix(".webp")


# ---------------- MAIN ----------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate thumbnails from synthetic real-estate photos"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would be done without writing files",
    )
    parser.add_argument(
        "--quality", "-q",
        type=int,
        default=WEBP_QUALITY,
        choices=range(1, 101),
        metavar="1-100",
        help=f"WebP quality (default: {WEBP_QUALITY})",
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Regenerate thumbnails even if they exist",
    )
    return parser.parse_args()


def run(dry_run: bool = False, quality: int = WEBP_QUALITY, force: bool = False) -> None:
    if not SOURCE_DIR.exists():
        print(f"ERROR: Source directory not found: {SOURCE_DIR}")
        return

    source_images = find_source_images(SOURCE_DIR)
    print(f"Found {len(source_images)} source images in {SOURCE_DIR}")

    if not source_images:
        return

    created = 0
    skipped = 0

    for src_path in source_images:
        dst_path = get_thumbnail_path(src_path, SOURCE_DIR, THUMB_DIR)

        if dst_path.exists() and not force:
            skipped += 1
            continue

        if dry_run:
            print(f"  [DRY-RUN] {src_path.name} -> {dst_path.relative_to(THUMB_DIR)}")
            created += 1
        else:
            try:
                create_thumbnail(src_path, dst_path, quality)
                created += 1
                print(f"  OK {dst_path.relative_to(THUMB_DIR)}")
            except Exception as e:
                print(f"  ERROR {src_path.name}: {e}")

    print(f"\nDone: {created} created, {skipped} skipped (already exist)")
    if dry_run:
        print(f"Output would be in: {THUMB_DIR}")
    else:
        print(f"Output: {THUMB_DIR}")


if __name__ == "__main__":
    args = parse_args()
    run(dry_run=args.dry_run, quality=args.quality, force=args.force)
