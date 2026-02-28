# gen_photos

Synthetic real-estate exterior photo pipeline using Google's Vertex AI.

## Architecture

- `main.py` - Main pipeline script
  - Uses Gemini 2.5 Flash (`TEXT_MODEL`) to generate prompt batches as structured JSON
  - Uses Imagen 3 (`IMAGE_MODEL`) via Vertex AI for image generation
  - Includes QC checks: face detection (Haar cascade) and blur detection (Laplacian variance)
  - Outputs to `./synthetic_photos/` with a JSONL manifest

## Key APIs

- `client.models.generate_content()` - Text generation (Gemini)
- `client.models.generate_images()` - Image generation (Imagen 3)

## Bugs Fixed (2026-01-29)

1. **False positive rate limit detection**: The check `"rate" in err_str` matched "gene**rate**_image" in AttributeError messages, causing non-rate-limit errors to be retried with backoff. Fixed by checking for `"rate limit"` instead.

2. **Wrong API method**: Was calling `generate_image` (singular) but the google-genai SDK method is `generate_images` (plural).

3. **Wrong config type**: Was using `types.GenerateImageConfig` (singular) but the google-genai SDK type is `types.GenerateImagesConfig` (plural).

4. **Deprecated negative_prompt**: Imagen 3 no longer supports `negative_prompt` parameter - causes 400 INVALID_ARGUMENT. Removed from config.

5. **Wrong image bytes access**: Was using `image.image_bytes` but correct path is `image.image.image_bytes` (GeneratedImage has `.image` property containing the actual image data).

6. **Invalid aspect ratio**: `3:2` is listed in SDK type hints but rejected by Imagen 3 API with 400 INVALID_ARGUMENT. Changed to `4:3`.

## google-genai SDK Reference

### generate_images() method
```python
response = client.models.generate_images(
    model="imagen-3.0-generate-001",
    prompt="...",
    config=types.GenerateImagesConfig(...)
)
```

### GenerateImagesConfig fields
| Parameter | Type | Description |
|-----------|------|-------------|
| `number_of_images` | int | 1-4 images per request |
| `aspect_ratio` | str | `"1:1"`, `"3:4"`, `"4:3"`, `"9:16"`, `"16:9"` |
| `output_mime_type` | str | `"image/jpeg"` or `"image/png"` |
| `person_generation` | str | `"dont_allow"`, `"allow_adult"`, `"allow_all"` |
| `safety_filter_level` | str | `"block_low_and_above"`, `"block_medium_and_above"`, `"block_only_high"` |
| `include_rai_reason` | bool | Include filtering reason in response |
| `add_watermark` | bool | SynthID watermark (default: true) |

**Not supported**: `negative_prompt` (deprecated), `seed` (requires watermark disabled)

### Response structure
```python
response.generated_images[0].image.image_bytes  # raw bytes
response.generated_images[0].image.save("out.jpg")  # convenience method
```

## Usage

```bash
# Dry run - generate prompts only
python main.py --dry-run

# Generate images (resumes from existing prompt_batch.json)
python main.py

# Force regenerate prompts
python main.py --regenerate-prompts

# Custom count per archetype
python main.py -n 5
```

## Environment

Requires:
- `GOOGLE_CLOUD_PROJECT` - GCP project ID
- `GOOGLE_CLOUD_LOCATION` - Region (default: us-central1)
