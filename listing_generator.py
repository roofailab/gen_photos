"""
Synthetic real estate listing generator.

Generates fake listings distributed across the US lower 48 states,
then matches each to the most appropriate photo from the manifest.

Usage:
    python listing_generator.py --dry-run     # Preview distribution only
    python listing_generator.py               # Generate 100 listings per state (auto-resumes)
    python listing_generator.py --reset       # Clear progress and start fresh
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

# -------------------- CONFIG --------------------

TEXT_MODEL = "gemini-2.5-flash"
MANIFEST_PATH = Path("./synthetic_photos/manifest.jsonl")
OUTPUT_PATH = Path("./listings.jsonl")
PROGRESS_PATH = Path("./listings_progress.json")

LISTINGS_PER_STATE = 100
BATCH_SIZE = 10  # Listings per LLM call

# -------------------- REGIONS --------------------

REGIONS = {
    "NORTHEAST": {
        "states": ["CT", "DE", "MA", "MD", "ME", "NH", "NJ", "NY", "PA", "RI", "VT"],
        "allowed_vibes": ["generic"],
        "metros": {
            "NY": ["New York", "Buffalo", "Albany", "Syracuse", "Rochester"],
            "MA": ["Boston", "Worcester", "Springfield", "Cambridge", "Lowell"],
            "PA": ["Philadelphia", "Pittsburgh", "Allentown", "Erie", "Reading"],
            "NJ": ["Newark", "Jersey City", "Trenton", "Camden", "Paterson"],
            "MD": ["Baltimore", "Bethesda", "Silver Spring", "Rockville", "Annapolis"],
            "CT": ["Hartford", "New Haven", "Stamford", "Bridgeport", "Waterbury"],
            "ME": ["Portland", "Bangor", "Lewiston", "Augusta"],
            "NH": ["Manchester", "Nashua", "Concord", "Dover"],
            "VT": ["Burlington", "Montpelier", "Rutland", "Brattleboro"],
            "RI": ["Providence", "Warwick", "Cranston", "Newport"],
            "DE": ["Wilmington", "Dover", "Newark", "Middletown"],
        },
        "price_multiplier": 1.3,
    },
    "SOUTHEAST": {
        "states": ["AL", "AR", "FL", "GA", "KY", "LA", "MS", "NC", "SC", "TN", "VA", "WV"],
        "allowed_vibes": ["generic", "coastal"],
        "coastal_states": ["FL", "GA", "NC", "SC"],
        "metros": {
            "FL": ["Miami", "Tampa", "Orlando", "Jacksonville", "Fort Lauderdale", "West Palm Beach"],
            "GA": ["Atlanta", "Savannah", "Augusta", "Columbus", "Macon"],
            "NC": ["Charlotte", "Raleigh", "Wilmington", "Durham", "Greensboro"],
            "SC": ["Charleston", "Columbia", "Greenville", "Myrtle Beach", "Spartanburg"],
            "TN": ["Nashville", "Memphis", "Knoxville", "Chattanooga", "Clarksville"],
            "VA": ["Richmond", "Virginia Beach", "Norfolk", "Arlington", "Alexandria"],
            "KY": ["Louisville", "Lexington", "Bowling Green", "Owensboro"],
            "LA": ["New Orleans", "Baton Rouge", "Shreveport", "Lafayette"],
            "AL": ["Birmingham", "Montgomery", "Mobile", "Huntsville", "Tuscaloosa"],
            "MS": ["Jackson", "Biloxi", "Gulfport", "Hattiesburg"],
            "AR": ["Little Rock", "Fayetteville", "Fort Smith", "Springdale"],
            "WV": ["Charleston", "Huntington", "Morgantown", "Parkersburg"],
        },
        "price_multiplier": 0.9,
    },
    "MIDWEST": {
        "states": ["IL", "IN", "IA", "MI", "MN", "MO", "OH", "WI"],
        "allowed_vibes": ["generic"],
        "metros": {
            "IL": ["Chicago", "Springfield", "Naperville", "Rockford", "Peoria"],
            "OH": ["Columbus", "Cleveland", "Cincinnati", "Toledo", "Akron"],
            "MI": ["Detroit", "Grand Rapids", "Ann Arbor", "Lansing", "Flint"],
            "IN": ["Indianapolis", "Fort Wayne", "Evansville", "South Bend", "Carmel"],
            "MN": ["Minneapolis", "St. Paul", "Rochester", "Duluth", "Bloomington"],
            "WI": ["Milwaukee", "Madison", "Green Bay", "Kenosha", "Racine"],
            "MO": ["St. Louis", "Kansas City", "Springfield", "Columbia", "Independence"],
            "IA": ["Des Moines", "Cedar Rapids", "Davenport", "Sioux City", "Iowa City"],
        },
        "price_multiplier": 0.85,
    },
    "PLAINS": {
        "states": ["KS", "NE", "ND", "OK", "SD"],
        "allowed_vibes": ["generic"],
        "metros": {
            "OK": ["Oklahoma City", "Tulsa", "Norman", "Broken Arrow", "Edmond"],
            "KS": ["Wichita", "Overland Park", "Kansas City", "Topeka", "Olathe"],
            "NE": ["Omaha", "Lincoln", "Bellevue", "Grand Island"],
            "SD": ["Sioux Falls", "Rapid City", "Aberdeen", "Brookings"],
            "ND": ["Fargo", "Bismarck", "Grand Forks", "Minot"],
        },
        "price_multiplier": 0.7,
    },
    "SOUTHWEST": {
        "states": ["AZ", "NV", "NM", "TX", "UT"],
        "allowed_vibes": ["generic", "desert"],
        "desert_states": ["AZ", "NV", "NM"],
        "metros": {
            "TX": ["Houston", "Dallas", "Austin", "San Antonio", "Fort Worth", "El Paso", "Plano"],
            "AZ": ["Phoenix", "Tucson", "Scottsdale", "Mesa", "Chandler", "Gilbert", "Tempe"],
            "NV": ["Las Vegas", "Reno", "Henderson", "North Las Vegas", "Sparks"],
            "NM": ["Albuquerque", "Santa Fe", "Las Cruces", "Rio Rancho", "Roswell"],
            "UT": ["Salt Lake City", "Provo", "Ogden", "St. George", "West Valley City"],
        },
        "price_multiplier": 1.0,
    },
    "MOUNTAIN": {
        "states": ["CO", "ID", "MT", "WY"],
        "allowed_vibes": ["generic", "mountain"],
        "metros": {
            "CO": ["Denver", "Colorado Springs", "Boulder", "Fort Collins", "Aurora", "Lakewood"],
            "ID": ["Boise", "Idaho Falls", "Meridian", "Nampa", "Pocatello"],
            "MT": ["Billings", "Missoula", "Bozeman", "Great Falls", "Helena"],
            "WY": ["Cheyenne", "Casper", "Jackson", "Laramie", "Gillette"],
        },
        "price_multiplier": 1.1,
    },
    "PACIFIC": {
        "states": ["CA", "OR", "WA"],
        "allowed_vibes": ["generic", "coastal", "mountain"],
        "coastal_states": ["CA", "OR", "WA"],
        "mountain_cities": ["Lake Tahoe", "Big Bear", "Bend", "Mammoth Lakes"],
        "metros": {
            "CA": ["Los Angeles", "San Francisco", "San Diego", "Sacramento", "San Jose", "Fresno", "Oakland"],
            "WA": ["Seattle", "Tacoma", "Spokane", "Bellevue", "Vancouver", "Everett"],
            "OR": ["Portland", "Eugene", "Salem", "Bend", "Medford", "Hillsboro"],
        },
        "price_multiplier": 1.5,
    },
}

# All lower 48 states in alphabetical order
ALL_STATES = sorted(
    state for region in REGIONS.values() for state in region["states"]
)

# Property type normalization (LLM might return variants)
PROPERTY_TYPE_MAP = {
    "sfh": "sfh",
    "single_family": "sfh",
    "single-family": "sfh",
    "house": "sfh",
    "condo": "condo",
    "condominium": "condo",
    "townhome": "townhome",
    "townhouse": "townhome",
    "multifamily": "multifamily",
    "multi-family": "multifamily",
    "duplex": "multifamily",
    "land": "land",
    "lot": "land",
    "vacant": "land",
}

# -------------------- DATA CLASSES --------------------


@dataclass
class Listing:
    id: str
    address: str
    city: str
    state: str
    zip: str
    price: int
    beds: int
    baths: float
    sqft: int
    year_built: int
    lot_size: float
    property_type: str
    description: str
    features: list[str]
    region: str
    density: str
    # MLS-style fields
    heating: str
    cooling: str
    hoa_fee: int
    property_tax: int
    parking: str
    garage_spaces: int
    stories: int
    basement: str
    construction: str
    roof_type: str
    exterior: str
    flooring: str
    fireplace: str
    pool: str
    appliances_included: list[str]
    water: str
    sewer: str
    school_district: str
    elementary_school: str
    middle_school: str
    high_school: str
    days_on_market: int
    mls_number: str
    status: str


@dataclass
class MatchedListing:
    listing: Listing
    photo_filename: str
    photo_match_score: int


# -------------------- PROGRESS TRACKING --------------------


def load_progress() -> dict:
    """Load progress from file, or return fresh state."""
    if PROGRESS_PATH.exists():
        with PROGRESS_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "completed_states": [],
        "current_state": None,
        "current_batch": 0,
        "total_listings": 0,
    }


def save_progress(progress: dict) -> None:
    """Save progress to file."""
    with PROGRESS_PATH.open("w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2)


def count_existing_listings() -> int:
    """Count listings already in output file."""
    if not OUTPUT_PATH.exists():
        return 0
    count = 0
    with OUTPUT_PATH.open("r", encoding="utf-8") as f:
        for _ in f:
            count += 1
    return count


# -------------------- CLIENT --------------------


def get_client() -> genai.Client:
    return genai.Client(vertexai=True)


# -------------------- MANIFEST --------------------


def load_manifest() -> list[dict[str, Any]]:
    """Load all photos from manifest."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}\n"
            "Run main.py first to generate photos."
        )

    photos = []
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            if entry.get("qc", {}).get("passed", False):
                photos.append(entry)

    if not photos:
        raise ValueError(
            f"No usable photos in manifest (all failed QC?).\n"
            "Check {MANIFEST_PATH} for entries with qc.passed=true."
        )

    return photos


# -------------------- MATCHING --------------------


def listing_to_tags(listing: Listing) -> dict[str, str]:
    """Derive matching tags from a listing."""
    # Price tier
    if listing.price >= 1_000_000:
        price_tier = "luxury"
    elif listing.price >= 600_000:
        price_tier = "high"
    elif listing.price >= 300_000:
        price_tier = "mid"
    else:
        price_tier = "starter"

    # Size category
    if listing.beds >= 5 or listing.sqft >= 3000:
        size = "large"
    elif listing.beds >= 3 or listing.sqft >= 1500:
        size = "medium"
    else:
        size = "small"

    # Era
    year = listing.year_built
    if year >= 2020:
        era = "new"
    elif year >= 2000:
        era = "modern"
    elif year >= 1980:
        era = "established"
    elif year >= 1950:
        era = "vintage"
    else:
        era = "historic"

    # Region vibe from state
    region_name = listing.region
    region_info = REGIONS.get(region_name, {})
    state = listing.state

    if state in region_info.get("desert_states", []):
        region_vibe = "desert"
    elif state in region_info.get("coastal_states", []):
        region_vibe = "coastal"
    elif region_name in ["MOUNTAIN"]:
        region_vibe = "mountain"
    else:
        region_vibe = "generic"

    return {
        "type": listing.property_type,
        "price_tier": price_tier,
        "size_category": size,
        "era": era,
        "region_vibe": region_vibe,
        "density": listing.density,
    }


def score_match(listing_tags: dict, photo_tags: dict) -> int:
    """Score how well a photo matches a listing."""
    # Hard requirement: type must match
    if listing_tags["type"] != photo_tags.get("type"):
        return -1

    # Region vibe compatibility check
    listing_vibe = listing_tags["region_vibe"]
    photo_vibe = photo_tags.get("region_vibe", "generic")

    # Generic photos work everywhere, but specialized photos must match
    if photo_vibe != "generic" and photo_vibe != listing_vibe:
        return -1

    score = 0
    weights = {
        "price_tier": 3,
        "size_category": 2,
        "region_vibe": 3,
        "density": 2,
        "era": 1,
    }

    for field, weight in weights.items():
        if listing_tags.get(field) == photo_tags.get(field):
            score += weight

    return score


def match_listing_to_photo(listing: Listing, manifest: list[dict]) -> tuple[str, int]:
    """Find the best matching photo for a listing."""
    listing_tags = listing_to_tags(listing)

    candidates = []
    for photo in manifest:
        photo_tags = photo.get("tags", {})
        score = score_match(listing_tags, photo_tags)
        if score >= 0:
            candidates.append((photo, score))

    if not candidates:
        # Fallback: pick any photo of matching type
        for photo in manifest:
            if photo.get("tags", {}).get("type") == listing_tags["type"]:
                candidates.append((photo, 0))
        if not candidates:
            # Last resort: any photo
            return manifest[0]["filename"], 0

    # Sort by score, pick random from top tier
    candidates.sort(key=lambda x: x[1], reverse=True)
    top_score = candidates[0][1]
    top_tier = [c for c in candidates if c[1] == top_score]

    winner = random.choice(top_tier)
    return winner[0]["filename"], winner[1]


# -------------------- LISTING GENERATION --------------------

LISTING_PROMPT = """Generate {count} realistic real estate listings for {state}.

Cities to use (pick from these, distribute across them):
{cities}

Property type distribution (approximate):
- 60% sfh (single family home)
- 20% condo
- 15% townhome
- 5% multifamily or land

For each listing include:
- address: realistic street address (fake but plausible, use common street names)
- city: from the list above
- zip: realistic 5-digit ZIP for that city
- price: realistic for the area (multiply typical US prices by {price_mult:.2f})
- beds: 1-5 (smaller for condos, larger for sfh)
- baths: 1-4 (can be .5 for half baths)
- sqft: 600-4000 (match to beds and type)
- year_built: mostly 1980-2024, rarely 1950-1979, very rarely pre-1950
- lot_size: in acres (0.05-2.0, smaller for condos/townhomes)
- property_type: sfh, condo, townhome, multifamily, or land
- description: 5-7 sentence detailed listing description. Include: property highlights, recent upgrades/renovations with years, specific neighborhood name, nearby parks, shopping centers, commute times to major employers/downtown, and what makes this home special. Use professional real estate language.
- features: list of 4-6 unique highlights NOT covered by MLS fields below (e.g., "mountain views", "cul-de-sac lot", "recently renovated kitchen 2023", "smart home package", "RV parking")
- density: urban, suburban, or rural (based on city size)

Additional MLS-style fields (required for each listing):
- heating: type (forced air gas, electric baseboard, radiant, heat pump, etc.)
- cooling: type (central AC, mini-split, window unit, evaporative, none)
- hoa_fee: monthly HOA fee in dollars (0 if none)
- property_tax: annual property tax in dollars
- parking: description (e.g., "2-car attached garage", "1-car detached + driveway")
- garage_spaces: number of garage spaces (0 if none)
- stories: number of stories (1, 2, 3, or use 1.5 for split-level)
- basement: description (none, unfinished, finished, partial)
- construction: construction type (wood frame, brick, concrete block, steel)
- roof_type: roofing material (asphalt shingle, tile, metal, flat)
- exterior: exterior material (vinyl siding, brick, stucco, wood, stone)
- flooring: primary flooring types (hardwood, carpet, tile, LVP, laminate)
- fireplace: fireplace description (none, gas fireplace in living room, wood-burning, etc.)
- pool: pool description (none, in-ground heated, above-ground, community)
- appliances_included: list of included appliances
- water: water source (city, well, community)
- sewer: sewer type (city, septic, community)
- school_district: name of the school district
- elementary_school: school name only
- middle_school: school name only
- high_school: school name only
- days_on_market: days listing has been active (1-120, randomized)
- mls_number: fake MLS ID (e.g., "MLS# 6789012")
- status: one of "coming soon", "active", "contingent", "pending" (most should be "active")

This is batch {batch_num} of {total_batches}. Make each listing unique.

Return a JSON array of {count} listings.
"""


def generate_batch(
    client: genai.Client,
    state: str,
    batch_num: int,
    total_batches: int,
    batch_size: int,
    cities: list[str],
    price_mult: float,
    region: str,
    max_retries: int = 5,
) -> list[Listing]:
    """Generate a batch of listings for a state."""
    prompt = LISTING_PROMPT.format(
        count=batch_size,
        state=state,
        cities=", ".join(cities),
        price_mult=price_mult,
        batch_num=batch_num + 1,
        total_batches=total_batches,
    )

    for retry in range(max_retries):
        try:
            response = client.models.generate_content(
                model=TEXT_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.9,
                ),
            )

            parsed = json.loads(response.text)

            # Handle LLM returning object with array inside
            if isinstance(parsed, dict):
                # Try common keys
                for key in ["listings", "data", "results", "items"]:
                    if key in parsed and isinstance(parsed[key], list):
                        parsed = parsed[key]
                        break
                else:
                    raise ValueError(f"LLM returned object, expected array: {list(parsed.keys())}")

            if not isinstance(parsed, list):
                raise ValueError(f"LLM returned {type(parsed).__name__}, expected list")

            listings = []
            for i, raw in enumerate(parsed):
                # Generate unique ID: STATE_BATCH_INDEX (e.g., CA_03_007)
                listing_id = f"{state}_{batch_num+1:02d}_{i+1:03d}"

                # Normalize property type
                raw_type = raw.get("property_type", "sfh").lower().strip()
                property_type = PROPERTY_TYPE_MAP.get(raw_type, "sfh")

                listing = Listing(
                    id=listing_id,
                    address=raw.get("address", "123 Main St"),
                    city=raw.get("city", cities[0] if cities else "Unknown"),
                    state=state,
                    zip=str(raw.get("zip", "00000")),
                    price=int(raw.get("price", 300000)),
                    beds=int(raw.get("beds", 3)),
                    baths=float(raw.get("baths", 2)),
                    sqft=int(raw.get("sqft", 1500)),
                    year_built=int(raw.get("year_built", 2000)),
                    lot_size=float(raw.get("lot_size", 0.25)),
                    property_type=property_type,
                    description=raw.get("description", ""),
                    features=raw.get("features", []),
                    region=region,
                    density=raw.get("density", "suburban"),
                    # MLS-style fields
                    heating=raw.get("heating", "forced air gas"),
                    cooling=raw.get("cooling", "central AC"),
                    hoa_fee=int(raw.get("hoa_fee", 0)),
                    property_tax=int(raw.get("property_tax", 3000)),
                    parking=raw.get("parking", "2-car garage"),
                    garage_spaces=int(raw.get("garage_spaces", 2)),
                    stories=int(float(raw.get("stories", 1))),
                    basement=raw.get("basement", "none"),
                    construction=raw.get("construction", "wood frame"),
                    roof_type=raw.get("roof_type", "asphalt shingle"),
                    exterior=raw.get("exterior", "vinyl siding"),
                    flooring=raw.get("flooring", "hardwood, carpet"),
                    fireplace=raw.get("fireplace", "none"),
                    pool=raw.get("pool", "none"),
                    appliances_included=raw.get("appliances_included", ["refrigerator", "dishwasher", "microwave"]),
                    water=raw.get("water", "city"),
                    sewer=raw.get("sewer", "city"),
                    school_district=raw.get("school_district", "Local School District"),
                    elementary_school=raw.get("elementary_school", "Local Elementary"),
                    middle_school=raw.get("middle_school", "Local Middle School"),
                    high_school=raw.get("high_school", "Local High School"),
                    days_on_market=int(raw.get("days_on_market", random.randint(1, 120))),
                    mls_number=raw.get("mls_number", f"MLS# {random.randint(1000000, 9999999)}"),
                    status=raw.get("status", "active"),
                )
                listings.append(listing)

            return listings

        except json.JSONDecodeError as e:
            print(f" JSON error, retry {retry + 1}", end="", flush=True)
            time.sleep(1)
        except Exception as e:
            err_str = str(e).lower()
            if "429" in str(e) or "rate limit" in err_str or "quota" in err_str:
                wait = (2**retry) + random.uniform(0, 1)
                print(f" rate limited ({wait:.0f}s)", end="", flush=True)
                time.sleep(wait)
            else:
                print(f" error: {e}", end="", flush=True)
                time.sleep(1)

    return []


def append_listings(listings: list[MatchedListing]) -> None:
    """Append matched listings to output file."""
    with OUTPUT_PATH.open("a", encoding="utf-8") as f:
        for matched in listings:
            record = asdict(matched.listing)
            record["photo_filename"] = matched.photo_filename
            record["photo_match_score"] = matched.photo_match_score
            f.write(json.dumps(record) + "\n")


def get_region_for_state(state: str) -> str:
    """Find which region a state belongs to."""
    for region_name, region_info in REGIONS.items():
        if state in region_info["states"]:
            return region_name
    return "UNKNOWN"


# -------------------- MAIN PIPELINE --------------------


def run(dry_run: bool = False, reset: bool = False) -> None:
    """Main pipeline."""
    total_states = len(ALL_STATES)
    batches_per_state = LISTINGS_PER_STATE // BATCH_SIZE
    total_target = total_states * LISTINGS_PER_STATE

    print("=" * 60)
    print("LISTING GENERATOR")
    print("=" * 60)
    print(f"Target: {total_target:,} listings")
    print(f"  {total_states} states × {LISTINGS_PER_STATE} listings/state")
    print(f"  {batches_per_state} batches/state × {BATCH_SIZE} listings/batch")
    print(f"  ~{total_states * batches_per_state} API calls total")
    print()

    # Show distribution by region
    print("Distribution by region:")
    for region_name, region_info in REGIONS.items():
        states = region_info["states"]
        count = len(states) * LISTINGS_PER_STATE
        print(f"  {region_name}: {count:,} ({len(states)} states)")
    print()

    if dry_run:
        print("--- Dry run complete ---")
        return

    # Handle reset
    if reset:
        if PROGRESS_PATH.exists():
            PROGRESS_PATH.unlink()
        if OUTPUT_PATH.exists():
            OUTPUT_PATH.unlink()
        print("Reset complete - starting fresh.\n")

    # Load progress
    progress = load_progress()
    completed_states = set(progress["completed_states"])
    current_state = progress.get("current_state")
    current_batch = progress.get("current_batch", 0)

    existing_count = count_existing_listings()
    if existing_count > 0:
        print(f"Resuming: {existing_count:,} listings already generated")
        print(f"  Completed states: {len(completed_states)}/{total_states}")
        if current_state:
            print(f"  In progress: {current_state} batch {current_batch + 1}/{batches_per_state}")
        print()

    # Load manifest
    print("Loading photo manifest...", end=" ", flush=True)
    manifest = load_manifest()
    print(f"{len(manifest)} photos")
    print()

    # Initialize client
    client = get_client()

    # Process each state
    for state in ALL_STATES:
        if state in completed_states:
            continue

        region = get_region_for_state(state)
        region_info = REGIONS[region]
        cities = region_info["metros"].get(state, [f"{state} City"])
        price_mult = region_info["price_multiplier"]

        # Determine starting batch (for resume)
        start_batch = 0
        if state == current_state:
            start_batch = current_batch

        print(f"[{state}] ", end="", flush=True)

        state_listings = 0
        for batch_num in range(start_batch, batches_per_state):
            # Generate batch
            listings = generate_batch(
                client=client,
                state=state,
                batch_num=batch_num,
                total_batches=batches_per_state,
                batch_size=BATCH_SIZE,
                cities=cities,
                price_mult=price_mult,
                region=region,
            )

            if not listings:
                print("x", end="", flush=True)
                continue

            # Match to photos
            matched = []
            for listing in listings:
                photo_filename, score = match_listing_to_photo(listing, manifest)
                matched.append(MatchedListing(
                    listing=listing,
                    photo_filename=photo_filename,
                    photo_match_score=score,
                ))

            # Append to output
            append_listings(matched)
            state_listings += len(matched)

            # Save progress AFTER successful append (prevents duplicates on resume)
            progress["current_state"] = state
            progress["current_batch"] = batch_num + 1  # Next batch to process
            progress["total_listings"] = count_existing_listings()
            save_progress(progress)

            print(".", end="", flush=True)
            time.sleep(0.5)  # Rate limit buffer

        # Mark state complete
        progress["completed_states"].append(state)
        progress["current_state"] = None
        progress["current_batch"] = 0
        save_progress(progress)

        total_so_far = count_existing_listings()
        pct = (total_so_far / total_target) * 100
        print(f" {state_listings} listings ({total_so_far:,}/{total_target:,} = {pct:.1f}%)")

    # Final summary
    print()
    print("=" * 60)
    final_count = count_existing_listings()
    print(f"COMPLETE: {final_count:,} listings generated")
    print(f"Output: {OUTPUT_PATH}")
    print("=" * 60)

    # Stats
    print("\nGenerating summary stats...", end=" ", flush=True)
    by_type: dict[str, int] = {}
    by_region: dict[str, int] = {}
    by_state: dict[str, int] = {}

    with OUTPUT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            t = record.get("property_type", "unknown")
            r = record.get("region", "unknown")
            s = record.get("state", "unknown")
            by_type[t] = by_type.get(t, 0) + 1
            by_region[r] = by_region.get(r, 0) + 1
            by_state[s] = by_state.get(s, 0) + 1

    print("done\n")

    print("By property type:")
    for t, c in sorted(by_type.items(), key=lambda x: -x[1]):
        print(f"  {t}: {c:,}")

    print("\nBy region:")
    for r, c in sorted(by_region.items(), key=lambda x: -x[1]):
        print(f"  {r}: {c:,}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic real estate listings")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show plan without generating",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear progress and start fresh",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(dry_run=args.dry_run, reset=args.reset)
