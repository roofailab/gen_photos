# Fake Listing Generator Design

## Overview

Generate synthetic real estate listings and match each to the most appropriate photo from the manifest.

## Listing Fields to Generate

| Field | Type | Example |
|-------|------|---------|
| `address` | string | "1234 Oak Street, Phoenix, AZ 85001" |
| `price` | int | 425000 |
| `beds` | int | 3 |
| `baths` | float | 2.5 |
| `sqft` | int | 1850 |
| `year_built` | int | 2018 |
| `lot_size` | float | 0.25 (acres) |
| `property_type` | enum | sfh, condo, townhome, multifamily, land |
| `description` | string | LLM-generated listing copy |
| `features` | list | ["2-car garage", "pool", "updated kitchen"] |
| `region` | string | "Phoenix, AZ" |

## Matching Algorithm

### Step 1: Derive matching tags from listing

```python
def listing_to_tags(listing: dict) -> dict:
    # Price tier
    if listing["price"] >= 1_000_000:
        price_tier = "luxury"
    elif listing["price"] >= 600_000:
        price_tier = "high"
    elif listing["price"] >= 300_000:
        price_tier = "mid"
    else:
        price_tier = "starter"

    # Size category
    if listing["beds"] >= 5 or listing["sqft"] >= 3000:
        size = "large"
    elif listing["beds"] >= 3 or listing["sqft"] >= 1500:
        size = "medium"
    else:
        size = "small"

    # Era
    year = listing["year_built"]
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

    # Region vibe (from address/region)
    region_lower = listing["region"].lower()
    if any(x in region_lower for x in ["phoenix", "tucson", "vegas", "albuquerque"]):
        region_vibe = "desert"
    elif any(x in region_lower for x in ["miami", "san diego", "malibu", "beach"]):
        region_vibe = "coastal"
    elif any(x in region_lower for x in ["denver", "aspen", "tahoe", "mountain"]):
        region_vibe = "mountain"
    else:
        region_vibe = "generic"

    # Density (from address analysis or explicit)
    # Could use population density API or zipcode lookup
    density = infer_density(listing["address"])  # urban/suburban/rural

    return {
        "type": listing["property_type"],
        "price_tier": price_tier,
        "size_category": size,
        "era": era,
        "region_vibe": region_vibe,
        "density": density,
    }
```

### Step 2: Score each photo against listing

```python
def score_match(listing_tags: dict, photo_tags: dict) -> float:
    score = 0

    # Hard requirements (must match)
    if listing_tags["type"] != photo_tags["type"]:
        return -1  # No match possible

    # Weighted scoring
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
```

### Step 3: Select best photo

```python
def match_listing_to_photo(listing: dict, manifest: list) -> dict:
    listing_tags = listing_to_tags(listing)

    # Filter to matching type, then score
    candidates = [
        (photo, score_match(listing_tags, photo["tags"]))
        for photo in manifest
        if photo["tags"]["type"] == listing_tags["type"]
    ]

    # Sort by score descending, pick random from top tier
    candidates.sort(key=lambda x: x[1], reverse=True)
    top_score = candidates[0][1]
    top_tier = [c for c in candidates if c[1] == top_score]

    return random.choice(top_tier)[0]
```

## Required Manifest Tags

All required tags are now present in `manifest.jsonl`:

| Tag | Status | Values |
|-----|--------|--------|
| `type` | ✅ | sfh, condo, townhome, multifamily, land |
| `density` | ✅ | urban, suburban, rural |
| `region_vibe` | ✅ | generic, coastal, desert, mountain |
| `price_tier` | ✅ | luxury, high, mid, starter |
| `size_category` | ✅ | small, medium, large |
| `era` | ✅ | new, modern, established, vintage, historic |
| `garage` | ✅ | none, 1car, 2car, 3car |
| `yard` | ✅ | none, small, medium, large |

## Generation Flow

```
1. Generate N fake listings with Gemini
   - Vary: location, price, size, features, year_built
   - Output: structured JSON

2. Load manifest.jsonl

3. For each listing:
   a. Derive matching tags
   b. Score all photos
   c. Select best match
   d. Copy/link photo to listing output

4. Output: listings.jsonl with photo_filename field
```

## Alternative: Embedding-Based Matching

For more nuanced matching, could:
1. Generate text embedding of listing description
2. Generate text embedding of photo prompt
3. Match by cosine similarity

But tag-based matching is simpler and more controllable.

---

## Regional Distribution Plan (US Lower 48)

### Photo Inventory Summary

300 photos across 15 archetypes (20 each):

| Archetype | Type | Density | Region Vibe | Eligible Regions |
|-----------|------|---------|-------------|------------------|
| `coastal_beach_home` | sfh | suburban | coastal | SE_COASTAL, PACIFIC |
| `craftsman_bungalow` | sfh | suburban | generic | ALL |
| `desert_stucco_sfh` | sfh | suburban | desert | SOUTHWEST only |
| `historic_brick_condo` | condo | urban | generic | NORTHEAST, MIDWEST, SOUTHEAST |
| `mountain_cabin` | sfh | rural | mountain | MOUNTAIN, PACIFIC_NW |
| `new_construction_sfh` | sfh | suburban | generic | ALL |
| `ranch_style_sfh` | sfh | suburban | generic | ALL |
| `rowhouse_townhouse_block` | townhome | urban | generic | NORTHEAST, MIDWEST |
| `rural_farmhouse` | sfh | rural | generic | MIDWEST, PLAINS, SOUTHEAST |
| `small_multifamily_duplex` | multifamily | urban | generic | ALL |
| `suburban_sfh_2000s` | sfh | suburban | generic | ALL |
| `suburban_townhome_hoa` | townhome | suburban | generic | ALL |
| `urban_highrise_condo` | condo | urban | generic | Major metros only |
| `urban_midrise_condo` | condo | urban | generic | ALL urban areas |
| `vacant_land_lot` | land | rural | generic | ALL |

### US Regions & States

```python
REGIONS = {
    "NORTHEAST": {
        "states": ["CT", "DE", "MA", "MD", "ME", "NH", "NJ", "NY", "PA", "RI", "VT"],
        "allowed_vibes": ["generic"],  # NO desert, NO coastal (cold water), mountain OK for PA/VT/NH
        "common_archetypes": [
            "historic_brick_condo", "rowhouse_townhouse_block", "craftsman_bungalow",
            "suburban_sfh_2000s", "new_construction_sfh", "suburban_townhome_hoa"
        ],
        "major_metros": ["New York", "Boston", "Philadelphia", "Baltimore", "Newark"],
        "price_multiplier": 1.3,  # Higher cost of living
    },

    "SOUTHEAST": {
        "states": ["AL", "AR", "FL", "GA", "KY", "LA", "MS", "NC", "SC", "TN", "VA", "WV"],
        "allowed_vibes": ["generic", "coastal"],  # FL, GA, NC, SC coasts
        "coastal_states": ["FL", "GA", "NC", "SC"],
        "common_archetypes": [
            "ranch_style_sfh", "new_construction_sfh", "suburban_sfh_2000s",
            "coastal_beach_home", "rural_farmhouse", "suburban_townhome_hoa"
        ],
        "major_metros": ["Atlanta", "Miami", "Tampa", "Charlotte", "Nashville", "Orlando"],
        "price_multiplier": 0.9,
    },

    "MIDWEST": {
        "states": ["IL", "IN", "IA", "MI", "MN", "MO", "OH", "WI"],
        "allowed_vibes": ["generic"],
        "common_archetypes": [
            "craftsman_bungalow", "ranch_style_sfh", "historic_brick_condo",
            "rowhouse_townhouse_block", "rural_farmhouse", "suburban_sfh_2000s"
        ],
        "major_metros": ["Chicago", "Detroit", "Minneapolis", "St. Louis", "Columbus", "Milwaukee"],
        "price_multiplier": 0.85,
    },

    "PLAINS": {
        "states": ["KS", "NE", "ND", "OK", "SD"],
        "allowed_vibes": ["generic"],
        "common_archetypes": [
            "ranch_style_sfh", "rural_farmhouse", "new_construction_sfh",
            "vacant_land_lot", "suburban_sfh_2000s"
        ],
        "major_metros": ["Oklahoma City", "Omaha", "Kansas City"],
        "price_multiplier": 0.7,
    },

    "SOUTHWEST": {
        "states": ["AZ", "NV", "NM", "TX", "UT"],
        "allowed_vibes": ["generic", "desert"],
        "desert_states": ["AZ", "NV", "NM"],  # TX is mixed, UT is mountain/desert
        "common_archetypes": [
            "desert_stucco_sfh", "new_construction_sfh", "suburban_sfh_2000s",
            "ranch_style_sfh", "suburban_townhome_hoa"
        ],
        "major_metros": ["Phoenix", "Las Vegas", "San Antonio", "Austin", "Dallas", "Houston", "Albuquerque"],
        "price_multiplier": 1.0,
    },

    "MOUNTAIN": {
        "states": ["CO", "ID", "MT", "WY"],
        "allowed_vibes": ["generic", "mountain"],
        "common_archetypes": [
            "mountain_cabin", "ranch_style_sfh", "new_construction_sfh",
            "rural_farmhouse", "vacant_land_lot"
        ],
        "major_metros": ["Denver", "Boise", "Colorado Springs"],
        "price_multiplier": 1.1,
    },

    "PACIFIC": {
        "states": ["CA", "OR", "WA"],
        "allowed_vibes": ["generic", "coastal", "mountain"],
        "coastal_cities": ["San Diego", "Los Angeles", "San Francisco", "Santa Barbara", "Seattle"],
        "mountain_cities": ["Lake Tahoe", "Big Bear", "Bend"],
        "common_archetypes": [
            "coastal_beach_home", "craftsman_bungalow", "suburban_sfh_2000s",
            "urban_highrise_condo", "suburban_townhome_hoa", "mountain_cabin"
        ],
        "major_metros": ["Los Angeles", "San Francisco", "San Diego", "Seattle", "Portland"],
        "price_multiplier": 1.5,  # Highest COL
    },
}
```

### Distribution Strategy

Target: **120 listings** (2-3 per state, ~8 per region)

```python
DISTRIBUTION = {
    "NORTHEAST": 20,    # High density, expensive
    "SOUTHEAST": 22,    # Large region, includes FL
    "MIDWEST": 18,      # Mid-sized
    "PLAINS": 10,       # Lower population
    "SOUTHWEST": 22,    # Large region, TX weight
    "MOUNTAIN": 10,     # Lower population
    "PACIFIC": 18,      # High demand markets
}
# Total: 120
```

### Generation Loop Pseudocode

```python
def generate_listings(target_count: int = 120):
    listings = []

    for region_name, count in DISTRIBUTION.items():
        region = REGIONS[region_name]

        # Distribute across states in region
        states = region["states"]
        per_state = max(1, count // len(states))

        for state in states:
            # Determine valid vibes for this state
            valid_vibes = ["generic"]
            if state in region.get("coastal_states", []):
                valid_vibes.append("coastal")
            if state in region.get("desert_states", []):
                valid_vibes.append("desert")
            if region_name in ["MOUNTAIN", "PACIFIC"]:
                valid_vibes.append("mountain")

            # Filter archetypes to those matching valid vibes
            valid_archetypes = [
                a for a in region["common_archetypes"]
                if archetype_vibe(a) in valid_vibes
            ]

            # Generate listings for this state
            state_listings = generate_state_listings(
                state=state,
                count=per_state,
                archetypes=valid_archetypes,
                metros=region["major_metros"],
                price_mult=region["price_multiplier"],
            )
            listings.extend(state_listings)

    return listings

def generate_state_listings(state, count, archetypes, metros, price_mult):
    """Use Gemini to generate realistic listings for a state."""

    # Pick cities: mix of metros and smaller towns
    metro_in_state = [m for m in metros if is_in_state(m, state)]

    prompt = f"""
    Generate {count} realistic real estate listings for {state}.

    Requirements:
    - Use cities: {metro_in_state} (70%) and smaller towns (30%)
    - Property types matching: {archetypes}
    - Price range adjusted by {price_mult}x national median
    - Vary: beds (2-5), baths (1-4), sqft (1000-4000), year (1920-2024)
    - Include realistic street addresses (fake but plausible)

    Output JSON array with fields: address, city, state, zip, price, beds,
    baths, sqft, year_built, lot_size, property_type, features, description
    """

    return call_gemini_structured(prompt)
```

### Vibe-to-Archetype Mapping

```python
ARCHETYPE_VIBES = {
    "coastal_beach_home": "coastal",
    "desert_stucco_sfh": "desert",
    "mountain_cabin": "mountain",
    # All others are "generic"
}

def archetype_vibe(archetype: str) -> str:
    return ARCHETYPE_VIBES.get(archetype, "generic")
```

### Hard Constraints

1. **Desert photos only in SOUTHWEST** - Never match desert_stucco_sfh to Northeast, Midwest, etc.
2. **Coastal photos only on coasts** - FL, GA, NC, SC, CA, OR, WA
3. **Mountain photos only in mountain regions** - CO, ID, MT, WY, UT, CA (Tahoe), OR, WA
4. **Highrise condos only in major metros** - Need population > 500k
5. **Rowhouses/brownstones concentrated in Northeast/Midwest** - Chicago, Philly, Boston, NYC, Baltimore

### Price Calibration

Base median prices by type (national, 2024 dollars):
```python
BASE_PRICES = {
    "sfh": 400_000,
    "condo": 300_000,
    "townhome": 350_000,
    "multifamily": 500_000,
    "land": 75_000,
}

def calculate_price(property_type, region_mult, sqft, year_built, features):
    base = BASE_PRICES[property_type]

    # Size adjustment
    if property_type != "land":
        size_factor = sqft / 1800  # 1800 sqft = baseline
        base *= size_factor

    # Age adjustment (newer = more valuable, up to a point)
    if year_built >= 2020:
        age_mult = 1.15
    elif year_built >= 2000:
        age_mult = 1.0
    elif year_built >= 1980:
        age_mult = 0.9
    elif year_built >= 1950:
        age_mult = 0.85
    else:
        age_mult = 0.95  # Historic premium kicks back in

    # Feature adjustments
    feature_bonus = 0
    if "pool" in features: feature_bonus += 25_000
    if "waterfront" in features: feature_bonus += 100_000
    if "updated kitchen" in features: feature_bonus += 15_000
    if "new roof" in features: feature_bonus += 10_000

    final_price = (base * region_mult * age_mult) + feature_bonus

    # Round to nearest $5k
    return round(final_price / 5000) * 5000
```

### Output Schema

```json
{
  "id": "listing_001",
  "address": "1234 Oak Street",
  "city": "Phoenix",
  "state": "AZ",
  "zip": "85001",
  "price": 425000,
  "beds": 3,
  "baths": 2.5,
  "sqft": 1850,
  "year_built": 2018,
  "lot_size": 0.25,
  "property_type": "sfh",
  "description": "Beautiful single-family home in desirable...",
  "features": ["2-car garage", "pool", "updated kitchen"],
  "photo_filename": "desert_stucco_sfh/desert_stucco_sfh_05_a.jpg",
  "photo_match_score": 11,
  "region": "SOUTHWEST",
  "generated_at": "2026-01-29T12:00:00Z"
}
