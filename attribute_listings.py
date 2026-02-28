"""
Add attribution to listings.

Reads listings.jsonl and adds:
- attribution: brokerage name (Pinnacle Realty or fake IDX brokerage)
- agent_id: only for Pinnacle Realty listings

Distribution: 30% Pinnacle Realty, 70% IDX (other brokerages)

Output: listings_attributed.jsonl
"""

from __future__ import annotations

import json
import random
from pathlib import Path

INPUT_PATH = Path("./listings.jsonl")
AGENTS_PATH = Path("./agents.jsonl")
OUTPUT_PATH = Path("./listings_attributed.jsonl")

PINNACLE_RATIO = 0.30  # 30% Pinnacle, 70% IDX

# Fake brokerage names for IDX listings
IDX_BROKERAGES = [
    "Keystone Properties",
    "Summit Real Estate Group",
    "Horizon Realty Partners",
    "Landmark Home Sales",
    "Cornerstone Realty",
    "Heritage Home Group",
    "Crestview Real Estate",
    "Premier Property Advisors",
    "Gateway Realty Services",
    "Compass Point Realty",
]


def load_agents() -> list[dict]:
    """Load agents from JSONL file."""
    if not AGENTS_PATH.exists():
        raise FileNotFoundError(
            f"Agents file not found: {AGENTS_PATH}\n"
            "Run agent_generator.py first."
        )

    agents = []
    with AGENTS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            agents.append(json.loads(line))

    return agents


def load_listings() -> list[dict]:
    """Load all listings from JSONL file."""
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Listings file not found: {INPUT_PATH}")

    listings = []
    with INPUT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            listings.append(json.loads(line))

    return listings


def attribute_listings(listings: list[dict], agents: list[dict]) -> list[dict]:
    """Add attribution to each listing."""
    agent_ids = [a["id"] for a in agents]
    attributed = []

    for listing in listings:
        if random.random() < PINNACLE_RATIO:
            # Pinnacle Realty listing
            listing["attribution"] = "Pinnacle Realty"
            listing["agent_id"] = random.choice(agent_ids)
        else:
            # IDX listing from another brokerage
            listing["attribution"] = random.choice(IDX_BROKERAGES)
            listing["agent_id"] = None

        attributed.append(listing)

    return attributed


def write_listings(listings: list[dict]) -> None:
    """Write attributed listings to JSONL file."""
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for listing in listings:
            f.write(json.dumps(listing) + "\n")


def main() -> None:
    print("=" * 50)
    print("LISTING ATTRIBUTION")
    print("=" * 50)
    print()

    # Load data
    print("Loading agents...", end=" ", flush=True)
    agents = load_agents()
    print(f"{len(agents)} agents")

    print("Loading listings...", end=" ", flush=True)
    listings = load_listings()
    print(f"{len(listings)} listings")
    print()

    # Attribute
    print("Adding attribution...")
    attributed = attribute_listings(listings, agents)

    # Write output
    write_listings(attributed)
    print(f"Output: {OUTPUT_PATH}")
    print()

    # Stats
    pinnacle_count = sum(1 for l in attributed if l["attribution"] == "Pinnacle Realty")
    idx_count = len(attributed) - pinnacle_count

    print("Distribution:")
    print(f"  Pinnacle Realty: {pinnacle_count:,} ({pinnacle_count/len(attributed)*100:.1f}%)")
    print(f"  IDX (other):     {idx_count:,} ({idx_count/len(attributed)*100:.1f}%)")
    print()

    # IDX breakdown
    idx_counts: dict[str, int] = {}
    for l in attributed:
        if l["attribution"] != "Pinnacle Realty":
            brokerage = l["attribution"]
            idx_counts[brokerage] = idx_counts.get(brokerage, 0) + 1

    print("IDX brokerages:")
    for brokerage, count in sorted(idx_counts.items(), key=lambda x: -x[1]):
        print(f"  {brokerage}: {count:,}")


if __name__ == "__main__":
    main()
