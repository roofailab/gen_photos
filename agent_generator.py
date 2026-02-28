"""
Generate fake real estate agents for Pinnacle Realty.

Creates 25 agents with fake names, 555 phone numbers, and generic bios.
Output: agents.jsonl
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path

OUTPUT_PATH = Path("./agents.jsonl")

# Name pools for generating agents
FIRST_NAMES = [
    "James", "Mary", "Robert", "Patricia", "Michael", "Jennifer", "William", "Linda",
    "David", "Elizabeth", "Richard", "Barbara", "Joseph", "Susan", "Thomas", "Jessica",
    "Christopher", "Sarah", "Charles", "Karen", "Daniel", "Lisa", "Matthew", "Nancy",
    "Anthony", "Betty", "Mark", "Margaret", "Donald", "Sandra", "Steven", "Ashley",
    "Andrew", "Kimberly", "Paul", "Emily", "Joshua", "Donna", "Kenneth", "Michelle",
    "Kevin", "Carol", "Brian", "Amanda", "George", "Dorothy", "Timothy", "Melissa",
    "Ronald", "Deborah", "Jason", "Stephanie", "Edward", "Rebecca", "Jeffrey", "Sharon",
    "Ryan", "Laura", "Jacob", "Cynthia", "Gary", "Kathleen", "Nicholas", "Amy",
    "Eric", "Angela", "Jonathan", "Shirley", "Stephen", "Brenda", "Larry", "Emma",
    "Justin", "Anna", "Scott", "Pamela", "Brandon", "Nicole", "Benjamin", "Samantha",
]

LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
    "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson",
    "Thomas", "Taylor", "Moore", "Jackson", "Martin", "Lee", "Perez", "Thompson",
    "White", "Harris", "Sanchez", "Clark", "Ramirez", "Lewis", "Robinson", "Walker",
    "Young", "Allen", "King", "Wright", "Scott", "Torres", "Nguyen", "Hill", "Flores",
    "Green", "Adams", "Nelson", "Baker", "Hall", "Rivera", "Campbell", "Mitchell",
    "Carter", "Roberts", "Gomez", "Phillips", "Evans", "Turner", "Diaz", "Parker",
    "Cruz", "Edwards", "Collins", "Reyes", "Stewart", "Morris", "Morales", "Murphy",
    "Cook", "Rogers", "Gutierrez", "Ortiz", "Morgan", "Cooper", "Peterson", "Bailey",
    "Reed", "Kelly", "Howard", "Ramos", "Kim", "Cox", "Ward", "Richardson", "Watson",
]

# Generic bios that work across all 48 states
BIO_TEMPLATES = [
    "With over {years} years of experience in residential real estate, {first} brings a client-first approach to every transaction. Known for exceptional negotiation skills and deep market knowledge.",
    "{first} is a dedicated real estate professional specializing in helping families find their perfect home. Committed to providing personalized service and expert guidance throughout the buying and selling process.",
    "A top-producing agent with {years} years in the industry, {first} combines local expertise with innovative marketing strategies to deliver outstanding results for clients.",
    "Passionate about real estate, {first} has built a reputation for integrity, responsiveness, and going above and beyond for clients. Specializes in both first-time buyers and luxury properties.",
    "{first} {last} is known for exceptional customer service and a deep understanding of the real estate market. With {years} years of experience, {first} makes the home buying process smooth and stress-free.",
    "As a seasoned real estate professional, {first} leverages technology and market insights to help clients make informed decisions. Dedicated to achieving the best possible outcomes.",
    "{first} brings {years} years of real estate expertise and a genuine passion for helping people achieve their homeownership dreams. Known for clear communication and attention to detail.",
    "A trusted advisor in residential real estate, {first} {last} has successfully guided hundreds of clients through their real estate journeys. Committed to excellence in every transaction.",
    "With a background in customer service and {years} years in real estate, {first} understands that buying or selling a home is one of life's biggest decisions. Here to help every step of the way.",
    "{first} is an award-winning agent recognized for outstanding client satisfaction and sales performance. Specializes in creating seamless experiences for buyers and sellers alike.",
]


@dataclass
class Agent:
    id: str
    first_name: str
    last_name: str
    full_name: str
    phone: str
    email: str
    bio: str
    brokerage: str


def generate_phone() -> str:
    """Generate a fake 555 phone number."""
    # 555-01xx through 555-01xx are reserved for fiction
    # Using broader 555-xxxx range which is commonly understood as fake
    return f"555-{random.randint(100, 999)}-{random.randint(1000, 9999)}"


def generate_email(first: str, last: str) -> str:
    """Generate a fake email for the agent."""
    return f"{first.lower()}.{last.lower()}@pinnaclerealty.net"


def generate_agents(count: int = 25) -> list[Agent]:
    """Generate a list of fake agents."""
    agents = []
    used_names = set()

    # Shuffle name pools
    firsts = FIRST_NAMES.copy()
    lasts = LAST_NAMES.copy()
    random.shuffle(firsts)
    random.shuffle(lasts)

    for i in range(count):
        # Find unique name combination
        for _ in range(100):  # Prevent infinite loop
            first = firsts[i % len(firsts)]
            last = lasts[i % len(lasts)]
            full_name = f"{first} {last}"
            if full_name not in used_names:
                used_names.add(full_name)
                break
            # Rotate to next names
            firsts.append(firsts.pop(0))
            lasts.append(lasts.pop(0))

        years = random.randint(3, 20)
        bio_template = random.choice(BIO_TEMPLATES)
        bio = bio_template.format(first=first, last=last, years=years)

        agent = Agent(
            id=f"AGENT_{i+1:03d}",
            first_name=first,
            last_name=last,
            full_name=full_name,
            phone=generate_phone(),
            email=generate_email(first, last),
            bio=bio,
            brokerage="Pinnacle Realty",
        )
        agents.append(agent)

    return agents


def write_agents(agents: list[Agent]) -> None:
    """Write agents to JSONL file."""
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for agent in agents:
            f.write(json.dumps(asdict(agent)) + "\n")


def main() -> None:
    print("=" * 50)
    print("AGENT GENERATOR")
    print("=" * 50)
    print()

    agents = generate_agents(25)
    write_agents(agents)

    print(f"Generated {len(agents)} agents")
    print(f"Output: {OUTPUT_PATH}")
    print()

    # Preview first 3
    print("Sample agents:")
    for agent in agents[:3]:
        print(f"  {agent.id}: {agent.full_name}")
        print(f"    Phone: {agent.phone}")
        print(f"    Email: {agent.email}")
        print(f"    Bio: {agent.bio[:60]}...")
        print()


if __name__ == "__main__":
    main()
