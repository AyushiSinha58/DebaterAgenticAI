import random

# Claim-style topics. The AI argues FOR or AGAINST the claim exactly as written.
# Picked because each one is genuinely two-sided and has real evidence on the web.
# Add or remove lines freely; keep them as single statements that can be true or false.
TOPICS = [
    "Remote work is better than office work",
    "Social media does more harm than good to teenagers",
    "Nuclear power is essential to fighting climate change",
    "Cities should ban private cars from their centers",
    "A university degree is still worth the cost",
    "The four-day work week should become the standard",
    "Artificial intelligence will create more jobs than it destroys",
    "Electric cars are better for the environment than petrol cars",
    "Homework should be banned in primary schools",
    "Governments should introduce a universal basic income",
    "Zoos do more good than harm",
    "Space exploration is worth its cost",
    "Schools should start later in the morning",
    "Standardized tests should be abolished",
    "Plastic bags should be banned",
    "Cash should be phased out in favor of digital payments",
    "Video games are good for children's development",
    "Tourism does more good than harm to local communities",
]


def pick_topic():
    return random.choice(TOPICS)


def pick_ai_side():
    # 'for' = the AI defends the claim, 'against' = the AI opposes it.
    return random.choice(["for", "against"])


if __name__ == "__main__":
    print(pick_topic(), "| AI argues", pick_ai_side())