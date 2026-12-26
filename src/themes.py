import re

THEMES = {
    "service": ["barista", "staff", "rude", "manager", "service", "employee", "cashier", "ignored"],
    "wait": ["wait", "waited", "waiting", "slow", "long line", "minutes", "long time", "forever"],
    "price": ["price", "expensive", "overpriced", "cost", "charged", "charge"],
    "drink quality": ["bitter", "burnt", "burned", "watered", "weak", "tasted", "tastes", "flavor", "too sweet", "lukewarm", "tasteless"],
    "order": ["wrong", "mistake", "incorrect", "remake", "not what i ordered", "forgot", "missing"],
    "product": ["mug", "merchandise", "gift card", "app", "reward", "refund"],
    "cleanliness": ["dirty", "filthy", "messy", "bathroom", "restroom", "unclean"],
    "availability": ["out of stock", "sold out", "ran out", "unavailable", "not available"],
}


def tag_themes(reviews):
    """Return {theme: True/False column} using whole-word matching."""
    text = reviews.str.lower()
    return {
        theme: text.str.contains(r"\b(?:" + "|".join(map(re.escape, words)) + r")(?:s|es)?\b")
        for theme, words in THEMES.items()
    }
