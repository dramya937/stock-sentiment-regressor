# Simple rule-based sentiment extractor for prototypes.
POSITIVE = {'stronger', 'beats', 'gain', 'positive', 'expand', 'good', 'growth', 'up', 'raise', 'boost'}
NEGATIVE = {'decline', 'loss', 'drop', 'negative', 'recall', 'cut', 'drop', 'miss', 'weak'}

def sentiment_score(text):
    if not isinstance(text, str): return 0.0
    txt = text.lower()
    pos = sum(1 for w in POSITIVE if w in txt)
    neg = sum(1 for w in NEGATIVE if w in txt)
    if pos+neg == 0:
        return 0.0
    score = (pos - neg) / (pos + neg)
    return score
