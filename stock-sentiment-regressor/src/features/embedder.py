# Placeholder embedder. In production you might use sentence-transformers or OpenAI embeddings.
def get_embedding(text):
    # deterministic simple embedding: length & vowel ratio as features (toy example)
    t = text or ''
    l = len(t)
    vowels = sum(1 for c in t.lower() if c in 'aeiou')
    return [l, vowels / max(1, l)]
