from itertools import combinations
from math import log, hypot

CATALOG = [
    ("Trail mug", 18, "coffee hiking travel"),
    ("Pour over kit", 32, "coffee brewing home"),
    ("Day pack", 35, "hiking travel outdoors"),
    ("Field journal", 12, "writing outdoors travel"),
    ("Coffee beans", 15, "coffee brewing"),
    ("Headlamp", 21, "hiking night outdoors"),
]


def recommend(query, budget):
    tags = [set(row[2].split()) for row in CATALOG]
    vocab = sorted(set.union(*tags))
    idf = {w: 1 + log((1+len(tags))/(1+sum(w in t for t in tags))) for w in vocab}

    def vector(words):
        values = [idf[w] if w in words else 0 for w in vocab]
        norm = hypot(*values) or 1
        return [v/norm for v in values]

    q = vector(query.split())
    scores = [sum(a*b for a, b in zip(q, vector(t))) for t in tags]
    eligible = [i for i, score in enumerate(scores) if score > 0]
    best = (0, 0, ())
    for size in range(1, 4):
        for ids in combinations(eligible, size):
            cost = sum(CATALOG[i][1] for i in ids)
            if cost <= budget:
                repeats = sum(len(tags[i] & tags[j]) for i, j in combinations(ids, 2))
                utility = sum(scores[i] for i in ids) - .12*repeats
                best = max(best, (utility, -cost, ids))
    return -best[1], [CATALOG[i][0] for i in best[2]]


if __name__ == "__main__":
    assert recommend("coffee", 5) == (0, [])
    for limit in (25, 45, 65):
        spent, items = recommend("coffee hiking outdoors", limit)
        assert spent <= limit
        print(f"${limit} limit | ${spent} spent | {', '.join(items)}")
