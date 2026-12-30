import pandas as pd
import numpy as np
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR


score_columns = [
    "similarity_score",
    "interest_score",
    "occasion_score",
    "trend_score"
]

default_weights = {
    "similarity_score": 0.45,
    "interest_score": 0.25,
    "occasion_score": 0.15,
    "trend_score": 0.15,
}

def request_flag(frame, column):
    """Read one consistent Boolean flag, including CSV string representations."""
    if column not in frame or frame.empty:
        raise ValueError(f"Missing request flag or empty score table: {column}")
    values = frame[column].astype("string").str.strip().str.lower()
    if values.isna().any() or not values.isin(["true", "false"]).all():
        raise ValueError(f"{column} must contain only True or False")
    if values.nunique() != 1:
        raise ValueError(f"{column} must be consistent for one request")
    return values.iloc[0] == "true"

def adjust_weights(frame, base_weights=None):
    """Normalize nonnegative weights over the request's available signals."""
    weights = pd.Series(default_weights if base_weights is None else base_weights,
                        dtype=float)
    if set(weights.index) != set(score_columns):
        raise ValueError("Provide exactly the four score weights")
    weights = weights.reindex(score_columns)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Weights must be finite and nonnegative")

    has_query = request_flag(frame, "has_query")
    in_vocabulary = request_flag(frame, "query_in_vocabulary")
    active = pd.Series({
        "similarity_score": has_query and in_vocabulary,
        "interest_score": request_flag(frame, "has_interests"),
        "occasion_score": request_flag(frame, "has_occasions"),
        "trend_score": True,
    })
    weights = weights.where(active, 0.0)
    if weights.sum() <= 0:
        raise ValueError("At least one active signal must have positive weight")
    return weights / weights.sum()

def rank_products(frame, base_weights=None):
    """Return a scored copy without modifying the upstream feature table."""
    if frame["product_id"].isna().any() or not frame["product_id"].is_unique:
        raise ValueError("Product IDs must be present and unique")
    features = frame[score_columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Feature scores must be finite and nonmissing")
    if not features.ge(0).all().all() or not features.le(1).all().all():
        raise ValueError("Feature scores must be within 0–1")
    weights = adjust_weights(frame, base_weights)
    result = frame.copy()
    contributions = features.mul(weights, axis="columns")
    for column in score_columns:
        result[column.replace("_score", "_contribution")] = contributions[column]
    result["final_score"] = contributions.sum(axis=1)
    return result.sort_values(
        ["final_score", "product_id"], ascending=[False, True]
    ).reset_index(drop=True)

def select_recommendations(frame, budget, k=10, min_relevance=0.05, base_weights=None):
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Budget must be finite and nonnegative")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    if not np.isfinite(min_relevance) or not 0 <= min_relevance <= 1:
        raise ValueError("min_relevance must be within 0–1")
    ranked = rank_products(frame, base_weights)
    price = pd.to_numeric(ranked['price'], errors='coerce')
    eligible = np.isfinite(price) & price.ge(0) & price.le(budget)
    active = adjust_weights(frame, base_weights)
    preference_columns = [c for c in score_columns[:-1] if active[c] > 0]
    if preference_columns:
        relevance = ranked[preference_columns].max(axis=1)
        eligible &= relevance.gt(0) & relevance.ge(min_relevance)
    result = ranked.loc[eligible].copy()
    result['price'] = price.loc[eligible]
    return result.head(k).reset_index(drop=True)

def optimize_bundle(candidates, budget, max_items=3):
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Invalid budget")
    if isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 1:
        raise ValueError("max_items must be a positive integer")
    if not candidates['product_id'].is_unique:
        raise ValueError("Duplicate product IDs")
    cap = int((Decimal(str(budget))*100).to_integral_value(rounding=ROUND_FLOOR))
    states = {(0, 0): (0.0, ())}
    for index, row in candidates.reset_index(drop=True).iterrows():
        if not np.isfinite(row['price']) or row['price'] < 0:
            continue
        cost = int((Decimal(str(row['price']))*100).to_integral_value(rounding=ROUND_CEILING))
        for (count, spent), (value, selected) in list(states.items()):
            key = (count+1, spent+cost)
            if key[0] <= max_items and key[1] <= cap:
                proposed = value + float(row['final_score'])
                if proposed > states.get(key, (-1, ()))[0]:
                    states[key] = (proposed, selected+(index,))
        pruned = {}
        for count in range(max_items+1):
            best = -1.0
            for key in sorted(k for k in states if k[0] == count):
                if states[key][0] > best:
                    pruned[key] = states[key]
                    best = states[key][0]
        states = pruned
    chosen = max(states.values(), key=lambda item: item[0])[1]
    return candidates.reset_index(drop=True).iloc[list(chosen)].copy()


if __name__ == "__main__":
    # Synthetic feature table in place of the team's catalog and scorer.
    frame = pd.DataFrame([[1, 18, .9, .7, .2, .4], [2, 12, .6, .8, .3, .5],
                          [3, 25, .8, .9, .3, .7]], columns=["product_id", "price", *score_columns])
    for flag in ("has_query", "query_in_vocabulary", "has_interests", "has_occasions"):
        frame[flag] = True
    selection = optimize_bundle(select_recommendations(frame, 30), 30)
    assert selection.price.sum() <= 30
    print(selection[["product_id", "price", "final_score"]])
