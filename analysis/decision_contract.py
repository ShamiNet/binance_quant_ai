"""Shared validation for multi-timeframe decision gates."""
import math
from collections.abc import Mapping


def valid_mtf(consensus):
    if not isinstance(consensus, Mapping) or consensus.get("complete") is not True:
        return False
    score = consensus.get("mtf_consensus_pct")
    return (isinstance(score, (int, float)) and not isinstance(score, bool)
            and 0 <= score <= 100 and math.isfinite(score))


def passes_mtf(consensus, minimum):
    return valid_mtf(consensus) and consensus["mtf_consensus_pct"] >= minimum
