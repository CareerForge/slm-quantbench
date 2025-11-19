
from __future__ import annotations
from typing import List, Dict, Any, Tuple, Optional
import math
import heapq
import json
import gzip

def softmax(logits: List[float]) -> List[float]:
    # numerically stable softmax
    if not logits:
        return []
    maxl = max(logits)
    exps = [math.exp(x - maxl) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]

def kl_divergence(p: List[float], q: List[float]) -> float:
    # KL(P || Q) for discrete distributions p and q (same length).
    # add small epsilon to avoid log(0)
    eps = 1e-12
    if len(p) != len(q) or len(p) == 0:
        return float('nan')
    s = 0.0
    for pi, qi in zip(p, q):
        pi = max(pi, eps)
        qi = max(qi, eps)
        s += pi * math.log(pi / qi)
    return s

def topk_from_logits(logits: List[float], k: int = 10) -> List[Tuple[int, float]]:
    # return list of (token_index, logit) for top-k logits
    if k <= 0:
        return []
    heap = []
    for idx, val in enumerate(logits):
        if len(heap) < k:
            heapq.heappush(heap, (val, idx))
        else:
            if val > heap[0][0]:
                heapq.heapreplace(heap, (val, idx))
    # convert to descending order
    pairs = sorted(((idx, val) for (val, idx) in heap), key=lambda x: -x[1])
    # return (token_index, logit)
    return [(idx, logit) for (idx, logit) in pairs]

def compare_logits_topk(logits_a: List[float], logits_b: List[float], k: int = 10) -> Dict[str, Any]:
    # compute top-k overlap and KL divergence between softmaxed distributions
    probs_a = softmax(logits_a)
    probs_b = softmax(logits_b)
    kl = kl_divergence(probs_a, probs_b)
    top_a = set(idx for idx, _ in topk_from_logits(logits_a, k))
    top_b = set(idx for idx, _ in topk_from_logits(logits_b, k))
    overlap = len(top_a & top_b) / max(1, k)
    return {"kl": kl, "topk_overlap": overlap, "topk_a": list(sorted(top_a))[:k], "topk_b": list(sorted(top_b))[:k]}

def save_topk_logits(path: str, token_ids: List[int], topk: List[Tuple[int, float]]) -> None:
    # store token ids and topk logits as gzipped JSON
    payload = {"token_ids": token_ids, "topk": topk}
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        json.dump(payload, f)

def load_topk_logits(path: str) -> Dict[str, Any]:
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return json.load(f)

# utilities to map token ids to strings require tokenizer; we provide a simple interface stub
def tokens_to_text(token_ids: List[int], tokenizer=None) -> str:
    if tokenizer is None:
        # naive fallback: join token ids as strings
        return " ".join(str(t) for t in token_ids)
    try:
        return tokenizer.decode(token_ids)
    except Exception:
        return " ".join(str(t) for t in token_ids)
