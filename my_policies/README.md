# Write a policy


Copy [_template.py](_template.py) to `my_policies/<name>.py`, edit it, and run `python scripts/bench.py --add <name>`. Files in `my_policies/` load automatically, except ones starting with `_`.

A policy is a **cache**: the simulator tells it which tokens step t needs, the cache decides what to keep and evict, and the simulator counts the misses (from what was cached *before* the step) and checks that every selected token is cached and the capacity is respected. There are two ways to write one, both in the template:

```python
@register("my-policy")
class MyPolicy(PriorityCache):           # A) easiest: score tokens, the base class evicts the lowest
    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        self.prio[sel] = t                # after step t

@register("my-cache")
class MyCache(Cache):                    # B) full control: manage the contents yourself
    def access(self, t, sel, hit, new_unit, scores):
        ...                               # self.insert(units) / self.evict(units); all of sel must end up cached
```

- `sel`: the token ids selected at step t. `hit`: a bool mask over `sel` (cached before the step).
- `new_unit`: the token generated at step t. It's produced on the GPU, so the cache may keep it for free (`PriorityCache` does).
- `scores[i]`: the attention probability of `sel[i]`, averaged over heads. Only selected tokens have scores, and probabilities shrink with context length, so normalize them (e.g. by rank). Set `needs_scores = True` to require them.
- `self.capacity` is the cache size; `self.resident`, `self.size` and `self.contents()` describe what's cached.
- `PriorityCache` extras: `victim_priority(t, units)` to compute priorities at eviction time, `evicted(t, units)` to see what's evicted (ARC's ghost lists).
- **Online policies must not look at `stream` beyond step t.** Only `belady` (`offline = True`) does.

Built-in policies: `lru`, `lru-hisparse` (within a step, hits rank above new misses), `fifo`, `random`, `lfu` (counts kept after eviction, recency tie-break) and `belady`. They're all in [hisim/policies.py](../hisim/policies.py). Teammate policies in `my_policies/`: `lru-2`, `lru-2-crp`, `lru-3-crp` (LRU-K) and `arc` (ARC, Megiddo & Modha 2003). ARC variants and three-list policies are on the `arc-all` branch.

**CASHS** combines seven policies (attention-recency, LeCaR, LRU, LFU, LRU-2, S3-FIFO and ARC) by a weighted vote, with each policy's weight learned from its misses in its own shadow cache. See [docs/CASHS.md](../docs/CASHS.md).

Ideas to try: frequency/recency mixes (LRFU, ARC, 2Q), decayed attention-score sums, and learned reuse prediction from recency, frequency, score and position.

