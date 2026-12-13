## Write a policy

Copy [my_policies/_template.py](../my_policies/_template.py) to `my_policies/<name>.py`, edit it, and run `python scripts/bench.py --add <name>`. Files in `my_policies/` load automatically, except ones starting with `_`.

The policy interface (one instance per layer cache, reset before each):

```python
@register("my-policy")
class MyPolicy(Policy):
    needs_scores = False   # True -> update() gets attention scores (all current traces have them)

    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)   # creates self.prio
    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        self.prio[sel] = t   # after step t; LOWEST prio is evicted first
```

- `sel`: the token ids selected at step t.
- `hit`: a bool mask over `sel`.
- `new_unit`: the token generated at step t, which is written straight into the cache.
- `scores[i]`: the attention probability of `sel[i]`, averaged over heads. Only selected tokens have scores, and probabilities shrink with context length, so normalize them (e.g. by rank).
- Tokens selected at step t are never evicted at step t. You only choose among the others.
- Optionally override `victim_priority(t, units)` to compute priorities at eviction time.
- **Online policies must not look at `stream` beyond step t.** Only `belady` (`offline = True`) does.

Built-in policies: `lru`, `lru-hisparse` (within a step, hits rank above new misses), `fifo`, `random`, `lfu` (counts kept after eviction, recency tie-break) and `belady`. They're all in [hisim/policies.py](../hisim/policies.py).

Ideas to try: frequency/recency mixes (LRFU, ARC, 2Q), decayed attention-score sums, and learned reuse prediction from recency, frequency, score and position.

