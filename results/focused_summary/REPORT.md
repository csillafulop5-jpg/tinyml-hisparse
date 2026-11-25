# Focused cache-policy experiments

Full 1,000-step replay, including cold start. Four policies with fixed parameters. Miss rates below are percentages; lower is better. Capacity and K experiments average the same three 100k prompts equally. Context length uses only translation example 0.

Attention-recency uses its defaults: alpha=0.5, decay=0.99, tau=50 (no environment overrides).

K is truncated from the recorded dense-generation selections. These experiments measure cache misses, not generation quality or inference speed. Fixed ratios change absolute capacity when K changes. The context traces have separately generated continuations.

## Cache capacity: K=2048, three 100k prompts

![Cache capacity: K=2048, three 100k prompts](capacity.png)

[PDF](capacity.pdf) · [SVG](capacity.svg)

Lines connect measured settings. Positive reduction means fewer misses than LRU; negative means worse. These are descriptive averages, without confidence intervals.

| Context | K | Ratio | Slots | LRU | Bélády | LRU-2 | Attention-recency |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 2048 | 1 | 2048 | 32.996% | 32.996% | 32.996% | 32.996% |
| 100,000 | 2048 | 1.5 | 3072 | 23.801% | 16.880% | 22.993% | 22.352% |
| 100,000 | 2048 | 2 | 4096 | 19.152% | 12.494% | 18.710% | 18.128% |
| 100,000 | 2048 | 3 | 6144 | 14.166% | 8.680% | 14.218% | 13.715% |
| 100,000 | 2048 | 4 | 8192 | 11.448% | 6.757% | 11.600% | 11.202% |

## Selection budget: three 100k prompts

![Selection budget: three 100k prompts](topk.png)

[PDF](topk.pdf) · [SVG](topk.svg)

Lines connect measured settings. Positive reduction means fewer misses than LRU; negative means worse. These are descriptive averages, without confidence intervals.

| Context | K | Ratio | Slots | LRU | Bélády | LRU-2 | Attention-recency |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 512 | 1 | 512 | 26.852% | 26.852% | 26.852% | 26.852% |
| 100,000 | 512 | 2 | 1024 | 13.807% | 9.424% | 13.269% | 12.868% |
| 100,000 | 512 | 4 | 2048 | 9.016% | 5.924% | 9.002% | 8.829% |
| 100,000 | 1024 | 1 | 1024 | 29.396% | 29.396% | 29.396% | 29.396% |
| 100,000 | 1024 | 2 | 2048 | 16.856% | 11.404% | 16.431% | 15.971% |
| 100,000 | 1024 | 4 | 4096 | 10.997% | 6.905% | 11.126% | 10.788% |
| 100,000 | 2048 | 1 | 2048 | 32.996% | 32.996% | 32.996% | 32.996% |
| 100,000 | 2048 | 2 | 4096 | 19.152% | 12.494% | 18.710% | 18.128% |
| 100,000 | 2048 | 4 | 8192 | 11.448% | 6.757% | 11.600% | 11.202% |

## Context length: index 0, K=2048, ratio=2

![Context length: index 0, K=2048, ratio=2](context.png)

[PDF](context.pdf) · [SVG](context.svg)

Lines connect measured settings. Positive reduction means fewer misses than LRU; negative means worse. These are descriptive averages, without confidence intervals.

| Context | K | Ratio | Slots | LRU | Bélády | LRU-2 | Attention-recency |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | 2048 | 2 | 4096 | 10.915% | 6.125% | 10.545% | 10.161% |
| 32,000 | 2048 | 2 | 4096 | 16.752% | 10.343% | 16.372% | 15.681% |
| 64,000 | 2048 | 2 | 4096 | 18.977% | 12.068% | 18.453% | 17.868% |
| 100,000 | 2048 | 2 | 4096 | 21.235% | 13.949% | 20.664% | 20.067% |
| 128,000 | 2048 | 2 | 4096 | 22.582% | 15.032% | 21.934% | 21.354% |

## Detailed reports

- [capacity](../focused_capacity/report.html): per-prompt, layer, and decoding-window results.
- [k512](../focused_k512/report.html): per-prompt, layer, and decoding-window results.
- [k1024](../focused_k1024/report.html): per-prompt, layer, and decoding-window results.
- [context](../focused_context/report.html): per-prompt, layer, and decoding-window results.

The machine-readable [summary](summary.csv) also includes percentage-point gains and gap closed. The same completed capacity results supply K=2048 in the K sweep and 100k in the context sweep; they are not independent repeated trials.
