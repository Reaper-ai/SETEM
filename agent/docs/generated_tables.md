# Generated raw-result tables

All entries are recomputed directly from per-seed `results.json` files by `agent/tools/aggregate_results.py`. Uncertainty is mean ± sample SD over seeds; 95% CI uses the two-sided t critical value.

## Stage 10 WN18RR (relation-blind, 5 seeds)

Headline key `200`; n_queries = 1627

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 5 | 98306 | None | 0.0572 ± 0.0086 | 0.0624 ± 0.0197 | 0.4117 ± 0.0886 | 0.0209 ± 0.0030 | 0.0502 ± 0.0090 | -0.0109 ± 0.0051 | reference (Stage 14 full model) |
| gru | 5 | 33280 | None | 0.0337 ± 0.0049 | 0.0624 ± 0.0197 | 0.0489 ± 0.0524 | 0.0138 ± 0.0039 | 0.0284 ± 0.0048 | -0.0710 ± 0.0224 | reference (Stage 14 full model) |
| random_sparse_etem | 5 | 41018 | None | 0.0573 ± 0.0135 | 0.0624 ± 0.0197 | 0.4416 ± 0.0889 | 0.0159 ± 0.0041 | 0.0505 ± 0.0115 | -0.0061 ± 0.0040 | reference (Stage 14 full model) |
| random_sparse_tem | 5 | 41018 | None | 0.0313 ± 0.0050 | 0.0624 ± 0.0197 | 0.0623 ± 0.0441 | 0.0145 ± 0.0020 | 0.0260 ± 0.0043 | -0.0311 ± 0.0070 | reference (Stage 14 full model) |
| sw_etem | 5 | 40962 | None | 0.0597 ± 0.0079 | 0.0624 ± 0.0197 | 0.4444 ± 0.0625 | 0.0170 ± 0.0018 | 0.0523 ± 0.0070 | -0.0089 ± 0.0040 | reference (Stage 14 full model) |
| sw_tem | 5 | 40962 | None | 0.0309 ± 0.0024 | 0.0624 ± 0.0197 | 0.0623 ± 0.0441 | 0.0140 ± 0.0030 | 0.0262 ± 0.0028 | -0.0303 ± 0.0079 | reference (Stage 14 full model) |
| transformer | 5 | 108032 | None | 0.0391 ± 0.0125 | 0.0624 ± 0.0197 | 0.0111 ± 0.0109 | 0.0159 ± 0.0112 | 0.0339 ± 0.0121 | -0.0509 ± 0.0300 | reference (Stage 14 full model) |
| vanilla_tem | 5 | 98306 | None | 0.0323 ± 0.0037 | 0.0624 ± 0.0197 | 0.0495 ± 0.0550 | 0.0225 ± 0.0035 | 0.0275 ± 0.0041 | -0.0306 ± 0.0070 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru__raw_top1`: Δ=+0.0235 (95% CI ±0.0141), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__raw_top1`: Δ=-0.0001 (95% CI ±0.0111), p_exact=1.0000 (n=5)
- `engram_tem__vs__random_sparse_tem__raw_top1`: Δ=+0.0258 (95% CI ±0.0142), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=-0.0026 (95% CI ±0.0103), p_exact=0.5625 (n=5)
- `engram_tem__vs__sw_tem__raw_top1`: Δ=+0.0263 (95% CI ±0.0102), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer__raw_top1`: Δ=+0.0181 (95% CI ±0.0203), p_exact=0.1250 (n=5)
- `engram_tem__vs__vanilla_tem__raw_top1`: Δ=+0.0248 (95% CI ±0.0141), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__covered_top1`: Δ=+0.3628 (95% CI ±0.1407), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__covered_top1`: Δ=-0.0299 (95% CI ±0.0554), p_exact=0.1875 (n=5)
- `engram_tem__vs__random_sparse_tem__covered_top1`: Δ=+0.3494 (95% CI ±0.1330), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__covered_top1`: Δ=-0.0327 (95% CI ±0.0725), p_exact=0.3750 (n=5)
- `engram_tem__vs__sw_tem__covered_top1`: Δ=+0.3494 (95% CI ±0.1330), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer__covered_top1`: Δ=+0.4006 (95% CI ±0.1220), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__covered_top1`: Δ=+0.3622 (95% CI ±0.1384), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__chained_top1`: Δ=+0.0071 (95% CI ±0.0040), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__chained_top1`: Δ=+0.0050 (95% CI ±0.0052), p_exact=0.1250 (n=5)
- `engram_tem__vs__random_sparse_tem__chained_top1`: Δ=+0.0064 (95% CI ±0.0019), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__chained_top1`: Δ=+0.0039 (95% CI ±0.0057), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_tem__chained_top1`: Δ=+0.0069 (95% CI ±0.0026), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer__chained_top1`: Δ=+0.0050 (95% CI ±0.0133), p_exact=0.3750 (n=5)
- `engram_tem__vs__vanilla_tem__chained_top1`: Δ=-0.0016 (95% CI ±0.0048), p_exact=0.5000 (n=5)
- `engram_tem__vs__gru__acc`: Δ=+0.0218 (95% CI ±0.0145), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__acc`: Δ=-0.0003 (95% CI ±0.0084), p_exact=0.9375 (n=5)
- `engram_tem__vs__random_sparse_tem__acc`: Δ=+0.0242 (95% CI ±0.0150), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__acc`: Δ=-0.0021 (95% CI ±0.0090), p_exact=0.5625 (n=5)
- `engram_tem__vs__sw_tem__acc`: Δ=+0.0240 (95% CI ±0.0126), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer__acc`: Δ=+0.0163 (95% CI ±0.0188), p_exact=0.1250 (n=5)
- `engram_tem__vs__vanilla_tem__acc`: Δ=+0.0227 (95% CI ±0.0149), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__bwt`: Δ=+0.0601 (95% CI ±0.0241), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__bwt`: Δ=-0.0047 (95% CI ±0.0065), p_exact=0.1875 (n=5)
- `engram_tem__vs__random_sparse_tem__bwt`: Δ=+0.0202 (95% CI ±0.0133), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__bwt`: Δ=-0.0020 (95% CI ±0.0081), p_exact=0.5625 (n=5)
- `engram_tem__vs__sw_tem__bwt`: Δ=+0.0194 (95% CI ±0.0146), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer__bwt`: Δ=+0.0400 (95% CI ±0.0323), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__bwt`: Δ=+0.0198 (95% CI ±0.0142), p_exact=0.0625 (n=5)

## Stage 11 complex grid — object

Headline key `100|object|revealed`; n_queries = 20

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 5 | 28674 | 22528 | 0.1905 ± 0.0591 | 0.2112 ± 0.0763 | 0.4333 ± 0.3456 | — | 0.1009 ± 0.0150 | 0.0068 ± 0.0176 | reference (Stage 14 full model) |
| gru_ewc | 5 | 31216 | 0 | 0.1564 ± 0.0322 | 0.2112 ± 0.0763 | 0.1667 ± 0.2357 | — | 0.0407 ± 0.0044 | -0.0028 ± 0.0063 | reference (Stage 14 full model) |
| hopfield_transformer | 5 | 342962 | 22528 | 0.1930 ± 0.0455 | 0.2112 ± 0.0763 | 0.5667 ± 0.2789 | — | 0.0786 ± 0.0130 | -0.0263 ± 0.0157 | reference (Stage 14 full model) |
| random_sparse_etem | 5 | 14410 | 22528 | 0.1855 ± 0.0275 | 0.2112 ± 0.0763 | 0.3000 ± 0.4150 | — | 0.0833 ± 0.0208 | -0.0114 ± 0.0108 | reference (Stage 14 full model) |
| sw_etem | 5 | 14338 | 22528 | 0.1855 ± 0.0275 | 0.2112 ± 0.0763 | 0.3000 ± 0.4150 | — | 0.0843 ± 0.0178 | -0.0092 ± 0.0249 | reference (Stage 14 full model) |
| transformer_replay | 5 | 105968 | 22528 | 0.1564 ± 0.0322 | 0.2112 ± 0.0763 | 0.1667 ± 0.2357 | — | 0.0422 ± 0.0051 | -0.0003 ± 0.0095 | reference (Stage 14 full model) |
| vanilla_tem | 5 | 28674 | 6144 | 0.1564 ± 0.0322 | 0.2112 ± 0.0763 | 0.1667 ± 0.2357 | — | 0.0375 ± 0.0034 | -0.0028 ± 0.0026 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=+0.0341 (95% CI ±0.0436), p_exact=0.2500 (n=5)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=-0.0026 (95% CI ±0.0893), p_exact=1.0000 (n=5)
- `engram_tem__vs__random_sparse_etem__raw_top1`: Δ=+0.0050 (95% CI ±0.0846), p_exact=1.0000 (n=5)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=+0.0050 (95% CI ±0.0846), p_exact=1.0000 (n=5)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=+0.0341 (95% CI ±0.0436), p_exact=0.2500 (n=5)
- `engram_tem__vs__vanilla_tem__raw_top1`: Δ=+0.0341 (95% CI ±0.0436), p_exact=0.2500 (n=5)
- `engram_tem__vs__gru_ewc__covered_top1`: Δ=+0.2667 (95% CI ±0.5193), p_exact=0.2500 (n=5)
- `engram_tem__vs__hopfield_transformer__covered_top1`: Δ=-0.1333 (95% CI ±0.4718), p_exact=0.5625 (n=5)
- `engram_tem__vs__random_sparse_etem__covered_top1`: Δ=+0.1333 (95% CI ±0.6768), p_exact=0.7500 (n=5)
- `engram_tem__vs__sw_etem__covered_top1`: Δ=+0.1333 (95% CI ±0.6768), p_exact=0.7500 (n=5)
- `engram_tem__vs__transformer_replay__covered_top1`: Δ=+0.2667 (95% CI ±0.5193), p_exact=0.2500 (n=5)
- `engram_tem__vs__vanilla_tem__covered_top1`: Δ=+0.2667 (95% CI ±0.5193), p_exact=0.2500 (n=5)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.0602 (95% CI ±0.0215), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=+0.0223 (95% CI ±0.0211), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__acc`: Δ=+0.0176 (95% CI ±0.0178), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__acc`: Δ=+0.0166 (95% CI ±0.0152), p_exact=0.1250 (n=5)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.0587 (95% CI ±0.0164), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__acc`: Δ=+0.0634 (95% CI ±0.0181), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__bwt`: Δ=+0.0096 (95% CI ±0.0214), p_exact=0.3125 (n=5)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0331 (95% CI ±0.0289), p_exact=0.1250 (n=5)
- `engram_tem__vs__random_sparse_etem__bwt`: Δ=+0.0182 (95% CI ±0.0276), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__bwt`: Δ=+0.0160 (95% CI ±0.0414), p_exact=0.3125 (n=5)
- `engram_tem__vs__transformer_replay__bwt`: Δ=+0.0071 (95% CI ±0.0261), p_exact=0.5625 (n=5)
- `engram_tem__vs__vanilla_tem__bwt`: Δ=+0.0097 (95% CI ±0.0216), p_exact=0.2500 (n=5)

## Stage 11 complex grid — doorway revealed

Headline key `100|doorway|revealed`; n_queries = 64

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 5 | 28674 | 22528 | 0.0719 ± 0.0559 | 0.1437 ± 0.0557 | 0.4593 ± 0.2253 | — | 0.1009 ± 0.0150 | 0.0068 ± 0.0176 | reference (Stage 14 full model) |
| gru_ewc | 5 | 31216 | 0 | 0.0094 ± 0.0086 | 0.1437 ± 0.0557 | 0.0333 ± 0.0745 | — | 0.0407 ± 0.0044 | -0.0028 ± 0.0063 | reference (Stage 14 full model) |
| hopfield_transformer | 5 | 342962 | 22528 | 0.0500 ± 0.0204 | 0.1437 ± 0.0557 | 0.3205 ± 0.0566 | — | 0.0786 ± 0.0130 | -0.0263 ± 0.0157 | reference (Stage 14 full model) |
| random_sparse_etem | 5 | 14410 | 22528 | 0.0437 ± 0.0356 | 0.1437 ± 0.0557 | 0.2857 ± 0.2027 | — | 0.0833 ± 0.0208 | -0.0114 ± 0.0108 | reference (Stage 14 full model) |
| sw_etem | 5 | 14338 | 22528 | 0.0406 ± 0.0450 | 0.1437 ± 0.0557 | 0.2352 ± 0.1932 | — | 0.0843 ± 0.0178 | -0.0092 ± 0.0249 | reference (Stage 14 full model) |
| transformer_replay | 5 | 105968 | 22528 | 0.0125 ± 0.0131 | 0.1437 ± 0.0557 | 0.0467 ± 0.0730 | — | 0.0422 ± 0.0051 | -0.0003 ± 0.0095 | reference (Stage 14 full model) |
| vanilla_tem | 5 | 28674 | 6144 | 0.0000 ± 0.0000 | 0.1437 ± 0.0557 | 0.0000 ± 0.0000 | — | 0.0375 ± 0.0034 | -0.0028 ± 0.0026 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=+0.0625 (95% CI ±0.0643), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=+0.0219 (95% CI ±0.0506), p_exact=0.5000 (n=5)
- `engram_tem__vs__random_sparse_etem__raw_top1`: Δ=+0.0281 (95% CI ±0.0347), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=+0.0312 (95% CI ±0.0194), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=+0.0594 (95% CI ±0.0691), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__raw_top1`: Δ=+0.0719 (95% CI ±0.0694), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__covered_top1`: Δ=+0.4260 (95% CI ±0.3209), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__covered_top1`: Δ=+0.1388 (95% CI ±0.2420), p_exact=0.2500 (n=5)
- `engram_tem__vs__random_sparse_etem__covered_top1`: Δ=+0.1736 (95% CI ±0.1149), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__covered_top1`: Δ=+0.2240 (95% CI ±0.1470), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer_replay__covered_top1`: Δ=+0.4126 (95% CI ±0.3032), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__covered_top1`: Δ=+0.4593 (95% CI ±0.2797), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.0602 (95% CI ±0.0215), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=+0.0223 (95% CI ±0.0211), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__acc`: Δ=+0.0176 (95% CI ±0.0178), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__acc`: Δ=+0.0166 (95% CI ±0.0152), p_exact=0.1250 (n=5)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.0587 (95% CI ±0.0164), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__acc`: Δ=+0.0634 (95% CI ±0.0181), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__bwt`: Δ=+0.0096 (95% CI ±0.0214), p_exact=0.3125 (n=5)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0331 (95% CI ±0.0289), p_exact=0.1250 (n=5)
- `engram_tem__vs__random_sparse_etem__bwt`: Δ=+0.0182 (95% CI ±0.0276), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__bwt`: Δ=+0.0160 (95% CI ±0.0414), p_exact=0.3125 (n=5)
- `engram_tem__vs__transformer_replay__bwt`: Δ=+0.0071 (95% CI ±0.0261), p_exact=0.5625 (n=5)
- `engram_tem__vs__vanilla_tem__bwt`: Δ=+0.0097 (95% CI ±0.0216), p_exact=0.2500 (n=5)

## Stage 11 complex grid — doorway strict

Headline key `100|doorway|strict`; n_queries = 64

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 5 | 28674 | 22528 | 0.0031 ± 0.0070 | 0.0000 ± 0.0000 | — | — | 0.1009 ± 0.0150 | 0.0068 ± 0.0176 | reference (Stage 14 full model) |
| gru_ewc | 5 | 31216 | 0 | 0.0031 ± 0.0070 | 0.0000 ± 0.0000 | — | — | 0.0407 ± 0.0044 | -0.0028 ± 0.0063 | reference (Stage 14 full model) |
| hopfield_transformer | 5 | 342962 | 22528 | 0.0125 ± 0.0070 | 0.0000 ± 0.0000 | — | — | 0.0786 ± 0.0130 | -0.0263 ± 0.0157 | reference (Stage 14 full model) |
| random_sparse_etem | 5 | 14410 | 22528 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | — | — | 0.0833 ± 0.0208 | -0.0114 ± 0.0108 | reference (Stage 14 full model) |
| sw_etem | 5 | 14338 | 22528 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | — | — | 0.0843 ± 0.0178 | -0.0092 ± 0.0249 | reference (Stage 14 full model) |
| transformer_replay | 5 | 105968 | 22528 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | — | — | 0.0422 ± 0.0051 | -0.0003 ± 0.0095 | reference (Stage 14 full model) |
| vanilla_tem | 5 | 28674 | 6144 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | — | — | 0.0375 ± 0.0034 | -0.0028 ± 0.0026 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=+0.0000 (95% CI ±0.0137), p_exact=1.0000 (n=5)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=-0.0094 (95% CI ±0.0106), p_exact=0.2500 (n=5)
- `engram_tem__vs__random_sparse_etem__raw_top1`: Δ=+0.0031 (95% CI ±0.0087), p_exact=1.0000 (n=5)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=+0.0031 (95% CI ±0.0087), p_exact=1.0000 (n=5)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=+0.0031 (95% CI ±0.0087), p_exact=1.0000 (n=5)
- `engram_tem__vs__vanilla_tem__raw_top1`: Δ=+0.0031 (95% CI ±0.0087), p_exact=1.0000 (n=5)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.0602 (95% CI ±0.0215), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=+0.0223 (95% CI ±0.0211), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__acc`: Δ=+0.0176 (95% CI ±0.0178), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__acc`: Δ=+0.0166 (95% CI ±0.0152), p_exact=0.1250 (n=5)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.0587 (95% CI ±0.0164), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__acc`: Δ=+0.0634 (95% CI ±0.0181), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__bwt`: Δ=+0.0096 (95% CI ±0.0214), p_exact=0.3125 (n=5)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0331 (95% CI ±0.0289), p_exact=0.1250 (n=5)
- `engram_tem__vs__random_sparse_etem__bwt`: Δ=+0.0182 (95% CI ±0.0276), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__bwt`: Δ=+0.0160 (95% CI ±0.0414), p_exact=0.3125 (n=5)
- `engram_tem__vs__transformer_replay__bwt`: Δ=+0.0071 (95% CI ±0.0261), p_exact=0.5625 (n=5)
- `engram_tem__vs__vanilla_tem__bwt`: Δ=+0.0097 (95% CI ±0.0216), p_exact=0.2500 (n=5)

## Stage 12a royal pedigrees

Headline key `100`; n_queries = 1007

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 5 | 32770 | 24576 | 0.0330 ± 0.0076 | 0.0759 ± 0.0169 | 0.3135 ± 0.1168 | — | 0.0321 ± 0.0062 | -0.0327 ± 0.0134 | reference (Stage 14 full model) |
| gru_ewc | 5 | 33280 | 0 | 0.0121 ± 0.0049 | 0.0759 ± 0.0169 | 0.0139 ± 0.0153 | — | 0.0200 ± 0.0062 | -0.0093 ± 0.0058 | reference (Stage 14 full model) |
| hopfield_transformer | 5 | 347074 | 24576 | 0.0459 ± 0.0125 | 0.0759 ± 0.0169 | 0.5497 ± 0.1249 | — | 0.0535 ± 0.0132 | -0.0242 ± 0.0123 | reference (Stage 14 full model) |
| random_sparse_etem | 5 | 18506 | 24576 | 0.0437 ± 0.0211 | 0.0759 ± 0.0169 | 0.5449 ± 0.2603 | — | 0.0560 ± 0.0084 | -0.0304 ± 0.0179 | reference (Stage 14 full model) |
| sw_etem | 5 | 18434 | 24576 | 0.0447 ± 0.0207 | 0.0759 ± 0.0169 | 0.6003 ± 0.2711 | — | 0.0578 ± 0.0139 | -0.0261 ± 0.0151 | reference (Stage 14 full model) |
| transformer_replay | 5 | 108032 | 24576 | 0.0183 ± 0.0163 | 0.0759 ± 0.0169 | 0.0351 ± 0.0481 | — | 0.0224 ± 0.0057 | -0.0250 ± 0.0086 | reference (Stage 14 full model) |
| vanilla_tem | 5 | 32770 | 8192 | 0.0185 ± 0.0033 | 0.0759 ± 0.0169 | 0.0275 ± 0.0185 | — | 0.0135 ± 0.0033 | -0.0501 ± 0.0039 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=+0.0209 (95% CI ±0.0140), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=-0.0129 (95% CI ±0.0123), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__raw_top1`: Δ=-0.0107 (95% CI ±0.0186), p_exact=0.1875 (n=5)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=-0.0117 (95% CI ±0.0183), p_exact=0.1875 (n=5)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=+0.0147 (95% CI ±0.0241), p_exact=0.1875 (n=5)
- `engram_tem__vs__vanilla_tem__raw_top1`: Δ=+0.0145 (95% CI ±0.0125), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__covered_top1`: Δ=+0.2996 (95% CI ±0.1493), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__covered_top1`: Δ=-0.2363 (95% CI ±0.1563), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__covered_top1`: Δ=-0.2314 (95% CI ±0.2165), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__covered_top1`: Δ=-0.2868 (95% CI ±0.2498), p_exact=0.1250 (n=5)
- `engram_tem__vs__transformer_replay__covered_top1`: Δ=+0.2784 (95% CI ±0.1776), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__covered_top1`: Δ=+0.2860 (95% CI ±0.1574), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.0121 (95% CI ±0.0073), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=-0.0214 (95% CI ±0.0194), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__acc`: Δ=-0.0239 (95% CI ±0.0129), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__acc`: Δ=-0.0258 (95% CI ±0.0192), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.0097 (95% CI ±0.0145), p_exact=0.2500 (n=5)
- `engram_tem__vs__vanilla_tem__acc`: Δ=+0.0185 (95% CI ±0.0050), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__bwt`: Δ=-0.0234 (95% CI ±0.0173), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=-0.0085 (95% CI ±0.0173), p_exact=0.1875 (n=5)
- `engram_tem__vs__random_sparse_etem__bwt`: Δ=-0.0023 (95% CI ±0.0305), p_exact=1.0000 (n=5)
- `engram_tem__vs__sw_etem__bwt`: Δ=-0.0066 (95% CI ±0.0227), p_exact=0.5000 (n=5)
- `engram_tem__vs__transformer_replay__bwt`: Δ=-0.0077 (95% CI ±0.0223), p_exact=0.4375 (n=5)
- `engram_tem__vs__vanilla_tem__bwt`: Δ=+0.0174 (95% CI ±0.0180), p_exact=0.0625 (n=5)

## Stage 12b FB15k-237

Headline key `200`; n_queries = 2322

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 5 | 161474 | 81920 | 0.0326 ± 0.0014 | 0.0672 ± 0.0045 | 0.1294 ± 0.0254 | — | 0.0320 ± 0.0020 | -0.0509 ± 0.0033 | reference (Stage 14 full model) |
| gru_ewc | 5 | 33280 | 0 | 0.0593 ± 0.0058 | 0.0672 ± 0.0045 | 0.0548 ± 0.0143 | — | 0.0609 ± 0.0065 | -0.1934 ± 0.0156 | reference (Stage 14 full model) |
| hopfield_transformer | 5 | 1218370 | 81920 | 0.0190 ± 0.0035 | 0.0672 ± 0.0045 | 0.0130 ± 0.0106 | — | 0.0191 ± 0.0035 | -0.1137 ± 0.0157 | reference (Stage 14 full model) |
| random_sparse_etem | 5 | 104186 | 81920 | 0.0274 ± 0.0037 | 0.0672 ± 0.0045 | 0.1125 ± 0.0299 | — | 0.0270 ± 0.0034 | -0.0563 ± 0.0081 | reference (Stage 14 full model) |
| sw_etem_full | 5 | 3932162 | 81920 | 0.0279 ± 0.0030 | 0.0672 ± 0.0045 | 0.1429 ± 0.0214 | — | 0.0282 ± 0.0032 | -0.0589 ± 0.0038 | reference (Stage 14 full model) |
| sw_etem | 5 | 104130 | 81920 | 0.0320 ± 0.0055 | 0.0672 ± 0.0045 | 0.0945 ± 0.0250 | — | 0.0315 ± 0.0052 | -0.0461 ± 0.0144 | reference (Stage 14 full model) |
| transformer_replay | 5 | 108032 | 81920 | 0.1219 ± 0.0118 | 0.0672 ± 0.0045 | 0.1322 ± 0.0482 | — | 0.1264 ± 0.0108 | -0.0251 ± 0.0157 | reference (Stage 14 full model) |
| vanilla_tem | 5 | 161474 | 16384 | 0.0538 ± 0.0054 | 0.0672 ± 0.0045 | 0.0686 ± 0.0325 | — | 0.0555 ± 0.0056 | -0.0397 ± 0.0078 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=-0.0267 (95% CI ±0.0057), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=+0.0136 (95% CI ±0.0047), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__raw_top1`: Δ=+0.0053 (95% CI ±0.0058), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem_full__raw_top1`: Δ=+0.0047 (95% CI ±0.0049), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=+0.0006 (95% CI ±0.0083), p_exact=1.0000 (n=5)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=-0.0892 (95% CI ±0.0137), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__raw_top1`: Δ=-0.0212 (95% CI ±0.0068), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__covered_top1`: Δ=+0.0746 (95% CI ±0.0445), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__covered_top1`: Δ=+0.1165 (95% CI ±0.0347), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__covered_top1`: Δ=+0.0169 (95% CI ±0.0336), p_exact=0.2500 (n=5)
- `engram_tem__vs__sw_etem_full__covered_top1`: Δ=-0.0135 (95% CI ±0.0265), p_exact=0.2500 (n=5)
- `engram_tem__vs__sw_etem__covered_top1`: Δ=+0.0349 (95% CI ±0.0523), p_exact=0.1875 (n=5)
- `engram_tem__vs__transformer_replay__covered_top1`: Δ=-0.0027 (95% CI ±0.0753), p_exact=1.0000 (n=5)
- `engram_tem__vs__vanilla_tem__covered_top1`: Δ=+0.0609 (95% CI ±0.0668), p_exact=0.1250 (n=5)
- `engram_tem__vs__gru_ewc__acc`: Δ=-0.0289 (95% CI ±0.0068), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=+0.0129 (95% CI ±0.0039), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__acc`: Δ=+0.0051 (95% CI ±0.0063), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem_full__acc`: Δ=+0.0038 (95% CI ±0.0061), p_exact=0.1875 (n=5)
- `engram_tem__vs__sw_etem__acc`: Δ=+0.0005 (95% CI ±0.0084), p_exact=0.8750 (n=5)
- `engram_tem__vs__transformer_replay__acc`: Δ=-0.0944 (95% CI ±0.0133), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__acc`: Δ=-0.0235 (95% CI ±0.0067), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__bwt`: Δ=+0.1425 (95% CI ±0.0218), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0628 (95% CI ±0.0193), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__bwt`: Δ=+0.0054 (95% CI ±0.0071), p_exact=0.1875 (n=5)
- `engram_tem__vs__sw_etem_full__bwt`: Δ=+0.0081 (95% CI ±0.0047), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__bwt`: Δ=-0.0047 (95% CI ±0.0177), p_exact=0.5000 (n=5)
- `engram_tem__vs__transformer_replay__bwt`: Δ=-0.0258 (95% CI ±0.0198), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__bwt`: Δ=-0.0111 (95% CI ±0.0132), p_exact=0.1250 (n=5)

## Stage 13 grid (revealed)

Headline key `100|revealed`; n_queries = 144

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 5 | 24578 | 20480 | 0.0889 ± 0.0257 | 0.1944 ± 0.0202 | 0.4422 ± 0.1184 | — | 0.1347 ± 0.0217 | -0.0039 ± 0.0138 | reference (Stage 14 full model) |
| gru_ewc | 5 | 29152 | 0 | 0.0111 ± 0.0062 | 0.1944 ± 0.0202 | 0.0000 ± 0.0000 | — | 0.0111 ± 0.0050 | 0.0028 ± 0.0062 | reference (Stage 14 full model) |
| gru | 5 | 29152 | 0 | 0.0042 ± 0.0062 | 0.1944 ± 0.0202 | 0.0148 ± 0.0203 | — | 0.0093 ± 0.0049 | 0.0067 ± 0.0072 | reference (Stage 14 full model) |
| hopfield_transformer | 5 | 338850 | 20480 | 0.0528 ± 0.0188 | 0.1944 ± 0.0202 | 0.2610 ± 0.1116 | — | 0.0829 ± 0.0203 | -0.0106 ± 0.0174 | reference (Stage 14 full model) |
| sw_etem | 5 | 10242 | 20480 | 0.0889 ± 0.0238 | 0.1944 ± 0.0202 | 0.4414 ± 0.0993 | — | 0.1403 ± 0.0198 | 0.0022 ± 0.0063 | reference (Stage 14 full model) |
| transformer_replay | 5 | 103904 | 20480 | 0.0056 ± 0.0058 | 0.1944 ± 0.0202 | 0.0286 ± 0.0317 | — | 0.0125 ± 0.0048 | 0.0089 ± 0.0053 | reference (Stage 14 full model) |
| transformer | 5 | 103904 | 0 | 0.0111 ± 0.0062 | 0.1944 ± 0.0202 | 0.0294 ± 0.0301 | — | 0.0102 ± 0.0053 | 0.0050 ± 0.0053 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=+0.0778 (95% CI ±0.0313), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__raw_top1`: Δ=+0.0847 (95% CI ±0.0378), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=+0.0361 (95% CI ±0.0415), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=+0.0000 (95% CI ±0.0086), p_exact=1.0000 (n=5)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=+0.0833 (95% CI ±0.0323), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer__raw_top1`: Δ=+0.0778 (95% CI ±0.0373), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__covered_top1`: Δ=+0.4422 (95% CI ±0.1470), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__covered_top1`: Δ=+0.4274 (95% CI ±0.1607), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__covered_top1`: Δ=+0.1812 (95% CI ±0.2013), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__covered_top1`: Δ=+0.0008 (95% CI ±0.0574), p_exact=1.0000 (n=5)
- `engram_tem__vs__transformer_replay__covered_top1`: Δ=+0.4136 (95% CI ±0.1527), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer__covered_top1`: Δ=+0.4128 (95% CI ±0.1813), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.1236 (95% CI ±0.0230), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__acc`: Δ=+0.1255 (95% CI ±0.0272), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=+0.0519 (95% CI ±0.0176), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__acc`: Δ=-0.0056 (95% CI ±0.0066), p_exact=0.1250 (n=5)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.1222 (95% CI ±0.0211), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer__acc`: Δ=+0.1245 (95% CI ±0.0261), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__bwt`: Δ=-0.0067 (95% CI ±0.0173), p_exact=0.5000 (n=5)
- `engram_tem__vs__gru__bwt`: Δ=-0.0106 (95% CI ±0.0237), p_exact=0.2500 (n=5)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0067 (95% CI ±0.0159), p_exact=0.3750 (n=5)
- `engram_tem__vs__sw_etem__bwt`: Δ=-0.0061 (95% CI ±0.0105), p_exact=0.2500 (n=5)
- `engram_tem__vs__transformer_replay__bwt`: Δ=-0.0128 (95% CI ±0.0208), p_exact=0.1250 (n=5)
- `engram_tem__vs__transformer__bwt`: Δ=-0.0089 (95% CI ±0.0175), p_exact=0.3750 (n=5)

## Stage 13 grid (strict)

Headline key `100|strict`; n_queries = 144

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 5 | 24578 | 20480 | 0.0042 ± 0.0062 | 0.0000 ± 0.0000 | — | — | 0.1347 ± 0.0217 | -0.0039 ± 0.0138 | reference (Stage 14 full model) |
| gru_ewc | 5 | 29152 | 0 | 0.0194 ± 0.0173 | 0.0000 ± 0.0000 | — | — | 0.0111 ± 0.0050 | 0.0028 ± 0.0062 | reference (Stage 14 full model) |
| gru | 5 | 29152 | 0 | 0.0069 ± 0.0049 | 0.0000 ± 0.0000 | — | — | 0.0093 ± 0.0049 | 0.0067 ± 0.0072 | reference (Stage 14 full model) |
| hopfield_transformer | 5 | 338850 | 20480 | 0.0042 ± 0.0038 | 0.0000 ± 0.0000 | — | — | 0.0829 ± 0.0203 | -0.0106 ± 0.0174 | reference (Stage 14 full model) |
| sw_etem | 5 | 10242 | 20480 | 0.0014 ± 0.0031 | 0.0000 ± 0.0000 | — | — | 0.1403 ± 0.0198 | 0.0022 ± 0.0063 | reference (Stage 14 full model) |
| transformer_replay | 5 | 103904 | 20480 | 0.0028 ± 0.0062 | 0.0000 ± 0.0000 | — | — | 0.0125 ± 0.0048 | 0.0089 ± 0.0053 | reference (Stage 14 full model) |
| transformer | 5 | 103904 | 0 | 0.0056 ± 0.0031 | 0.0000 ± 0.0000 | — | — | 0.0102 ± 0.0053 | 0.0050 ± 0.0053 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=-0.0153 (95% CI ±0.0239), p_exact=0.1250 (n=5)
- `engram_tem__vs__gru__raw_top1`: Δ=-0.0028 (95% CI ±0.0098), p_exact=0.7500 (n=5)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=+0.0000 (95% CI ±0.0086), p_exact=1.0000 (n=5)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=+0.0028 (95% CI ±0.0047), p_exact=0.5000 (n=5)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=+0.0014 (95% CI ±0.0039), p_exact=1.0000 (n=5)
- `engram_tem__vs__transformer__raw_top1`: Δ=-0.0014 (95% CI ±0.0094), p_exact=1.0000 (n=5)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.1236 (95% CI ±0.0230), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__acc`: Δ=+0.1255 (95% CI ±0.0272), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=+0.0519 (95% CI ±0.0176), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__acc`: Δ=-0.0056 (95% CI ±0.0066), p_exact=0.1250 (n=5)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.1222 (95% CI ±0.0211), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer__acc`: Δ=+0.1245 (95% CI ±0.0261), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__bwt`: Δ=-0.0067 (95% CI ±0.0173), p_exact=0.5000 (n=5)
- `engram_tem__vs__gru__bwt`: Δ=-0.0106 (95% CI ±0.0237), p_exact=0.2500 (n=5)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0067 (95% CI ±0.0159), p_exact=0.3750 (n=5)
- `engram_tem__vs__sw_etem__bwt`: Δ=-0.0061 (95% CI ±0.0105), p_exact=0.2500 (n=5)
- `engram_tem__vs__transformer_replay__bwt`: Δ=-0.0128 (95% CI ±0.0208), p_exact=0.1250 (n=5)
- `engram_tem__vs__transformer__bwt`: Δ=-0.0089 (95% CI ±0.0175), p_exact=0.3750 (n=5)

## Stage 13 WN18RR

Headline key `200|guided`; n_queries = 1627

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 5 | 98306 | 81920 | 0.0572 ± 0.0086 | 0.0624 ± 0.0197 | 0.4117 ± 0.0886 | — | 0.0502 ± 0.0090 | -0.0109 ± 0.0051 | reference (Stage 14 full model) |
| gru_ewc | 5 | 33280 | 0 | 0.0286 ± 0.0087 | 0.0624 ± 0.0197 | 0.0424 ± 0.0621 | — | 0.0227 ± 0.0077 | -0.0592 ± 0.0182 | reference (Stage 14 full model) |
| gru | 5 | 33280 | 0 | 0.0336 ± 0.0048 | 0.0624 ± 0.0197 | 0.0489 ± 0.0524 | — | 0.0283 ± 0.0048 | -0.0711 ± 0.0223 | reference (Stage 14 full model) |
| hopfield_transformer | 5 | 1218370 | 81920 | 0.0258 ± 0.0036 | 0.0624 ± 0.0197 | 0.0622 ± 0.0515 | — | 0.0207 ± 0.0029 | -0.0694 ± 0.0092 | reference (Stage 14 full model) |
| sw_etem | 5 | 40962 | 81920 | 0.0584 ± 0.0094 | 0.0624 ± 0.0197 | 0.4444 ± 0.0625 | — | 0.0511 ± 0.0080 | -0.0092 ± 0.0035 | reference (Stage 14 full model) |
| transformer_replay | 5 | 108032 | 81920 | 0.0654 ± 0.0143 | 0.0624 ± 0.0197 | 0.0631 ± 0.0566 | — | 0.0582 ± 0.0113 | -0.0248 ± 0.0212 | reference (Stage 14 full model) |
| transformer | 5 | 108032 | 0 | 0.0376 ± 0.0164 | 0.0624 ± 0.0197 | 0.0155 ± 0.0098 | — | 0.0323 ± 0.0154 | -0.0621 ± 0.0326 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=+0.0285 (95% CI ±0.0118), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__raw_top1`: Δ=+0.0236 (95% CI ±0.0141), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=+0.0313 (95% CI ±0.0078), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=-0.0012 (95% CI ±0.0145), p_exact=0.8750 (n=5)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=-0.0082 (95% CI ±0.0257), p_exact=0.5625 (n=5)
- `engram_tem__vs__transformer__raw_top1`: Δ=+0.0195 (95% CI ±0.0241), p_exact=0.1250 (n=5)
- `engram_tem__vs__gru_ewc__covered_top1`: Δ=+0.3693 (95% CI ±0.1558), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__covered_top1`: Δ=+0.3628 (95% CI ±0.1407), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__covered_top1`: Δ=+0.3495 (95% CI ±0.1446), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__covered_top1`: Δ=-0.0327 (95% CI ±0.0725), p_exact=0.3750 (n=5)
- `engram_tem__vs__transformer_replay__covered_top1`: Δ=+0.3486 (95% CI ±0.1316), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer__covered_top1`: Δ=+0.3962 (95% CI ±0.1187), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.0275 (95% CI ±0.0117), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__acc`: Δ=+0.0219 (95% CI ±0.0146), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=+0.0295 (95% CI ±0.0090), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__acc`: Δ=-0.0009 (95% CI ±0.0120), p_exact=0.8750 (n=5)
- `engram_tem__vs__transformer_replay__acc`: Δ=-0.0080 (95% CI ±0.0226), p_exact=0.3750 (n=5)
- `engram_tem__vs__transformer__acc`: Δ=+0.0179 (95% CI ±0.0225), p_exact=0.1250 (n=5)
- `engram_tem__vs__gru_ewc__bwt`: Δ=+0.0483 (95% CI ±0.0283), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__bwt`: Δ=+0.0602 (95% CI ±0.0240), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0586 (95% CI ±0.0139), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__bwt`: Δ=-0.0017 (95% CI ±0.0079), p_exact=0.7500 (n=5)
- `engram_tem__vs__transformer_replay__bwt`: Δ=+0.0139 (95% CI ±0.0309), p_exact=0.3750 (n=5)
- `engram_tem__vs__transformer__bwt`: Δ=+0.0512 (95% CI ±0.0369), p_exact=0.0625 (n=5)

## Stage 14 family trees

Headline key `100`; n_queries = 144

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| sw_etem_attractor2 | 5 | 20482 | 20480 | 0.1597 ± 0.0329 | 0.6333 ± 0.0686 | 0.1976 ± 0.0649 | 0.0542 ± 0.0124 | 0.1565 ± 0.0102 | -0.1178 ± 0.0247 | reference (Stage 14 full model) |
| sw_etem_attractor3 | 5 | 20482 | 20480 | 0.1597 ± 0.0329 | 0.6333 ± 0.0686 | 0.1976 ± 0.0649 | 0.0542 ± 0.0151 | 0.1565 ± 0.0102 | -0.1178 ± 0.0247 | reference (Stage 14 full model) |
| sw_etem_base | 5 | 20482 | 20480 | 0.1597 ± 0.0329 | 0.6333 ± 0.0686 | 0.1976 ± 0.0649 | 0.0528 ± 0.0160 | 0.1565 ± 0.0102 | -0.1178 ± 0.0247 | reference (Stage 14 full model) |
| sw_etem_combined | 5 | 26946 | 20480 | 0.1681 ± 0.0323 | 0.6333 ± 0.0686 | 0.1985 ± 0.0597 | 0.0472 ± 0.0114 | 0.1074 ± 0.0076 | -0.1372 ± 0.0238 | reference (Stage 14 full model) |
| sw_etem_factorized | 5 | 26946 | 20480 | 0.1528 ± 0.0420 | 0.6333 ± 0.0686 | 0.2121 ± 0.0681 | 0.0556 ± 0.0208 | 0.1528 ± 0.0376 | -0.0383 ± 0.0421 | reference (Stage 14 full model) |
| sw_etem_gk_sparse | 5 | 20482 | 20480 | 0.1736 ± 0.0110 | 0.6333 ± 0.0686 | 0.1936 ± 0.0244 | 0.0458 ± 0.0181 | 0.0843 ± 0.0111 | -0.1861 ± 0.0309 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `sw_etem_attractor2__vs__sw_etem_attractor3__raw_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__raw_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__raw_top1`: Δ=-0.0083 (95% CI ±0.0478), p_exact=0.7500 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__raw_top1`: Δ=+0.0069 (95% CI ±0.0559), p_exact=0.7500 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__raw_top1`: Δ=-0.0139 (95% CI ±0.0503), p_exact=0.8750 (n=5)
- `sw_etem_attractor2__vs__sw_etem_attractor3__covered_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__covered_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__covered_top1`: Δ=-0.0008 (95% CI ±0.0599), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__covered_top1`: Δ=-0.0145 (95% CI ±0.0647), p_exact=0.5625 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__covered_top1`: Δ=+0.0040 (95% CI ±0.0779), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_attractor3__chained_top1`: Δ=+0.0000 (95% CI ±0.0061), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__chained_top1`: Δ=+0.0014 (95% CI ±0.0112), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__chained_top1`: Δ=+0.0069 (95% CI ±0.0183), p_exact=0.3750 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__chained_top1`: Δ=-0.0014 (95% CI ±0.0231), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__chained_top1`: Δ=+0.0083 (95% CI ±0.0275), p_exact=0.5000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_attractor3__acc`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__acc`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__acc`: Δ=+0.0491 (95% CI ±0.0098), p_exact=0.0625 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__acc`: Δ=+0.0037 (95% CI ±0.0458), p_exact=0.9375 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__acc`: Δ=+0.0722 (95% CI ±0.0158), p_exact=0.0625 (n=5)
- `sw_etem_attractor2__vs__sw_etem_attractor3__bwt`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__bwt`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__bwt`: Δ=+0.0194 (95% CI ±0.0367), p_exact=0.2500 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__bwt`: Δ=-0.0794 (95% CI ±0.0491), p_exact=0.0625 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__bwt`: Δ=+0.0683 (95% CI ±0.0222), p_exact=0.0625 (n=5)

## Stage 14 WN18RR (relation-aware)

Headline key `200`; n_queries = 1627

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| sw_etem_attractor2 | 5 | 229378 | 81920 | 0.0551 ± 0.0125 | 0.0624 ± 0.0197 | 0.4480 ± 0.0786 | 0.0194 ± 0.0077 | 0.0478 ± 0.0099 | -0.0114 ± 0.0045 | reference (Stage 14 full model) |
| sw_etem_attractor3 | 5 | 229378 | 81920 | 0.0551 ± 0.0125 | 0.0624 ± 0.0197 | 0.4480 ± 0.0786 | 0.0213 ± 0.0080 | 0.0478 ± 0.0099 | -0.0114 ± 0.0045 | reference (Stage 14 full model) |
| sw_etem_base | 5 | 229378 | 81920 | 0.0551 ± 0.0125 | 0.0624 ± 0.0197 | 0.4480 ± 0.0786 | 0.0152 ± 0.0031 | 0.0478 ± 0.0099 | -0.0114 ± 0.0045 | reference (Stage 14 full model) |
| sw_etem_combined | 5 | 75202 | 81920 | 0.0527 ± 0.0086 | 0.0624 ± 0.0197 | 0.3904 ± 0.0369 | 0.0210 ± 0.0060 | 0.0466 ± 0.0082 | -0.0093 ± 0.0070 | reference (Stage 14 full model) |
| sw_etem_factorized | 5 | 75202 | 81920 | 0.0500 ± 0.0088 | 0.0624 ± 0.0197 | 0.2564 ± 0.0824 | 0.0194 ± 0.0020 | 0.0445 ± 0.0088 | -0.0109 ± 0.0104 | reference (Stage 14 full model) |
| sw_etem_gk_sparse | 5 | 229378 | 81920 | 0.0679 ± 0.0164 | 0.0624 ± 0.0197 | 0.4930 ± 0.1525 | 0.0128 ± 0.0025 | 0.0612 ± 0.0191 | 0.0015 ± 0.0181 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `sw_etem_attractor2__vs__sw_etem_attractor3__raw_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__raw_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__raw_top1`: Δ=+0.0023 (95% CI ±0.0096), p_exact=0.6250 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__raw_top1`: Δ=+0.0050 (95% CI ±0.0212), p_exact=0.5625 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__raw_top1`: Δ=-0.0128 (95% CI ±0.0125), p_exact=0.1250 (n=5)
- `sw_etem_attractor2__vs__sw_etem_attractor3__covered_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__covered_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__covered_top1`: Δ=+0.0576 (95% CI ±0.0746), p_exact=0.1250 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__covered_top1`: Δ=+0.1916 (95% CI ±0.0779), p_exact=0.0625 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__covered_top1`: Δ=-0.0450 (95% CI ±0.1618), p_exact=0.6250 (n=5)
- `sw_etem_attractor2__vs__sw_etem_attractor3__chained_top1`: Δ=-0.0018 (95% CI ±0.0030), p_exact=0.2500 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__chained_top1`: Δ=+0.0042 (95% CI ±0.0062), p_exact=0.1875 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__chained_top1`: Δ=-0.0016 (95% CI ±0.0139), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__chained_top1`: Δ=+0.0000 (95% CI ±0.0116), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__chained_top1`: Δ=+0.0066 (95% CI ±0.0080), p_exact=0.1250 (n=5)
- `sw_etem_attractor2__vs__sw_etem_attractor3__acc`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__acc`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__acc`: Δ=+0.0012 (95% CI ±0.0068), p_exact=0.6250 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__acc`: Δ=+0.0032 (95% CI ±0.0179), p_exact=0.6875 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__acc`: Δ=-0.0135 (95% CI ±0.0165), p_exact=0.1250 (n=5)
- `sw_etem_attractor2__vs__sw_etem_attractor3__bwt`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__bwt`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__bwt`: Δ=-0.0021 (95% CI ±0.0137), p_exact=0.6875 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__bwt`: Δ=-0.0005 (95% CI ±0.0135), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__bwt`: Δ=-0.0130 (95% CI ±0.0226), p_exact=0.0625 (n=5)

## Stage 16 component ablations (WN18RR)

Headline key `200`; n_queries = 1627

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| reference_full | 5 | 229378 | 81920 | 0.0551 ± 0.0125 | 0.0624 ± 0.0197 | 0.4480 ± 0.0786 | 0.0152 ± 0.0031 | 0.0478 ± 0.0099 | -0.0114 ± 0.0045 | reference (Stage 14 full model) |
| budget_hebbian | 5 | 229378 | 81920 | 0.0300 ± 0.0038 | 0.0624 ± 0.0197 | 0.0394 ± 0.0561 | 0.0092 ± 0.0016 | 0.0237 ± 0.0030 | -0.0416 ± 0.0062 | mem=budget_hebbian; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=16 |
| cosine_top1 | 5 | 229378 | 81920 | 0.0535 ± 0.0068 | 0.0624 ± 0.0197 | 0.4726 ± 0.0632 | 0.0093 ± 0.0038 | 0.0472 ± 0.0055 | -0.0042 ± 0.0044 | mem=engram; read=gated; scale=True; alloc=competitive; retr=cosine_top1; rel=full/64; slots=256/topk=16 |
| fixed_blend_0.5 | 1 | 229378 | 81920 | 0.0375 ± 0.0000 | 0.0498 ± 0.0000 | 0.5679 ± 0.0000 | 0.0068 ± 0.0000 | 0.0350 ± 0.0000 | -0.0124 ± 0.0000 | mem=engram; read=constant; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=16 |
| hopfield_all_slots | 5 | 229378 | 81920 | 0.0572 ± 0.0146 | 0.0624 ± 0.0197 | 0.4714 ± 0.0707 | 0.0143 ± 0.0061 | 0.0502 ± 0.0111 | -0.0080 ± 0.0055 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=None |
| hopfield_fifo | 5 | 229378 | 81920 | 0.0953 ± 0.0160 | 0.0624 ± 0.0197 | 0.5614 ± 0.0854 | 0.0309 ± 0.0021 | 0.0944 ± 0.0197 | 0.0083 ± 0.0169 | mem=engram; read=gated; scale=True; alloc=fifo; retr=hopfield; rel=full/64; slots=256/topk=16 |
| no_gate_additive | 5 | 229378 | 81920 | 0.0329 ± 0.0071 | 0.0624 ± 0.0197 | 0.1003 ± 0.0575 | 0.0112 ± 0.0033 | 0.0261 ± 0.0059 | -0.0368 ± 0.0075 | mem=engram; read=fixed; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=16 |
| no_memory | 5 | 229378 | 0 | 0.0296 ± 0.0039 | 0.0624 ± 0.0197 | 0.0394 ± 0.0561 | 0.0087 ± 0.0014 | 0.0234 ± 0.0031 | -0.0409 ± 0.0046 | mem=none; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=16 |
| no_scale_match | 5 | 229378 | 81920 | 0.0450 ± 0.0026 | 0.0624 ± 0.0197 | 0.0533 ± 0.0485 | 0.0084 ± 0.0011 | 0.0344 ± 0.0018 | -0.0510 ± 0.0037 | mem=engram; read=gated; scale=False; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=16 |
| rank_128 | 1 | 109442 | 81920 | 0.0652 ± 0.0000 | 0.0498 ± 0.0000 | 0.2593 ± 0.0000 | 0.0344 ± 0.0000 | 0.0585 ± 0.0000 | 0.0059 ± 0.0000 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=factorized/128; slots=256/topk=16 |
| rank_16 | 1 | 49522 | 81920 | 0.0412 ± 0.0000 | 0.0498 ± 0.0000 | 0.2469 ± 0.0000 | 0.0154 ± 0.0000 | 0.0341 ± 0.0000 | -0.0044 ± 0.0000 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=factorized/16; slots=256/topk=16 |
| rank_32 | 1 | 58082 | 81920 | 0.0578 ± 0.0000 | 0.0498 ± 0.0000 | 0.2840 ± 0.0000 | 0.0252 ± 0.0000 | 0.0536 ± 0.0000 | 0.0107 ± 0.0000 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=factorized/32; slots=256/topk=16 |
| rank_8 | 1 | 45242 | 81920 | 0.0332 ± 0.0000 | 0.0498 ± 0.0000 | 0.3333 ± 0.0000 | 0.0135 ± 0.0000 | 0.0275 ± 0.0000 | -0.0100 ± 0.0000 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=factorized/8; slots=256/topk=16 |
| slots_128 | 1 | 229378 | 40960 | 0.0553 ± 0.0000 | 0.0498 ± 0.0000 | 0.5432 ± 0.0000 | 0.0104 ± 0.0000 | 0.0478 ± 0.0000 | -0.0343 ± 0.0000 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=128/topk=8 |
| slots_512 | 1 | 229378 | 163840 | 0.0363 ± 0.0000 | 0.0498 ± 0.0000 | 0.5802 ± 0.0000 | 0.0135 ± 0.0000 | 0.0363 ± 0.0000 | 0.0036 ± 0.0000 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=512/topk=32 |
| slots_64 | 1 | 229378 | 20480 | 0.0455 ± 0.0000 | 0.0498 ± 0.0000 | 0.3951 ± 0.0000 | 0.0104 ± 0.0000 | 0.0395 ± 0.0000 | -0.0336 ± 0.0000 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=64/topk=4 |

Paired exact permutation tests (same seeds):

- `reference_full__vs__budget_hebbian__raw_top1`: Δ=+0.0251 (95% CI ±0.0201), p_exact=0.1250 (n=5)
- `reference_full__vs__budget_hebbian__covered_top1`: Δ=+0.4085 (95% CI ±0.1294), p_exact=0.0625 (n=5)
- `reference_full__vs__budget_hebbian__chained_top1`: Δ=+0.0060 (95% CI ±0.0050), p_exact=0.0625 (n=5)
- `reference_full__vs__budget_hebbian__acc`: Δ=+0.0240 (95% CI ±0.0158), p_exact=0.0625 (n=5)
- `reference_full__vs__budget_hebbian__bwt`: Δ=+0.0301 (95% CI ±0.0113), p_exact=0.0625 (n=5)
- `reference_full__vs__cosine_top1__raw_top1`: Δ=+0.0016 (95% CI ±0.0137), p_exact=0.6875 (n=5)
- `reference_full__vs__cosine_top1__covered_top1`: Δ=-0.0247 (95% CI ±0.0326), p_exact=0.1250 (n=5)
- `reference_full__vs__cosine_top1__chained_top1`: Δ=+0.0059 (95% CI ±0.0030), p_exact=0.0625 (n=5)
- `reference_full__vs__cosine_top1__acc`: Δ=+0.0005 (95% CI ±0.0112), p_exact=0.7500 (n=5)
- `reference_full__vs__cosine_top1__bwt`: Δ=-0.0072 (95% CI ±0.0089), p_exact=0.1250 (n=5)
- `reference_full__vs__hopfield_all_slots__raw_top1`: Δ=-0.0021 (95% CI ±0.0090), p_exact=0.5625 (n=5)
- `reference_full__vs__hopfield_all_slots__covered_top1`: Δ=-0.0234 (95% CI ±0.0260), p_exact=0.0625 (n=5)
- `reference_full__vs__hopfield_all_slots__chained_top1`: Δ=+0.0010 (95% CI ±0.0056), p_exact=0.6875 (n=5)
- `reference_full__vs__hopfield_all_slots__acc`: Δ=-0.0025 (95% CI ±0.0066), p_exact=0.4375 (n=5)
- `reference_full__vs__hopfield_all_slots__bwt`: Δ=-0.0034 (95% CI ±0.0046), p_exact=0.1875 (n=5)
- `reference_full__vs__hopfield_fifo__raw_top1`: Δ=-0.0402 (95% CI ±0.0221), p_exact=0.0625 (n=5)
- `reference_full__vs__hopfield_fifo__covered_top1`: Δ=-0.1135 (95% CI ±0.1340), p_exact=0.1250 (n=5)
- `reference_full__vs__hopfield_fifo__chained_top1`: Δ=-0.0156 (95% CI ±0.0045), p_exact=0.0625 (n=5)
- `reference_full__vs__hopfield_fifo__acc`: Δ=-0.0467 (95% CI ±0.0264), p_exact=0.0625 (n=5)
- `reference_full__vs__hopfield_fifo__bwt`: Δ=-0.0197 (95% CI ±0.0211), p_exact=0.0625 (n=5)
- `reference_full__vs__no_gate_additive__raw_top1`: Δ=+0.0221 (95% CI ±0.0235), p_exact=0.1250 (n=5)
- `reference_full__vs__no_gate_additive__covered_top1`: Δ=+0.3476 (95% CI ±0.0745), p_exact=0.0625 (n=5)
- `reference_full__vs__no_gate_additive__chained_top1`: Δ=+0.0041 (95% CI ±0.0048), p_exact=0.1875 (n=5)
- `reference_full__vs__no_gate_additive__acc`: Δ=+0.0217 (95% CI ±0.0187), p_exact=0.1250 (n=5)
- `reference_full__vs__no_gate_additive__bwt`: Δ=+0.0254 (95% CI ±0.0104), p_exact=0.0625 (n=5)
- `reference_full__vs__no_memory__raw_top1`: Δ=+0.0254 (95% CI ±0.0202), p_exact=0.1250 (n=5)
- `reference_full__vs__no_memory__covered_top1`: Δ=+0.4085 (95% CI ±0.1294), p_exact=0.0625 (n=5)
- `reference_full__vs__no_memory__chained_top1`: Δ=+0.0065 (95% CI ±0.0051), p_exact=0.0625 (n=5)
- `reference_full__vs__no_memory__acc`: Δ=+0.0244 (95% CI ±0.0158), p_exact=0.0625 (n=5)
- `reference_full__vs__no_memory__bwt`: Δ=+0.0294 (95% CI ±0.0104), p_exact=0.0625 (n=5)
- `reference_full__vs__no_scale_match__raw_top1`: Δ=+0.0101 (95% CI ±0.0159), p_exact=0.1875 (n=5)
- `reference_full__vs__no_scale_match__covered_top1`: Δ=+0.3946 (95% CI ±0.1212), p_exact=0.0625 (n=5)
- `reference_full__vs__no_scale_match__chained_top1`: Δ=+0.0069 (95% CI ±0.0050), p_exact=0.0625 (n=5)
- `reference_full__vs__no_scale_match__acc`: Δ=+0.0134 (95% CI ±0.0124), p_exact=0.1250 (n=5)
- `reference_full__vs__no_scale_match__bwt`: Δ=+0.0395 (95% CI ±0.0078), p_exact=0.0625 (n=5)

## Stage 17 calibration (pooled over seeds)

| Bench / Arm | Seeds | Queries/seed | Coverage | Raw acc | Acc\|cov | AUROC cov | AUROC hit | ECE alpha | Brier | Corr(alpha, hit) | AURC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stage13_wn18rr / sw_etem | 3 | 1627 | 0.0533 ± 0.0050 | 0.0611 ± 0.0108 | 0.4687 ± 0.0749 | 0.8251 ± 0.0155 | 0.6253 ± 0.0781 | 0.2735 ± 0.0288 | 0.1895 ± 0.0196 | 0.0978 ± 0.0318 | 0.8996 ± 0.0069 |
| stage13_wn18rr / engram_tem | 3 | 1627 | 0.0533 ± 0.0050 | 0.0527 ± 0.0082 | 0.4119 ± 0.1172 | 0.8057 ± 0.0232 | 0.6437 ± 0.0427 | 0.2951 ± 0.0134 | 0.1677 ± 0.0147 | 0.1304 ± 0.0251 | 0.9012 ± 0.0109 |
| stage13_wn18rr / gru | 3 | 1627 | 0.0533 ± 0.0050 | 0.0338 ± 0.0027 | 0.0314 ± 0.0156 | — | — | — | — | — | — |
| stage13_wn18rr / gru_ewc | 3 | 1627 | 0.0533 ± 0.0050 | 0.0244 ± 0.0052 | 0.0163 ± 0.0141 | — | — | — | — | — | — |
| stage13_wn18rr / transformer | 3 | 1627 | 0.0533 ± 0.0050 | 0.0457 ± 0.0121 | 0.0121 ± 0.0120 | — | — | — | — | — | — |
| stage13_wn18rr / transformer_replay | 3 | 1627 | 0.0533 ± 0.0050 | 0.0680 ± 0.0196 | 0.0303 ± 0.0159 | — | — | — | — | — | — |
| stage13_wn18rr / hopfield_transformer | 3 | 1627 | 0.0533 ± 0.0050 | 0.0238 ± 0.0009 | 0.0477 ± 0.0266 | 0.7939 ± 0.0054 | 0.6926 ± 0.0433 | 0.0689 ± 0.0088 | 0.0295 ± 0.0023 | 0.0899 ± 0.0629 | 0.9432 ± 0.0042 |
| stage14_wn18rr / sw_etem_base | 3 | 1627 | 0.0533 ± 0.0050 | 0.0508 ± 0.0150 | 0.4735 ± 0.0973 | 0.8263 ± 0.0157 | 0.6678 ± 0.0935 | 0.2908 ± 0.0465 | 0.1903 ± 0.0252 | 0.1405 ± 0.0690 | 0.9074 ± 0.0175 |
| stage14_wn18rr / sw_etem_attractor2 | 3 | 1627 | 0.0533 ± 0.0050 | 0.0508 ± 0.0150 | 0.4735 ± 0.0973 | 0.8263 ± 0.0157 | 0.6678 ± 0.0935 | 0.2908 ± 0.0465 | 0.1903 ± 0.0252 | 0.1405 ± 0.0690 | 0.9074 ± 0.0175 |
| stage14_wn18rr / sw_etem_attractor3 | 3 | 1627 | 0.0533 ± 0.0050 | 0.0508 ± 0.0150 | 0.4735 ± 0.0973 | 0.8263 ± 0.0157 | 0.6678 ± 0.0935 | 0.2908 ± 0.0465 | 0.1903 ± 0.0252 | 0.1405 ± 0.0690 | 0.9074 ± 0.0175 |
| stage14_wn18rr / sw_etem_factorized | 3 | 1627 | 0.0533 ± 0.0050 | 0.0529 ± 0.0081 | 0.2415 ± 0.0976 | 0.7504 ± 0.0456 | 0.5084 ± 0.0792 | 0.2628 ± 0.0296 | 0.1729 ± 0.0303 | 0.0081 ± 0.0264 | 0.9253 ± 0.0141 |
| stage14_wn18rr / sw_etem_gk_sparse | 3 | 1627 | 0.0533 ± 0.0050 | 0.0664 ± 0.0154 | 0.4541 ± 0.1341 | 0.8495 ± 0.0175 | 0.5746 ± 0.0841 | 0.2308 ± 0.0373 | 0.1858 ± 0.0139 | 0.0783 ± 0.0638 | 0.8929 ± 0.0123 |
| stage14_wn18rr / sw_etem_combined | 3 | 1627 | 0.0533 ± 0.0050 | 0.0498 ± 0.0099 | 0.3923 ± 0.0293 | 0.8029 ± 0.0230 | 0.6149 ± 0.0235 | 0.2618 ± 0.0153 | 0.1747 ± 0.0151 | 0.0912 ± 0.0026 | 0.9108 ± 0.0127 |
| stage10_wn18rr / vanilla_tem | 5 | 1627 | 0.0624 ± 0.0197 | 0.0323 ± 0.0037 | 0.0495 ± 0.0550 | 0.5446 ± 0.0401 | 0.4993 ± 0.1517 | 0.1891 ± 0.0126 | 0.0718 ± 0.0045 | 0.0002 ± 0.0870 | 0.9490 ± 0.0132 |
| stage10_wn18rr / sw_tem | 5 | 1627 | 0.0624 ± 0.0197 | 0.0309 ± 0.0024 | 0.0623 ± 0.0441 | 0.5744 ± 0.0588 | 0.4971 ± 0.0891 | 0.2035 ± 0.0101 | 0.0791 ± 0.0068 | 0.0023 ± 0.0533 | 0.9494 ± 0.0100 |
| stage10_wn18rr / engram_tem | 5 | 1627 | 0.0624 ± 0.0197 | 0.0572 ± 0.0086 | 0.4117 ± 0.0886 | 0.7490 ± 0.1299 | 0.6165 ± 0.0501 | 0.2892 ± 0.0162 | 0.1690 ± 0.0129 | 0.1155 ± 0.0271 | 0.8987 ± 0.0085 |
| stage10_wn18rr / sw_etem | 5 | 1627 | 0.0624 ± 0.0197 | 0.0597 ± 0.0079 | 0.4444 ± 0.0625 | 0.7748 ± 0.1190 | 0.6285 ± 0.0569 | 0.2769 ± 0.0227 | 0.1938 ± 0.0150 | 0.0918 ± 0.0278 | 0.9014 ± 0.0061 |
| stage10_wn18rr / random_sparse_etem | 5 | 1627 | 0.0624 ± 0.0197 | 0.0573 ± 0.0135 | 0.4416 ± 0.0889 | 0.7763 ± 0.0978 | 0.6515 ± 0.0453 | 0.2819 ± 0.0236 | 0.1932 ± 0.0162 | 0.1004 ± 0.0343 | 0.9029 ± 0.0119 |

### Stage 17 path length (guided vs chained)

| Bench / Arm | Depth | Queries/seed | Coverage | Guided raw | Guided\|cov | Chained |
|---|---|---|---|---|---|---|
| stage13_wn18rr / sw_etem | 2 | 179 | 0.0615 ± 0.0194 | 0.0447 ± 0.0056 | 0.5275 ± 0.0939 | — |
| stage13_wn18rr / sw_etem | 3 | 835 | 0.0527 ± 0.0032 | 0.0427 ± 0.0166 | 0.4903 ± 0.1233 | — |
| stage13_wn18rr / sw_etem | 4 | 295 | 0.0508 ± 0.0034 | 0.0328 ± 0.0119 | 0.3579 ± 0.1083 | — |
| stage13_wn18rr / sw_etem | 5+ | 318 | 0.0524 ± 0.0155 | 0.1447 ± 0.0083 | 0.4730 ± 0.0727 | — |
| stage13_wn18rr / engram_tem | 2 | 179 | 0.0615 ± 0.0194 | 0.0428 ± 0.0226 | 0.5055 ± 0.1903 | — |
| stage13_wn18rr / engram_tem | 3 | 835 | 0.0527 ± 0.0032 | 0.0471 ± 0.0093 | 0.3838 ± 0.0829 | — |
| stage13_wn18rr / engram_tem | 4 | 295 | 0.0508 ± 0.0034 | 0.0215 ± 0.0137 | 0.2865 ± 0.1650 | — |
| stage13_wn18rr / engram_tem | 5+ | 318 | 0.0524 ± 0.0155 | 0.1017 ± 0.0096 | 0.5341 ± 0.1891 | — |
| stage13_wn18rr / gru | 2 | 179 | 0.0615 ± 0.0194 | 0.0056 ± 0.0097 | 0.0000 ± 0.0000 | — |
| stage13_wn18rr / gru | 3 | 835 | 0.0527 ± 0.0032 | 0.0224 ± 0.0077 | 0.0543 ± 0.0376 | — |
| stage13_wn18rr / gru | 4 | 295 | 0.0508 ± 0.0034 | 0.0294 ± 0.0020 | 0.0208 ± 0.0361 | — |
| stage13_wn18rr / gru | 5+ | 318 | 0.0524 ± 0.0155 | 0.0839 ± 0.0119 | 0.0000 ± 0.0000 | — |
| stage13_wn18rr / gru_ewc | 2 | 179 | 0.0615 ± 0.0194 | 0.0074 ± 0.0085 | 0.0000 ± 0.0000 | — |
| stage13_wn18rr / gru_ewc | 3 | 835 | 0.0527 ± 0.0032 | 0.0311 ± 0.0098 | 0.0314 ± 0.0272 | — |
| stage13_wn18rr / gru_ewc | 4 | 295 | 0.0508 ± 0.0034 | 0.0102 ± 0.0034 | 0.0000 ± 0.0000 | — |
| stage13_wn18rr / gru_ewc | 5+ | 318 | 0.0524 ± 0.0155 | 0.0294 ± 0.0238 | 0.0000 ± 0.0000 | — |
| stage13_wn18rr / transformer | 2 | 179 | 0.0615 ± 0.0194 | 0.0074 ± 0.0032 | 0.0000 ± 0.0000 | — |
| stage13_wn18rr / transformer | 3 | 835 | 0.0527 ± 0.0032 | 0.0443 ± 0.0240 | 0.0234 ± 0.0233 | — |
| stage13_wn18rr / transformer | 4 | 295 | 0.0508 ± 0.0034 | 0.0441 ± 0.0059 | 0.0000 ± 0.0000 | — |
| stage13_wn18rr / transformer | 5+ | 318 | 0.0524 ± 0.0155 | 0.0723 ± 0.0031 | 0.0000 ± 0.0000 | — |
| stage13_wn18rr / transformer_replay | 2 | 179 | 0.0615 ± 0.0194 | 0.0223 ± 0.0056 | 0.0256 ± 0.0444 | — |
| stage13_wn18rr / transformer_replay | 3 | 835 | 0.0527 ± 0.0032 | 0.0635 ± 0.0217 | 0.0528 ± 0.0259 | — |
| stage13_wn18rr / transformer_replay | 4 | 295 | 0.0508 ± 0.0034 | 0.0667 ± 0.0204 | 0.0000 ± 0.0000 | — |
| stage13_wn18rr / transformer_replay | 5+ | 318 | 0.0524 ± 0.0155 | 0.1069 ± 0.0272 | 0.0000 ± 0.0000 | — |
| stage13_wn18rr / hopfield_transformer | 2 | 179 | 0.0615 ± 0.0194 | 0.0112 ± 0.0097 | 0.0256 ± 0.0444 | — |
| stage13_wn18rr / hopfield_transformer | 3 | 835 | 0.0527 ± 0.0032 | 0.0124 ± 0.0025 | 0.0612 ± 0.0162 | — |
| stage13_wn18rr / hopfield_transformer | 4 | 295 | 0.0508 ± 0.0034 | 0.0136 ± 0.0122 | 0.0222 ± 0.0385 | — |
| stage13_wn18rr / hopfield_transformer | 5+ | 318 | 0.0524 ± 0.0155 | 0.0702 ± 0.0079 | 0.0478 ± 0.0456 | — |
| stage14_wn18rr / sw_etem_base | 2 | 179 | 0.0615 ± 0.0194 | 0.0391 ± 0.0201 | 0.4799 ± 0.1725 | 0.0112 ± 0.0000 |
| stage14_wn18rr / sw_etem_base | 3 | 835 | 0.0527 ± 0.0032 | 0.0407 ± 0.0158 | 0.4849 ± 0.1252 | 0.0216 ± 0.0060 |
| stage14_wn18rr / sw_etem_base | 4 | 295 | 0.0508 ± 0.0034 | 0.0441 ± 0.0059 | 0.4292 ± 0.2152 | 0.0056 ± 0.0039 |
| stage14_wn18rr / sw_etem_base | 5+ | 318 | 0.0524 ± 0.0155 | 0.0901 ± 0.0667 | 0.4577 ± 0.0908 | 0.0084 ± 0.0065 |
| stage14_wn18rr / sw_etem_attractor2 | 2 | 179 | 0.0615 ± 0.0194 | 0.0391 ± 0.0201 | 0.4799 ± 0.1725 | 0.0168 ± 0.0000 |
| stage14_wn18rr / sw_etem_attractor2 | 3 | 835 | 0.0527 ± 0.0032 | 0.0407 ± 0.0158 | 0.4849 ± 0.1252 | 0.0236 ± 0.0144 |
| stage14_wn18rr / sw_etem_attractor2 | 4 | 295 | 0.0508 ± 0.0034 | 0.0441 ± 0.0059 | 0.4292 ± 0.2152 | 0.0136 ± 0.0068 |
| stage14_wn18rr / sw_etem_attractor2 | 5+ | 318 | 0.0524 ± 0.0155 | 0.0901 ± 0.0667 | 0.4577 ± 0.0908 | 0.0042 ± 0.0036 |
| stage14_wn18rr / sw_etem_attractor3 | 2 | 179 | 0.0615 ± 0.0194 | 0.0391 ± 0.0201 | 0.4799 ± 0.1725 | 0.0168 ± 0.0000 |
| stage14_wn18rr / sw_etem_attractor3 | 3 | 835 | 0.0527 ± 0.0032 | 0.0407 ± 0.0158 | 0.4849 ± 0.1252 | 0.0267 ± 0.0159 |
| stage14_wn18rr / sw_etem_attractor3 | 4 | 295 | 0.0508 ± 0.0034 | 0.0441 ± 0.0059 | 0.4292 ± 0.2152 | 0.0136 ± 0.0090 |
| stage14_wn18rr / sw_etem_attractor3 | 5+ | 318 | 0.0524 ± 0.0155 | 0.0901 ± 0.0667 | 0.4577 ± 0.0908 | 0.0063 ± 0.0054 |
| stage14_wn18rr / sw_etem_factorized | 2 | 179 | 0.0615 ± 0.0194 | 0.0354 ± 0.0116 | 0.4286 ± 0.1296 | 0.0168 ± 0.0056 |
| stage14_wn18rr / sw_etem_factorized | 3 | 835 | 0.0527 ± 0.0032 | 0.0539 ± 0.0153 | 0.2036 ± 0.1169 | 0.0248 ± 0.0061 |
| stage14_wn18rr / sw_etem_factorized | 4 | 295 | 0.0508 ± 0.0034 | 0.0237 ± 0.0090 | 0.1782 ± 0.0772 | 0.0124 ± 0.0020 |
| stage14_wn18rr / sw_etem_factorized | 5+ | 318 | 0.0524 ± 0.0155 | 0.0870 ± 0.0127 | 0.2611 ± 0.0459 | 0.0126 ± 0.0031 |
| stage14_wn18rr / sw_etem_gk_sparse | 2 | 179 | 0.0615 ± 0.0194 | 0.0410 ± 0.0212 | 0.4799 ± 0.1725 | 0.0074 ± 0.0085 |
| stage14_wn18rr / sw_etem_gk_sparse | 3 | 835 | 0.0527 ± 0.0032 | 0.0611 ± 0.0075 | 0.4534 ± 0.2159 | 0.0168 ± 0.0041 |
| stage14_wn18rr / sw_etem_gk_sparse | 4 | 295 | 0.0508 ± 0.0034 | 0.0441 ± 0.0059 | 0.4040 ± 0.1433 | 0.0068 ± 0.0068 |
| stage14_wn18rr / sw_etem_gk_sparse | 5+ | 318 | 0.0524 ± 0.0155 | 0.1153 ± 0.0783 | 0.4594 ± 0.0126 | 0.0031 ± 0.0054 |
| stage14_wn18rr / sw_etem_combined | 2 | 179 | 0.0615 ± 0.0194 | 0.0410 ± 0.0161 | 0.5018 ± 0.0634 | 0.0149 ± 0.0116 |
| stage14_wn18rr / sw_etem_combined | 3 | 835 | 0.0527 ± 0.0032 | 0.0491 ± 0.0217 | 0.3849 ± 0.0360 | 0.0307 ± 0.0090 |
| stage14_wn18rr / sw_etem_combined | 4 | 295 | 0.0508 ± 0.0034 | 0.0328 ± 0.0153 | 0.3593 ± 0.1729 | 0.0136 ± 0.0117 |
| stage14_wn18rr / sw_etem_combined | 5+ | 318 | 0.0524 ± 0.0155 | 0.0723 ± 0.0319 | 0.3598 ± 0.0422 | 0.0126 ± 0.0113 |
| stage10_wn18rr / vanilla_tem | 2 | 179 | 0.0715 ± 0.0195 | 0.0101 ± 0.0025 | 0.0412 ± 0.0380 | — |
| stage10_wn18rr / vanilla_tem | 3 | 835 | 0.0623 ± 0.0202 | 0.0220 ± 0.0050 | 0.0288 ± 0.0257 | — |
| stage10_wn18rr / vanilla_tem | 4 | 295 | 0.0603 ± 0.0134 | 0.0319 ± 0.0078 | 0.0143 ± 0.0319 | — |
| stage10_wn18rr / vanilla_tem | 5+ | 318 | 0.0597 ± 0.0355 | 0.0723 ± 0.0132 | 0.1135 ± 0.2538 | — |
| stage10_wn18rr / sw_tem | 2 | 179 | 0.0715 ± 0.0195 | 0.0089 ± 0.0050 | 0.0000 ± 0.0000 | — |
| stage10_wn18rr / sw_tem | 3 | 835 | 0.0623 ± 0.0202 | 0.0189 ± 0.0071 | 0.0519 ± 0.0339 | — |
| stage10_wn18rr / sw_tem | 4 | 295 | 0.0603 ± 0.0134 | 0.0407 ± 0.0054 | 0.0238 ± 0.0337 | — |
| stage10_wn18rr / sw_tem | 5+ | 318 | 0.0597 ± 0.0355 | 0.0654 ± 0.0282 | 0.1490 ± 0.2395 | — |
| stage10_wn18rr / engram_tem | 2 | 179 | 0.0715 ± 0.0195 | 0.0458 ± 0.0165 | 0.4983 ± 0.1566 | — |
| stage10_wn18rr / engram_tem | 3 | 835 | 0.0623 ± 0.0202 | 0.0455 ± 0.0077 | 0.3421 ± 0.1248 | — |
| stage10_wn18rr / engram_tem | 4 | 295 | 0.0603 ± 0.0134 | 0.0298 ± 0.0172 | 0.3280 ± 0.1433 | — |
| stage10_wn18rr / engram_tem | 5+ | 318 | 0.0597 ± 0.0355 | 0.1195 ± 0.0265 | 0.5738 ± 0.2329 | — |
| stage10_wn18rr / sw_etem | 2 | 179 | 0.0715 ± 0.0195 | 0.0480 ± 0.0064 | 0.5357 ± 0.0681 | — |
| stage10_wn18rr / sw_etem | 3 | 835 | 0.0623 ± 0.0202 | 0.0378 ± 0.0137 | 0.4042 ± 0.1682 | — |
| stage10_wn18rr / sw_etem | 4 | 295 | 0.0603 ± 0.0134 | 0.0380 ± 0.0125 | 0.3779 ± 0.0835 | — |
| stage10_wn18rr / sw_etem | 5+ | 318 | 0.0597 ± 0.0355 | 0.1440 ± 0.0098 | 0.5318 ± 0.1978 | — |
| stage10_wn18rr / random_sparse_etem | 2 | 179 | 0.0715 ± 0.0195 | 0.0469 ± 0.0116 | 0.4946 ± 0.1242 | — |
| stage10_wn18rr / random_sparse_etem | 3 | 835 | 0.0623 ± 0.0202 | 0.0388 ± 0.0132 | 0.3928 ± 0.1776 | — |
| stage10_wn18rr / random_sparse_etem | 4 | 295 | 0.0603 ± 0.0134 | 0.0414 ± 0.0111 | 0.4037 ± 0.0848 | — |
| stage10_wn18rr / random_sparse_etem | 5+ | 318 | 0.0597 ± 0.0355 | 0.1264 ± 0.0343 | 0.5418 ± 0.1906 | — |

## Stage 18 standard KGE baselines (filtered MRR / Hits@k)

Single-seed reference baselines trained on the same KG train split; protocol differs from the continual episodic retrieval evaluation and is reported separately.

| Dataset | Model | Seeds | Queries | Params | Emb MB | MRR | Hits@1 | Hits@3 | Hits@10 | Train s | Eval s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fb15k237 | complex | 1 | 40932 | 2955600 | 11.27 | 0.1958 ± 0.0000 | 0.1068 ± 0.0000 | 0.2199 ± 0.0000 | 0.3831 ± 0.0000 | 62.6 | 70.1 |
| fb15k237 | rotate | 1 | 40932 | 2931900 | 11.18 | 0.1616 ± 0.0000 | 0.0985 ± 0.0000 | 0.1711 ± 0.0000 | 0.2879 ± 0.0000 | 68.4 | 76.1 |
| fb15k237 | transe | 1 | 40932 | 1477800 | 5.64 | 0.1609 ± 0.0000 | 0.1001 ± 0.0000 | 0.1711 ± 0.0000 | 0.2781 ± 0.0000 | 32.0 | 71.6 |
| wn18rr | complex | 1 | 6268 | 8190800 | 31.25 | 0.3892 ± 0.0000 | 0.3754 ± 0.0000 | 0.3936 ± 0.0000 | 0.4161 ± 0.0000 | 69.5 | 1.0 |
| wn18rr | rotate | 1 | 6268 | 8189700 | 31.24 | 0.3916 ± 0.0000 | 0.3280 ± 0.0000 | 0.4279 ± 0.0000 | 0.5078 ± 0.0000 | 79.1 | 3.0 |
| wn18rr | transe | 1 | 6268 | 4095400 | 15.62 | 0.1705 ± 0.0000 | 0.0359 ± 0.0000 | 0.2549 ± 0.0000 | 0.4159 ± 0.0000 | 33.3 | 1.0 |

## Stage 19 measured efficiency

Device: `NVIDIA GeForce RTX 4050 Laptop GPU`; seed 42; single-step query latency and actual implementation storage/FLOPs.

| Model | Kind | Stored MB | Mem MB | Params | Active params | Impl FLOPs/step | Active analytic FLOPs/step | Query ms | Steps/s | Retrieval us | Update us | Train s/epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sw_etem | TEMCore | 0.940 | 0.315 | 98,306 | 40,962 | 264,967 | 81,920 | 0.418 | 2391.2 | 57.4 | 295.6 | 0.328 |
| random_sparse_etem | TEMCore | 0.940 | 0.315 | 98,306 | 41,018 | 264,967 | 82,032 | 0.416 | 2402.0 | 57.3 | 296.3 | 0.321 |
| dense_engram_tem | TEMCore | 0.940 | 0.315 | 98,306 | 98,306 | 264,967 | 196,608 | 0.415 | 2410.9 | 73.7 | 302.1 | 0.330 |
| dense_vanilla_tem | TEMCore | 0.688 | 0.062 | 98,306 | 98,306 | 295,879 | 196,608 | 0.295 | 3388.6 | 70.7 | 51.5 | 0.340 |
| gru | GRUBaseline | 0.127 | 0.000 | 33,280 | 33,280 | 16,384 | — | 0.074 | 13595.5 | — | — | — |
| transformer | TransformerBaseline | 0.412 | 0.000 | 108,032 | 108,032 | 16,384 | — | 0.011 | 90050.0 | — | — | — |
| hopfield_transformer | HopfieldTransformer | 4.962 | 0.315 | 1,218,370 | 1,218,370 | 68,103 | 196,608 | 0.970 | 1030.5 | — | — | 1.278 |
| rel_full | TEMCore | 6.690 | 0.315 | 1,605,634 | 229,378 | 264,967 | 81,920 | 0.424 | 2358.8 | 57.4 | 297.4 | 0.336 |
| rel_factorized_r8 | TEMCore | 0.956 | 0.315 | 102,586 | 45,242 | 1,315,591 | 81,920 | 0.432 | 2316.8 | 57.5 | 296.2 | 0.333 |
| rel_factorized_r16 | TEMCore | 0.972 | 0.315 | 106,866 | 49,522 | 2,366,215 | 81,920 | 0.441 | 2265.7 | 57.8 | 296.2 | 0.330 |
| rel_factorized_r32 | TEMCore | 1.005 | 0.315 | 115,426 | 58,082 | 4,467,463 | 81,920 | 0.436 | 2295.9 | 57.6 | 298.7 | 0.328 |
| rel_factorized_r64 | TEMCore | 1.070 | 0.315 | 132,546 | 75,202 | 8,669,959 | 81,920 | 0.444 | 2254.0 | 58.1 | 297.6 | 0.332 |
| rel_factorized_r128 | TEMCore | 1.201 | 0.315 | 166,786 | 109,442 | 17,074,951 | 81,920 | 0.441 | 2266.0 | 58.1 | 297.9 | 0.333 |
| rel_factorized_r64_random | TEMCore | 1.070 | 0.315 | 132,546 | 75,258 | 8,669,959 | 82,032 | 0.445 | 2248.1 | 59.7 | 306.8 | 0.335 |
| cap_slots_64 | TEMCore | 0.704 | 0.079 | 98,306 | 40,962 | 264,967 | 81,920 | 0.413 | 2421.1 | 57.3 | 296.7 | 0.326 |
| cap_slots_128 | TEMCore | 0.782 | 0.157 | 98,306 | 40,962 | 264,967 | 81,920 | 0.422 | 2371.1 | 59.5 | 319.6 | 0.336 |
| cap_slots_256 | TEMCore | 0.940 | 0.315 | 98,306 | 40,962 | 264,967 | 81,920 | 0.418 | 2393.3 | 57.5 | 297.3 | 0.326 |
| cap_slots_512 | TEMCore | 1.254 | 0.629 | 98,306 | 40,962 | 264,967 | 81,920 | 0.413 | 2424.2 | 58.0 | 299.7 | 0.338 |
| cap_slots_1024 | TEMCore | 1.884 | 1.259 | 98,306 | 40,962 | 264,967 | 81,920 | 0.411 | 2432.6 | 58.1 | 301.6 | 0.341 |

Note: the current dense PyTorch implementation stores `W_a` as a dense masked tensor and materialises the factorized `W_r` per step, so active parameters and analytic active-arithmetic FLOPs are capacity/lower-bound metrics rather than achieved costs; stored MB and implemented FLOPs/latency are actual costs. `Impl FLOPs` counts matrix products and elementwise arithmetic observed on the forward pass (multiply-add = 2 FLOPs).

## Seed coverage by stage

| Stage | Seeds available |
|---|---|
| stage10_wn18rr | 42, 43, 44, 45, 46 |
| stage11_complex_grid | 42, 43, 44, 45, 46 |
| stage12a_royal_pedigrees | 42, 43, 44, 45, 46 |
| stage12b_fb15k237 | 42, 43, 44, 45, 46 |
| stage13_continual_baselines | 42, 43, 44, 45, 46 |
| stage14_tem_variations | 42, 43, 44, 45, 46 |
| stage16_component_ablations | 42, 43, 44, 45, 46 |
