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
| random_sparse_etem | 5 | 14410 | 22528 | 0.1855 ± 0.0275 | 0.2112 ± 0.0763 | 0.3000 ± 0.4150 | — | 0.0849 ± 0.0195 | -0.0133 ± 0.0112 | reference (Stage 14 full model) |
| sw_etem | 5 | 14338 | 22528 | 0.1855 ± 0.0275 | 0.2112 ± 0.0763 | 0.3000 ± 0.4150 | — | 0.0883 ± 0.0138 | -0.0017 ± 0.0169 | reference (Stage 14 full model) |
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
- `engram_tem__vs__random_sparse_etem__acc`: Δ=+0.0160 (95% CI ±0.0177), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__acc`: Δ=+0.0126 (95% CI ±0.0135), p_exact=0.1250 (n=5)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.0587 (95% CI ±0.0164), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__acc`: Δ=+0.0634 (95% CI ±0.0181), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__bwt`: Δ=+0.0096 (95% CI ±0.0214), p_exact=0.3125 (n=5)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0331 (95% CI ±0.0289), p_exact=0.1250 (n=5)
- `engram_tem__vs__random_sparse_etem__bwt`: Δ=+0.0201 (95% CI ±0.0309), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__bwt`: Δ=+0.0085 (95% CI ±0.0393), p_exact=0.5000 (n=5)
- `engram_tem__vs__transformer_replay__bwt`: Δ=+0.0071 (95% CI ±0.0261), p_exact=0.5625 (n=5)
- `engram_tem__vs__vanilla_tem__bwt`: Δ=+0.0097 (95% CI ±0.0216), p_exact=0.2500 (n=5)

## Stage 11 complex grid — doorway revealed

Headline key `100|doorway|revealed`; n_queries = 64

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 5 | 28674 | 22528 | 0.0719 ± 0.0559 | 0.1437 ± 0.0557 | 0.4593 ± 0.2253 | — | 0.1009 ± 0.0150 | 0.0068 ± 0.0176 | reference (Stage 14 full model) |
| gru_ewc | 5 | 31216 | 0 | 0.0094 ± 0.0086 | 0.1437 ± 0.0557 | 0.0333 ± 0.0745 | — | 0.0407 ± 0.0044 | -0.0028 ± 0.0063 | reference (Stage 14 full model) |
| hopfield_transformer | 5 | 342962 | 22528 | 0.0500 ± 0.0204 | 0.1437 ± 0.0557 | 0.3205 ± 0.0566 | — | 0.0786 ± 0.0130 | -0.0263 ± 0.0157 | reference (Stage 14 full model) |
| random_sparse_etem | 5 | 14410 | 22528 | 0.0437 ± 0.0356 | 0.1437 ± 0.0557 | 0.2857 ± 0.2027 | — | 0.0849 ± 0.0195 | -0.0133 ± 0.0112 | reference (Stage 14 full model) |
| sw_etem | 5 | 14338 | 22528 | 0.0469 ± 0.0428 | 0.1437 ± 0.0557 | 0.2924 ± 0.2011 | — | 0.0883 ± 0.0138 | -0.0017 ± 0.0169 | reference (Stage 14 full model) |
| transformer_replay | 5 | 105968 | 22528 | 0.0125 ± 0.0131 | 0.1437 ± 0.0557 | 0.0467 ± 0.0730 | — | 0.0422 ± 0.0051 | -0.0003 ± 0.0095 | reference (Stage 14 full model) |
| vanilla_tem | 5 | 28674 | 6144 | 0.0000 ± 0.0000 | 0.1437 ± 0.0557 | 0.0000 ± 0.0000 | — | 0.0375 ± 0.0034 | -0.0028 ± 0.0026 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=+0.0625 (95% CI ±0.0643), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=+0.0219 (95% CI ±0.0506), p_exact=0.5000 (n=5)
- `engram_tem__vs__random_sparse_etem__raw_top1`: Δ=+0.0281 (95% CI ±0.0347), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=+0.0250 (95% CI ±0.0173), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=+0.0594 (95% CI ±0.0691), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__raw_top1`: Δ=+0.0719 (95% CI ±0.0694), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__covered_top1`: Δ=+0.4260 (95% CI ±0.3209), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__covered_top1`: Δ=+0.1388 (95% CI ±0.2420), p_exact=0.2500 (n=5)
- `engram_tem__vs__random_sparse_etem__covered_top1`: Δ=+0.1736 (95% CI ±0.1149), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__covered_top1`: Δ=+0.1669 (95% CI ±0.0418), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer_replay__covered_top1`: Δ=+0.4126 (95% CI ±0.3032), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__covered_top1`: Δ=+0.4593 (95% CI ±0.2797), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.0602 (95% CI ±0.0215), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=+0.0223 (95% CI ±0.0211), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__acc`: Δ=+0.0160 (95% CI ±0.0177), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__acc`: Δ=+0.0126 (95% CI ±0.0135), p_exact=0.1250 (n=5)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.0587 (95% CI ±0.0164), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__acc`: Δ=+0.0634 (95% CI ±0.0181), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__bwt`: Δ=+0.0096 (95% CI ±0.0214), p_exact=0.3125 (n=5)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0331 (95% CI ±0.0289), p_exact=0.1250 (n=5)
- `engram_tem__vs__random_sparse_etem__bwt`: Δ=+0.0201 (95% CI ±0.0309), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__bwt`: Δ=+0.0085 (95% CI ±0.0393), p_exact=0.5000 (n=5)
- `engram_tem__vs__transformer_replay__bwt`: Δ=+0.0071 (95% CI ±0.0261), p_exact=0.5625 (n=5)
- `engram_tem__vs__vanilla_tem__bwt`: Δ=+0.0097 (95% CI ±0.0216), p_exact=0.2500 (n=5)

## Stage 11 complex grid — doorway strict

Headline key `100|doorway|strict`; n_queries = 64

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 5 | 28674 | 22528 | 0.0031 ± 0.0070 | 0.0000 ± 0.0000 | — | — | 0.1009 ± 0.0150 | 0.0068 ± 0.0176 | reference (Stage 14 full model) |
| gru_ewc | 5 | 31216 | 0 | 0.0031 ± 0.0070 | 0.0000 ± 0.0000 | — | — | 0.0407 ± 0.0044 | -0.0028 ± 0.0063 | reference (Stage 14 full model) |
| hopfield_transformer | 5 | 342962 | 22528 | 0.0125 ± 0.0070 | 0.0000 ± 0.0000 | — | — | 0.0786 ± 0.0130 | -0.0263 ± 0.0157 | reference (Stage 14 full model) |
| random_sparse_etem | 5 | 14410 | 22528 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | — | — | 0.0849 ± 0.0195 | -0.0133 ± 0.0112 | reference (Stage 14 full model) |
| sw_etem | 5 | 14338 | 22528 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | — | — | 0.0883 ± 0.0138 | -0.0017 ± 0.0169 | reference (Stage 14 full model) |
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
- `engram_tem__vs__random_sparse_etem__acc`: Δ=+0.0160 (95% CI ±0.0177), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__acc`: Δ=+0.0126 (95% CI ±0.0135), p_exact=0.1250 (n=5)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.0587 (95% CI ±0.0164), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__acc`: Δ=+0.0634 (95% CI ±0.0181), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__bwt`: Δ=+0.0096 (95% CI ±0.0214), p_exact=0.3125 (n=5)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0331 (95% CI ±0.0289), p_exact=0.1250 (n=5)
- `engram_tem__vs__random_sparse_etem__bwt`: Δ=+0.0201 (95% CI ±0.0309), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__bwt`: Δ=+0.0085 (95% CI ±0.0393), p_exact=0.5000 (n=5)
- `engram_tem__vs__transformer_replay__bwt`: Δ=+0.0071 (95% CI ±0.0261), p_exact=0.5625 (n=5)
- `engram_tem__vs__vanilla_tem__bwt`: Δ=+0.0097 (95% CI ±0.0216), p_exact=0.2500 (n=5)

## Stage 12a royal pedigrees

Headline key `100`; n_queries = 1007

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 5 | 32770 | 24576 | 0.0330 ± 0.0076 | 0.0759 ± 0.0169 | 0.3135 ± 0.1168 | — | 0.0321 ± 0.0062 | -0.0327 ± 0.0134 | reference (Stage 14 full model) |
| gru_ewc | 5 | 33280 | 0 | 0.0121 ± 0.0049 | 0.0759 ± 0.0169 | 0.0139 ± 0.0153 | — | 0.0200 ± 0.0062 | -0.0093 ± 0.0058 | reference (Stage 14 full model) |
| hopfield_transformer | 5 | 347074 | 24576 | 0.0459 ± 0.0125 | 0.0759 ± 0.0169 | 0.5497 ± 0.1249 | — | 0.0535 ± 0.0132 | -0.0242 ± 0.0123 | reference (Stage 14 full model) |
| random_sparse_etem | 5 | 18506 | 24576 | 0.0461 ± 0.0232 | 0.0759 ± 0.0169 | 0.5802 ± 0.2714 | — | 0.0561 ± 0.0087 | -0.0338 ± 0.0129 | reference (Stage 14 full model) |
| sw_etem | 5 | 18434 | 24576 | 0.0451 ± 0.0204 | 0.0759 ± 0.0169 | 0.6026 ± 0.2705 | — | 0.0594 ± 0.0147 | -0.0286 ± 0.0137 | reference (Stage 14 full model) |
| transformer_replay | 5 | 108032 | 24576 | 0.0183 ± 0.0163 | 0.0759 ± 0.0169 | 0.0351 ± 0.0481 | — | 0.0224 ± 0.0057 | -0.0250 ± 0.0086 | reference (Stage 14 full model) |
| vanilla_tem | 5 | 32770 | 8192 | 0.0185 ± 0.0033 | 0.0759 ± 0.0169 | 0.0275 ± 0.0185 | — | 0.0135 ± 0.0033 | -0.0501 ± 0.0039 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=+0.0209 (95% CI ±0.0140), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=-0.0129 (95% CI ±0.0123), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__raw_top1`: Δ=-0.0131 (95% CI ±0.0215), p_exact=0.1875 (n=5)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=-0.0121 (95% CI ±0.0178), p_exact=0.1875 (n=5)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=+0.0147 (95% CI ±0.0241), p_exact=0.1875 (n=5)
- `engram_tem__vs__vanilla_tem__raw_top1`: Δ=+0.0145 (95% CI ±0.0125), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__covered_top1`: Δ=+0.2996 (95% CI ±0.1493), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__covered_top1`: Δ=-0.2363 (95% CI ±0.1563), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__covered_top1`: Δ=-0.2667 (95% CI ±0.2388), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__covered_top1`: Δ=-0.2891 (95% CI ±0.2489), p_exact=0.1250 (n=5)
- `engram_tem__vs__transformer_replay__covered_top1`: Δ=+0.2784 (95% CI ±0.1776), p_exact=0.0625 (n=5)
- `engram_tem__vs__vanilla_tem__covered_top1`: Δ=+0.2860 (95% CI ±0.1574), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.0121 (95% CI ±0.0073), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=-0.0214 (95% CI ±0.0194), p_exact=0.0625 (n=5)
- `engram_tem__vs__random_sparse_etem__acc`: Δ=-0.0240 (95% CI ±0.0131), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__acc`: Δ=-0.0273 (95% CI ±0.0204), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.0097 (95% CI ±0.0145), p_exact=0.2500 (n=5)
- `engram_tem__vs__vanilla_tem__acc`: Δ=+0.0185 (95% CI ±0.0050), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__bwt`: Δ=-0.0234 (95% CI ±0.0173), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=-0.0085 (95% CI ±0.0173), p_exact=0.1875 (n=5)
- `engram_tem__vs__random_sparse_etem__bwt`: Δ=+0.0011 (95% CI ±0.0258), p_exact=0.8750 (n=5)
- `engram_tem__vs__sw_etem__bwt`: Δ=-0.0041 (95% CI ±0.0208), p_exact=0.6250 (n=5)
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
| sw_etem | 5 | 10242 | 20480 | 0.0833 ± 0.0299 | 0.1944 ± 0.0202 | 0.4123 ± 0.1300 | — | 0.1403 ± 0.0240 | 0.0028 ± 0.0135 | reference (Stage 14 full model) |
| transformer_replay | 5 | 103904 | 20480 | 0.0056 ± 0.0058 | 0.1944 ± 0.0202 | 0.0286 ± 0.0317 | — | 0.0125 ± 0.0048 | 0.0089 ± 0.0053 | reference (Stage 14 full model) |
| transformer | 5 | 103904 | 0 | 0.0111 ± 0.0062 | 0.1944 ± 0.0202 | 0.0294 ± 0.0301 | — | 0.0102 ± 0.0053 | 0.0050 ± 0.0053 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=+0.0778 (95% CI ±0.0313), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__raw_top1`: Δ=+0.0847 (95% CI ±0.0378), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=+0.0361 (95% CI ±0.0415), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=+0.0056 (95% CI ±0.0094), p_exact=0.3125 (n=5)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=+0.0833 (95% CI ±0.0323), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer__raw_top1`: Δ=+0.0778 (95% CI ±0.0373), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__covered_top1`: Δ=+0.4422 (95% CI ±0.1470), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__covered_top1`: Δ=+0.4274 (95% CI ±0.1607), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__covered_top1`: Δ=+0.1812 (95% CI ±0.2013), p_exact=0.1250 (n=5)
- `engram_tem__vs__sw_etem__covered_top1`: Δ=+0.0299 (95% CI ±0.0397), p_exact=0.2500 (n=5)
- `engram_tem__vs__transformer_replay__covered_top1`: Δ=+0.4136 (95% CI ±0.1527), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer__covered_top1`: Δ=+0.4128 (95% CI ±0.1813), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.1236 (95% CI ±0.0230), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__acc`: Δ=+0.1255 (95% CI ±0.0272), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=+0.0519 (95% CI ±0.0176), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__acc`: Δ=-0.0056 (95% CI ±0.0075), p_exact=0.1875 (n=5)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.1222 (95% CI ±0.0211), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer__acc`: Δ=+0.1245 (95% CI ±0.0261), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__bwt`: Δ=-0.0067 (95% CI ±0.0173), p_exact=0.5000 (n=5)
- `engram_tem__vs__gru__bwt`: Δ=-0.0106 (95% CI ±0.0237), p_exact=0.2500 (n=5)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0067 (95% CI ±0.0159), p_exact=0.3750 (n=5)
- `engram_tem__vs__sw_etem__bwt`: Δ=-0.0067 (95% CI ±0.0145), p_exact=0.3125 (n=5)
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
| sw_etem | 5 | 10242 | 20480 | 0.0042 ± 0.0062 | 0.0000 ± 0.0000 | — | — | 0.1403 ± 0.0240 | 0.0028 ± 0.0135 | reference (Stage 14 full model) |
| transformer_replay | 5 | 103904 | 20480 | 0.0028 ± 0.0062 | 0.0000 ± 0.0000 | — | — | 0.0125 ± 0.0048 | 0.0089 ± 0.0053 | reference (Stage 14 full model) |
| transformer | 5 | 103904 | 0 | 0.0056 ± 0.0031 | 0.0000 ± 0.0000 | — | — | 0.0102 ± 0.0053 | 0.0050 ± 0.0053 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=-0.0153 (95% CI ±0.0239), p_exact=0.1250 (n=5)
- `engram_tem__vs__gru__raw_top1`: Δ=-0.0028 (95% CI ±0.0098), p_exact=0.7500 (n=5)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=+0.0000 (95% CI ±0.0086), p_exact=1.0000 (n=5)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=+0.0000 (95% CI ±0.0106), p_exact=1.0000 (n=5)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=+0.0014 (95% CI ±0.0039), p_exact=1.0000 (n=5)
- `engram_tem__vs__transformer__raw_top1`: Δ=-0.0014 (95% CI ±0.0094), p_exact=1.0000 (n=5)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.1236 (95% CI ±0.0230), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__acc`: Δ=+0.1255 (95% CI ±0.0272), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=+0.0519 (95% CI ±0.0176), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__acc`: Δ=-0.0056 (95% CI ±0.0075), p_exact=0.1875 (n=5)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.1222 (95% CI ±0.0211), p_exact=0.0625 (n=5)
- `engram_tem__vs__transformer__acc`: Δ=+0.1245 (95% CI ±0.0261), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru_ewc__bwt`: Δ=-0.0067 (95% CI ±0.0173), p_exact=0.5000 (n=5)
- `engram_tem__vs__gru__bwt`: Δ=-0.0106 (95% CI ±0.0237), p_exact=0.2500 (n=5)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0067 (95% CI ±0.0159), p_exact=0.3750 (n=5)
- `engram_tem__vs__sw_etem__bwt`: Δ=-0.0067 (95% CI ±0.0145), p_exact=0.3125 (n=5)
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
| sw_etem | 5 | 40962 | 81920 | 0.0597 ± 0.0079 | 0.0624 ± 0.0197 | 0.4444 ± 0.0625 | — | 0.0523 ± 0.0070 | -0.0089 ± 0.0040 | reference (Stage 14 full model) |
| transformer_replay | 5 | 108032 | 81920 | 0.0654 ± 0.0143 | 0.0624 ± 0.0197 | 0.0631 ± 0.0566 | — | 0.0582 ± 0.0113 | -0.0248 ± 0.0212 | reference (Stage 14 full model) |
| transformer | 5 | 108032 | 0 | 0.0376 ± 0.0164 | 0.0624 ± 0.0197 | 0.0155 ± 0.0098 | — | 0.0323 ± 0.0154 | -0.0621 ± 0.0326 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=+0.0285 (95% CI ±0.0118), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__raw_top1`: Δ=+0.0236 (95% CI ±0.0141), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=+0.0313 (95% CI ±0.0078), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=-0.0026 (95% CI ±0.0103), p_exact=0.5625 (n=5)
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
- `engram_tem__vs__sw_etem__acc`: Δ=-0.0021 (95% CI ±0.0090), p_exact=0.5625 (n=5)
- `engram_tem__vs__transformer_replay__acc`: Δ=-0.0080 (95% CI ±0.0226), p_exact=0.3750 (n=5)
- `engram_tem__vs__transformer__acc`: Δ=+0.0179 (95% CI ±0.0225), p_exact=0.1250 (n=5)
- `engram_tem__vs__gru_ewc__bwt`: Δ=+0.0483 (95% CI ±0.0283), p_exact=0.0625 (n=5)
- `engram_tem__vs__gru__bwt`: Δ=+0.0602 (95% CI ±0.0240), p_exact=0.0625 (n=5)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0586 (95% CI ±0.0139), p_exact=0.0625 (n=5)
- `engram_tem__vs__sw_etem__bwt`: Δ=-0.0020 (95% CI ±0.0081), p_exact=0.5625 (n=5)
- `engram_tem__vs__transformer_replay__bwt`: Δ=+0.0139 (95% CI ±0.0309), p_exact=0.3750 (n=5)
- `engram_tem__vs__transformer__bwt`: Δ=+0.0512 (95% CI ±0.0369), p_exact=0.0625 (n=5)

## Stage 14 family trees

Headline key `100`; n_queries = 144

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| sw_etem_attractor2 | 5 | 20482 | 20480 | 0.1681 ± 0.0205 | 0.6333 ± 0.0686 | 0.2083 ± 0.0355 | 0.0597 ± 0.0188 | 0.1551 ± 0.0238 | -0.1206 ± 0.0489 | reference (Stage 14 full model) |
| sw_etem_attractor3 | 5 | 20482 | 20480 | 0.1681 ± 0.0205 | 0.6333 ± 0.0686 | 0.2083 ± 0.0355 | 0.0625 ± 0.0230 | 0.1551 ± 0.0238 | -0.1206 ± 0.0489 | reference (Stage 14 full model) |
| sw_etem_base | 5 | 20482 | 20480 | 0.1681 ± 0.0205 | 0.6333 ± 0.0686 | 0.2083 ± 0.0355 | 0.0625 ± 0.0220 | 0.1551 ± 0.0238 | -0.1206 ± 0.0489 | reference (Stage 14 full model) |
| sw_etem_combined | 5 | 26946 | 20480 | 0.1653 ± 0.0284 | 0.6333 ± 0.0686 | 0.1881 ± 0.0480 | 0.0556 ± 0.0155 | 0.1051 ± 0.0099 | -0.1444 ± 0.0269 | reference (Stage 14 full model) |
| sw_etem_factorized | 5 | 26946 | 20480 | 0.1528 ± 0.0447 | 0.6333 ± 0.0686 | 0.2200 ± 0.0714 | 0.0444 ± 0.0116 | 0.1606 ± 0.0326 | -0.0533 ± 0.0474 | reference (Stage 14 full model) |
| sw_etem_gk_sparse | 5 | 20482 | 20480 | 0.1778 ± 0.0152 | 0.6333 ± 0.0686 | 0.1900 ± 0.0155 | 0.0403 ± 0.0124 | 0.0852 ± 0.0118 | -0.2000 ± 0.0163 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `sw_etem_attractor2__vs__sw_etem_attractor3__raw_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__raw_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__raw_top1`: Δ=+0.0028 (95% CI ±0.0505), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__raw_top1`: Δ=+0.0153 (95% CI ±0.0543), p_exact=0.5000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__raw_top1`: Δ=-0.0097 (95% CI ±0.0393), p_exact=0.8750 (n=5)
- `sw_etem_attractor2__vs__sw_etem_attractor3__covered_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__covered_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__covered_top1`: Δ=+0.0201 (95% CI ±0.0448), p_exact=0.2500 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__covered_top1`: Δ=-0.0117 (95% CI ±0.0545), p_exact=0.6875 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__covered_top1`: Δ=+0.0182 (95% CI ±0.0532), p_exact=0.3750 (n=5)
- `sw_etem_attractor2__vs__sw_etem_attractor3__chained_top1`: Δ=-0.0028 (95% CI ±0.0098), p_exact=0.7500 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__chained_top1`: Δ=-0.0028 (95% CI ±0.0116), p_exact=0.7500 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__chained_top1`: Δ=+0.0042 (95% CI ±0.0157), p_exact=0.6250 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__chained_top1`: Δ=+0.0153 (95% CI ±0.0275), p_exact=0.2500 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__chained_top1`: Δ=+0.0194 (95% CI ±0.0289), p_exact=0.1875 (n=5)
- `sw_etem_attractor2__vs__sw_etem_attractor3__acc`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__acc`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__acc`: Δ=+0.0500 (95% CI ±0.0366), p_exact=0.0625 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__acc`: Δ=-0.0056 (95% CI ±0.0505), p_exact=0.7500 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__acc`: Δ=+0.0699 (95% CI ±0.0389), p_exact=0.0625 (n=5)
- `sw_etem_attractor2__vs__sw_etem_attractor3__bwt`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__bwt`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__bwt`: Δ=+0.0239 (95% CI ±0.0687), p_exact=0.5000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__bwt`: Δ=-0.0672 (95% CI ±0.0836), p_exact=0.1250 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__bwt`: Δ=+0.0794 (95% CI ±0.0633), p_exact=0.0625 (n=5)

## Stage 14 WN18RR (relation-aware)

Headline key `200`; n_queries = 1627

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| sw_etem_attractor2 | 5 | 229378 | 81920 | 0.0551 ± 0.0125 | 0.0624 ± 0.0197 | 0.4495 ± 0.0803 | 0.0200 ± 0.0076 | 0.0479 ± 0.0101 | -0.0111 ± 0.0046 | reference (Stage 14 full model) |
| sw_etem_attractor3 | 5 | 229378 | 81920 | 0.0551 ± 0.0125 | 0.0624 ± 0.0197 | 0.4495 ± 0.0803 | 0.0219 ± 0.0082 | 0.0479 ± 0.0101 | -0.0111 ± 0.0046 | reference (Stage 14 full model) |
| sw_etem_base | 5 | 229378 | 81920 | 0.0551 ± 0.0125 | 0.0624 ± 0.0197 | 0.4495 ± 0.0803 | 0.0146 ± 0.0033 | 0.0479 ± 0.0101 | -0.0111 ± 0.0046 | reference (Stage 14 full model) |
| sw_etem_combined | 5 | 75202 | 81920 | 0.0502 ± 0.0073 | 0.0624 ± 0.0197 | 0.3847 ± 0.0429 | 0.0227 ± 0.0056 | 0.0440 ± 0.0068 | -0.0097 ± 0.0071 | reference (Stage 14 full model) |
| sw_etem_factorized | 5 | 75202 | 81920 | 0.0515 ± 0.0062 | 0.0624 ± 0.0197 | 0.2691 ± 0.0846 | 0.0225 ± 0.0067 | 0.0458 ± 0.0071 | -0.0056 ± 0.0054 | reference (Stage 14 full model) |
| sw_etem_gk_sparse | 5 | 229378 | 81920 | 0.0667 ± 0.0175 | 0.0624 ± 0.0197 | 0.4920 ± 0.1565 | 0.0113 ± 0.0018 | 0.0604 ± 0.0196 | 0.0011 ± 0.0211 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `sw_etem_attractor2__vs__sw_etem_attractor3__raw_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__raw_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__raw_top1`: Δ=+0.0049 (95% CI ±0.0087), p_exact=0.2500 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__raw_top1`: Δ=+0.0036 (95% CI ±0.0197), p_exact=0.7500 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__raw_top1`: Δ=-0.0117 (95% CI ±0.0150), p_exact=0.1250 (n=5)
- `sw_etem_attractor2__vs__sw_etem_attractor3__covered_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__covered_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__covered_top1`: Δ=+0.0649 (95% CI ±0.0672), p_exact=0.0625 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__covered_top1`: Δ=+0.1805 (95% CI ±0.0899), p_exact=0.0625 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__covered_top1`: Δ=-0.0425 (95% CI ±0.1550), p_exact=0.6250 (n=5)
- `sw_etem_attractor2__vs__sw_etem_attractor3__chained_top1`: Δ=-0.0018 (95% CI ±0.0024), p_exact=0.1250 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__chained_top1`: Δ=+0.0054 (95% CI ±0.0072), p_exact=0.1875 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__chained_top1`: Δ=-0.0027 (95% CI ±0.0134), p_exact=0.9375 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__chained_top1`: Δ=-0.0025 (95% CI ±0.0121), p_exact=0.5625 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__chained_top1`: Δ=+0.0087 (95% CI ±0.0086), p_exact=0.1250 (n=5)
- `sw_etem_attractor2__vs__sw_etem_attractor3__acc`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__acc`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__acc`: Δ=+0.0038 (95% CI ±0.0052), p_exact=0.1250 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__acc`: Δ=+0.0020 (95% CI ±0.0168), p_exact=0.7500 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__acc`: Δ=-0.0125 (95% CI ±0.0173), p_exact=0.1250 (n=5)
- `sw_etem_attractor2__vs__sw_etem_attractor3__bwt`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_base__bwt`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=5)
- `sw_etem_attractor2__vs__sw_etem_combined__bwt`: Δ=-0.0014 (95% CI ±0.0138), p_exact=0.9375 (n=5)
- `sw_etem_attractor2__vs__sw_etem_factorized__bwt`: Δ=-0.0056 (95% CI ±0.0100), p_exact=0.2500 (n=5)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__bwt`: Δ=-0.0123 (95% CI ±0.0251), p_exact=0.1875 (n=5)

## Stage 16 component ablations (WN18RR)

Headline key `200`; n_queries = 1627

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| reference_full | 5 | 229378 | 81920 | 0.0551 ± 0.0125 | 0.0624 ± 0.0197 | 0.4495 ± 0.0803 | 0.0146 ± 0.0033 | 0.0479 ± 0.0101 | -0.0111 ± 0.0046 | reference (Stage 14 full model) |
| budget_hebbian | 5 | 229378 | 81920 | 0.0300 ± 0.0038 | 0.0624 ± 0.0197 | 0.0394 ± 0.0561 | 0.0092 ± 0.0016 | 0.0237 ± 0.0030 | -0.0416 ± 0.0062 | mem=budget_hebbian; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=16 |
| cosine_top1 | 5 | 229378 | 81920 | 0.0535 ± 0.0068 | 0.0624 ± 0.0197 | 0.4726 ± 0.0632 | 0.0093 ± 0.0038 | 0.0472 ± 0.0055 | -0.0042 ± 0.0044 | mem=engram; read=gated; scale=True; alloc=competitive; retr=cosine_top1; rel=full/64; slots=256/topk=16 |
| fixed_blend_0.5 | 5 | 229378 | 81920 | 0.0375 ± 0.0036 | 0.0624 ± 0.0197 | 0.4431 ± 0.0844 | 0.0092 ± 0.0031 | 0.0345 ± 0.0026 | -0.0151 ± 0.0035 | mem=engram; read=constant; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=16 |
| hopfield_all_slots | 5 | 229378 | 81920 | 0.0572 ± 0.0146 | 0.0624 ± 0.0197 | 0.4714 ± 0.0707 | 0.0143 ± 0.0061 | 0.0502 ± 0.0111 | -0.0080 ± 0.0055 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=None |
| hopfield_fifo | 5 | 229378 | 81920 | 0.0953 ± 0.0160 | 0.0624 ± 0.0197 | 0.5614 ± 0.0854 | 0.0309 ± 0.0021 | 0.0944 ± 0.0197 | 0.0083 ± 0.0169 | mem=engram; read=gated; scale=True; alloc=fifo; retr=hopfield; rel=full/64; slots=256/topk=16 |
| no_gate_additive | 5 | 229378 | 81920 | 0.0329 ± 0.0071 | 0.0624 ± 0.0197 | 0.1003 ± 0.0575 | 0.0112 ± 0.0033 | 0.0261 ± 0.0059 | -0.0368 ± 0.0075 | mem=engram; read=fixed; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=16 |
| no_memory | 5 | 229378 | 0 | 0.0296 ± 0.0039 | 0.0624 ± 0.0197 | 0.0394 ± 0.0561 | 0.0087 ± 0.0014 | 0.0234 ± 0.0031 | -0.0409 ± 0.0046 | mem=none; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=16 |
| no_scale_match | 5 | 229378 | 81920 | 0.0450 ± 0.0026 | 0.0624 ± 0.0197 | 0.0533 ± 0.0485 | 0.0084 ± 0.0011 | 0.0344 ± 0.0018 | -0.0510 ± 0.0037 | mem=engram; read=gated; scale=False; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=16 |
| rank_128 | 5 | 109442 | 81920 | 0.0558 ± 0.0075 | 0.0624 ± 0.0197 | 0.2607 ± 0.0600 | 0.0234 ± 0.0063 | 0.0482 ± 0.0070 | -0.0034 ± 0.0080 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=factorized/128; slots=256/topk=16 |
| rank_16 | 5 | 49522 | 81920 | 0.0451 ± 0.0105 | 0.0624 ± 0.0197 | 0.2996 ± 0.0663 | 0.0155 ± 0.0036 | 0.0394 ± 0.0092 | -0.0079 ± 0.0053 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=factorized/16; slots=256/topk=16 |
| rank_32 | 5 | 58082 | 81920 | 0.0524 ± 0.0066 | 0.0624 ± 0.0197 | 0.3009 ± 0.0317 | 0.0199 ± 0.0060 | 0.0461 ± 0.0056 | -0.0067 ± 0.0124 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=factorized/32; slots=256/topk=16 |
| rank_8 | 5 | 45242 | 81920 | 0.0436 ± 0.0102 | 0.0624 ± 0.0197 | 0.3286 ± 0.0732 | 0.0170 ± 0.0027 | 0.0379 ± 0.0093 | -0.0073 ± 0.0040 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=factorized/8; slots=256/topk=16 |
| slots_128 | 5 | 229378 | 40960 | 0.0567 ± 0.0074 | 0.0624 ± 0.0197 | 0.4094 ± 0.1043 | 0.0124 ± 0.0056 | 0.0493 ± 0.0068 | -0.0300 ± 0.0034 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=128/topk=8 |
| slots_512 | 5 | 229378 | 163840 | 0.0522 ± 0.0165 | 0.0624 ± 0.0197 | 0.4654 ± 0.0758 | 0.0130 ± 0.0014 | 0.0463 ± 0.0127 | -0.0029 ± 0.0081 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=512/topk=32 |
| slots_64 | 5 | 229378 | 20480 | 0.0552 ± 0.0092 | 0.0624 ± 0.0197 | 0.2954 ± 0.0869 | 0.0133 ± 0.0030 | 0.0469 ± 0.0069 | -0.0322 ± 0.0051 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=64/topk=4 |

Paired exact permutation tests (same seeds):

- `reference_full__vs__budget_hebbian__raw_top1`: Δ=+0.0251 (95% CI ±0.0201), p_exact=0.1250 (n=5)
- `reference_full__vs__budget_hebbian__covered_top1`: Δ=+0.4101 (95% CI ±0.1244), p_exact=0.0625 (n=5)
- `reference_full__vs__budget_hebbian__chained_top1`: Δ=+0.0054 (95% CI ±0.0049), p_exact=0.0625 (n=5)
- `reference_full__vs__budget_hebbian__acc`: Δ=+0.0242 (95% CI ±0.0160), p_exact=0.0625 (n=5)
- `reference_full__vs__budget_hebbian__bwt`: Δ=+0.0305 (95% CI ±0.0116), p_exact=0.0625 (n=5)
- `reference_full__vs__cosine_top1__raw_top1`: Δ=+0.0016 (95% CI ±0.0137), p_exact=0.6875 (n=5)
- `reference_full__vs__cosine_top1__covered_top1`: Δ=-0.0231 (95% CI ±0.0410), p_exact=0.3750 (n=5)
- `reference_full__vs__cosine_top1__chained_top1`: Δ=+0.0053 (95% CI ±0.0033), p_exact=0.0625 (n=5)
- `reference_full__vs__cosine_top1__acc`: Δ=+0.0006 (95% CI ±0.0115), p_exact=0.7500 (n=5)
- `reference_full__vs__cosine_top1__bwt`: Δ=-0.0069 (95% CI ±0.0088), p_exact=0.1250 (n=5)
- `reference_full__vs__fixed_blend_0.5__raw_top1`: Δ=+0.0176 (95% CI ±0.0156), p_exact=0.1250 (n=5)
- `reference_full__vs__fixed_blend_0.5__covered_top1`: Δ=+0.0065 (95% CI ±0.0582), p_exact=0.7500 (n=5)
- `reference_full__vs__fixed_blend_0.5__chained_top1`: Δ=+0.0054 (95% CI ±0.0063), p_exact=0.1250 (n=5)
- `reference_full__vs__fixed_blend_0.5__acc`: Δ=+0.0133 (95% CI ±0.0123), p_exact=0.1250 (n=5)
- `reference_full__vs__fixed_blend_0.5__bwt`: Δ=+0.0040 (95% CI ±0.0077), p_exact=0.3125 (n=5)
- `reference_full__vs__hopfield_all_slots__raw_top1`: Δ=-0.0021 (95% CI ±0.0090), p_exact=0.5625 (n=5)
- `reference_full__vs__hopfield_all_slots__covered_top1`: Δ=-0.0219 (95% CI ±0.0302), p_exact=0.1250 (n=5)
- `reference_full__vs__hopfield_all_slots__chained_top1`: Δ=+0.0004 (95% CI ±0.0052), p_exact=0.8750 (n=5)
- `reference_full__vs__hopfield_all_slots__acc`: Δ=-0.0023 (95% CI ±0.0068), p_exact=0.4375 (n=5)
- `reference_full__vs__hopfield_all_slots__bwt`: Δ=-0.0031 (95% CI ±0.0050), p_exact=0.2500 (n=5)
- `reference_full__vs__hopfield_fifo__raw_top1`: Δ=-0.0402 (95% CI ±0.0221), p_exact=0.0625 (n=5)
- `reference_full__vs__hopfield_fifo__covered_top1`: Δ=-0.1119 (95% CI ±0.1272), p_exact=0.1250 (n=5)
- `reference_full__vs__hopfield_fifo__chained_top1`: Δ=-0.0162 (95% CI ±0.0058), p_exact=0.0625 (n=5)
- `reference_full__vs__hopfield_fifo__acc`: Δ=-0.0466 (95% CI ±0.0263), p_exact=0.0625 (n=5)
- `reference_full__vs__hopfield_fifo__bwt`: Δ=-0.0194 (95% CI ±0.0212), p_exact=0.0625 (n=5)
- `reference_full__vs__no_gate_additive__raw_top1`: Δ=+0.0221 (95% CI ±0.0235), p_exact=0.1250 (n=5)
- `reference_full__vs__no_gate_additive__covered_top1`: Δ=+0.3492 (95% CI ±0.0682), p_exact=0.0625 (n=5)
- `reference_full__vs__no_gate_additive__chained_top1`: Δ=+0.0034 (95% CI ±0.0039), p_exact=0.1250 (n=5)
- `reference_full__vs__no_gate_additive__acc`: Δ=+0.0218 (95% CI ±0.0188), p_exact=0.1250 (n=5)
- `reference_full__vs__no_gate_additive__bwt`: Δ=+0.0257 (95% CI ±0.0106), p_exact=0.0625 (n=5)
- `reference_full__vs__no_memory__raw_top1`: Δ=+0.0254 (95% CI ±0.0202), p_exact=0.1250 (n=5)
- `reference_full__vs__no_memory__covered_top1`: Δ=+0.4101 (95% CI ±0.1244), p_exact=0.0625 (n=5)
- `reference_full__vs__no_memory__chained_top1`: Δ=+0.0059 (95% CI ±0.0049), p_exact=0.0625 (n=5)
- `reference_full__vs__no_memory__acc`: Δ=+0.0245 (95% CI ±0.0160), p_exact=0.0625 (n=5)
- `reference_full__vs__no_memory__bwt`: Δ=+0.0298 (95% CI ±0.0106), p_exact=0.0625 (n=5)
- `reference_full__vs__no_scale_match__raw_top1`: Δ=+0.0101 (95% CI ±0.0159), p_exact=0.1875 (n=5)
- `reference_full__vs__no_scale_match__covered_top1`: Δ=+0.3962 (95% CI ±0.1170), p_exact=0.0625 (n=5)
- `reference_full__vs__no_scale_match__chained_top1`: Δ=+0.0063 (95% CI ±0.0051), p_exact=0.0625 (n=5)
- `reference_full__vs__no_scale_match__acc`: Δ=+0.0135 (95% CI ±0.0125), p_exact=0.1250 (n=5)
- `reference_full__vs__no_scale_match__bwt`: Δ=+0.0399 (95% CI ±0.0079), p_exact=0.0625 (n=5)
- `reference_full__vs__rank_128__raw_top1`: Δ=-0.0007 (95% CI ±0.0223), p_exact=1.0000 (n=5)
- `reference_full__vs__rank_128__covered_top1`: Δ=+0.1889 (95% CI ±0.0991), p_exact=0.0625 (n=5)
- `reference_full__vs__rank_128__chained_top1`: Δ=-0.0087 (95% CI ±0.0109), p_exact=0.0625 (n=5)
- `reference_full__vs__rank_128__acc`: Δ=-0.0003 (95% CI ±0.0187), p_exact=0.9375 (n=5)
- `reference_full__vs__rank_128__bwt`: Δ=-0.0077 (95% CI ±0.0096), p_exact=0.0625 (n=5)
- `reference_full__vs__rank_16__raw_top1`: Δ=+0.0100 (95% CI ±0.0150), p_exact=0.1875 (n=5)
- `reference_full__vs__rank_16__covered_top1`: Δ=+0.1499 (95% CI ±0.1219), p_exact=0.0625 (n=5)
- `reference_full__vs__rank_16__chained_top1`: Δ=-0.0009 (95% CI ±0.0052), p_exact=0.8125 (n=5)
- `reference_full__vs__rank_16__acc`: Δ=+0.0085 (95% CI ±0.0097), p_exact=0.1250 (n=5)
- `reference_full__vs__rank_16__bwt`: Δ=-0.0032 (95% CI ±0.0060), p_exact=0.3750 (n=5)
- `reference_full__vs__rank_32__raw_top1`: Δ=+0.0027 (95% CI ±0.0209), p_exact=0.7500 (n=5)
- `reference_full__vs__rank_32__covered_top1`: Δ=+0.1487 (95% CI ±0.0965), p_exact=0.0625 (n=5)
- `reference_full__vs__rank_32__chained_top1`: Δ=-0.0053 (95% CI ±0.0111), p_exact=0.2500 (n=5)
- `reference_full__vs__rank_32__acc`: Δ=+0.0017 (95% CI ±0.0175), p_exact=0.7500 (n=5)
- `reference_full__vs__rank_32__bwt`: Δ=-0.0044 (95% CI ±0.0149), p_exact=0.5625 (n=5)
- `reference_full__vs__rank_8__raw_top1`: Δ=+0.0114 (95% CI ±0.0092), p_exact=0.0625 (n=5)
- `reference_full__vs__rank_8__covered_top1`: Δ=+0.1210 (95% CI ±0.0882), p_exact=0.0625 (n=5)
- `reference_full__vs__rank_8__chained_top1`: Δ=-0.0023 (95% CI ±0.0032), p_exact=0.1875 (n=5)
- `reference_full__vs__rank_8__acc`: Δ=+0.0100 (95% CI ±0.0048), p_exact=0.0625 (n=5)
- `reference_full__vs__rank_8__bwt`: Δ=-0.0038 (95% CI ±0.0052), p_exact=0.1250 (n=5)
- `reference_full__vs__slots_128__raw_top1`: Δ=-0.0016 (95% CI ±0.0141), p_exact=1.0000 (n=5)
- `reference_full__vs__slots_128__covered_top1`: Δ=+0.0401 (95% CI ±0.0544), p_exact=0.1250 (n=5)
- `reference_full__vs__slots_128__chained_top1`: Δ=+0.0022 (95% CI ±0.0055), p_exact=0.3750 (n=5)
- `reference_full__vs__slots_128__acc`: Δ=-0.0015 (95% CI ±0.0102), p_exact=0.9375 (n=5)
- `reference_full__vs__slots_128__bwt`: Δ=+0.0189 (95% CI ±0.0041), p_exact=0.0625 (n=5)
- `reference_full__vs__slots_512__raw_top1`: Δ=+0.0028 (95% CI ±0.0130), p_exact=0.6250 (n=5)
- `reference_full__vs__slots_512__covered_top1`: Δ=-0.0159 (95% CI ±0.0246), p_exact=0.2500 (n=5)
- `reference_full__vs__slots_512__chained_top1`: Δ=+0.0016 (95% CI ±0.0044), p_exact=0.4375 (n=5)
- `reference_full__vs__slots_512__acc`: Δ=+0.0015 (95% CI ±0.0093), p_exact=0.6875 (n=5)
- `reference_full__vs__slots_512__bwt`: Δ=-0.0082 (95% CI ±0.0088), p_exact=0.1250 (n=5)
- `reference_full__vs__slots_64__raw_top1`: Δ=-0.0001 (95% CI ±0.0139), p_exact=1.0000 (n=5)
- `reference_full__vs__slots_64__covered_top1`: Δ=+0.1542 (95% CI ±0.0679), p_exact=0.0625 (n=5)
- `reference_full__vs__slots_64__chained_top1`: Δ=+0.0014 (95% CI ±0.0024), p_exact=0.3750 (n=5)
- `reference_full__vs__slots_64__acc`: Δ=+0.0010 (95% CI ±0.0105), p_exact=0.8750 (n=5)
- `reference_full__vs__slots_64__bwt`: Δ=+0.0211 (95% CI ±0.0080), p_exact=0.0625 (n=5)

## Stage 17 calibration (pooled over seeds)

| Bench / Arm | Seeds | Queries/seed | Coverage | Raw acc | Acc\|cov | AUROC cov | AUROC hit | ECE alpha | Brier | Corr(alpha, hit) | AURC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stage13_wn18rr / sw_etem | 5 | 1627 | 0.0624 ± 0.0197 | 0.0597 ± 0.0079 | 0.4444 ± 0.0625 | 0.7748 ± 0.1190 | 0.6285 ± 0.0569 | 0.2769 ± 0.0227 | 0.1938 ± 0.0150 | 0.0918 ± 0.0278 | 0.9014 ± 0.0061 |
| stage13_wn18rr / engram_tem | 5 | 1627 | 0.0624 ± 0.0197 | 0.0572 ± 0.0086 | 0.4117 ± 0.0886 | 0.7490 ± 0.1299 | 0.6165 ± 0.0501 | 0.2892 ± 0.0162 | 0.1690 ± 0.0129 | 0.1155 ± 0.0271 | 0.8987 ± 0.0085 |
| stage13_wn18rr / gru | 5 | 1627 | 0.0624 ± 0.0197 | 0.0336 ± 0.0048 | 0.0489 ± 0.0524 | — | — | — | — | — | — |
| stage13_wn18rr / gru_ewc | 5 | 1627 | 0.0624 ± 0.0197 | 0.0286 ± 0.0087 | 0.0424 ± 0.0621 | — | — | — | — | — | — |
| stage13_wn18rr / transformer | 5 | 1627 | 0.0624 ± 0.0197 | 0.0376 ± 0.0164 | 0.0155 ± 0.0098 | — | — | — | — | — | — |
| stage13_wn18rr / transformer_replay | 5 | 1627 | 0.0624 ± 0.0197 | 0.0654 ± 0.0143 | 0.0631 ± 0.0566 | — | — | — | — | — | — |
| stage13_wn18rr / hopfield_transformer | 5 | 1627 | 0.0624 ± 0.0197 | 0.0258 ± 0.0036 | 0.0622 ± 0.0515 | 0.7507 ± 0.0747 | 0.6327 ± 0.1279 | 0.0668 ± 0.0069 | 0.0313 ± 0.0035 | 0.0710 ± 0.0522 | 0.9440 ± 0.0068 |
| stage14_wn18rr / sw_etem_base | 5 | 1627 | 0.0624 ± 0.0197 | 0.0551 ± 0.0125 | 0.4495 ± 0.0803 | 0.7780 ± 0.1160 | 0.6285 ± 0.1006 | 0.2845 ± 0.0360 | 0.1947 ± 0.0204 | 0.1165 ± 0.0607 | 0.9079 ± 0.0125 |
| stage14_wn18rr / sw_etem_attractor2 | 5 | 1627 | 0.0624 ± 0.0197 | 0.0551 ± 0.0125 | 0.4495 ± 0.0803 | 0.7780 ± 0.1160 | 0.6285 ± 0.1006 | 0.2845 ± 0.0360 | 0.1947 ± 0.0204 | 0.1165 ± 0.0607 | 0.9079 ± 0.0125 |
| stage14_wn18rr / sw_etem_attractor3 | 5 | 1627 | 0.0624 ± 0.0197 | 0.0551 ± 0.0125 | 0.4495 ± 0.0803 | 0.7780 ± 0.1160 | 0.6285 ± 0.1006 | 0.2845 ± 0.0360 | 0.1947 ± 0.0204 | 0.1165 ± 0.0607 | 0.9079 ± 0.0125 |
| stage14_wn18rr / sw_etem_factorized | 5 | 1627 | 0.0624 ± 0.0197 | 0.0515 ± 0.0062 | 0.2691 ± 0.0846 | 0.7309 ± 0.0530 | 0.5048 ± 0.0670 | 0.2654 ± 0.0281 | 0.1772 ± 0.0266 | 0.0196 ± 0.0419 | 0.9268 ± 0.0122 |
| stage14_wn18rr / sw_etem_gk_sparse | 5 | 1627 | 0.0624 ± 0.0197 | 0.0667 ± 0.0175 | 0.4920 ± 0.1565 | 0.8203 ± 0.0542 | 0.5991 ± 0.0690 | 0.2365 ± 0.0279 | 0.1859 ± 0.0136 | 0.1172 ± 0.0839 | 0.8914 ± 0.0235 |
| stage14_wn18rr / sw_etem_combined | 5 | 1627 | 0.0624 ± 0.0197 | 0.0502 ± 0.0073 | 0.3847 ± 0.0429 | 0.7789 ± 0.0554 | 0.5813 ± 0.0518 | 0.2496 ± 0.0238 | 0.1697 ± 0.0173 | 0.0936 ± 0.0203 | 0.9147 ± 0.0116 |
| stage10_wn18rr / vanilla_tem | 5 | 1627 | 0.0624 ± 0.0197 | 0.0323 ± 0.0037 | 0.0495 ± 0.0550 | 0.5446 ± 0.0401 | 0.4993 ± 0.1517 | 0.1891 ± 0.0126 | 0.0718 ± 0.0045 | 0.0002 ± 0.0870 | 0.9490 ± 0.0132 |
| stage10_wn18rr / sw_tem | 5 | 1627 | 0.0624 ± 0.0197 | 0.0309 ± 0.0024 | 0.0623 ± 0.0441 | 0.5744 ± 0.0588 | 0.4971 ± 0.0891 | 0.2035 ± 0.0101 | 0.0791 ± 0.0068 | 0.0023 ± 0.0533 | 0.9494 ± 0.0100 |
| stage10_wn18rr / engram_tem | 5 | 1627 | 0.0624 ± 0.0197 | 0.0572 ± 0.0086 | 0.4117 ± 0.0886 | 0.7490 ± 0.1299 | 0.6165 ± 0.0501 | 0.2892 ± 0.0162 | 0.1690 ± 0.0129 | 0.1155 ± 0.0271 | 0.8987 ± 0.0085 |
| stage10_wn18rr / sw_etem | 5 | 1627 | 0.0624 ± 0.0197 | 0.0597 ± 0.0079 | 0.4444 ± 0.0625 | 0.7748 ± 0.1190 | 0.6285 ± 0.0569 | 0.2769 ± 0.0227 | 0.1938 ± 0.0150 | 0.0918 ± 0.0278 | 0.9014 ± 0.0061 |
| stage10_wn18rr / random_sparse_etem | 5 | 1627 | 0.0624 ± 0.0197 | 0.0573 ± 0.0135 | 0.4416 ± 0.0889 | 0.7763 ± 0.0978 | 0.6515 ± 0.0453 | 0.2819 ± 0.0236 | 0.1932 ± 0.0162 | 0.1004 ± 0.0343 | 0.9029 ± 0.0119 |

### Stage 17 path length (guided vs chained)

| Bench / Arm | Depth | Queries/seed | Coverage | Guided raw | Guided\|cov | Chained |
|---|---|---|---|---|---|---|
| stage13_wn18rr / sw_etem | 2 | 179 | 0.0715 ± 0.0195 | 0.0480 ± 0.0064 | 0.5357 ± 0.0681 | — |
| stage13_wn18rr / sw_etem | 3 | 835 | 0.0623 ± 0.0202 | 0.0378 ± 0.0137 | 0.4042 ± 0.1682 | — |
| stage13_wn18rr / sw_etem | 4 | 295 | 0.0603 ± 0.0134 | 0.0380 ± 0.0125 | 0.3779 ± 0.0835 | — |
| stage13_wn18rr / sw_etem | 5+ | 318 | 0.0597 ± 0.0355 | 0.1440 ± 0.0098 | 0.5318 ± 0.1978 | — |
| stage13_wn18rr / engram_tem | 2 | 179 | 0.0715 ± 0.0195 | 0.0458 ± 0.0165 | 0.4983 ± 0.1566 | — |
| stage13_wn18rr / engram_tem | 3 | 835 | 0.0623 ± 0.0202 | 0.0455 ± 0.0077 | 0.3421 ± 0.1248 | — |
| stage13_wn18rr / engram_tem | 4 | 295 | 0.0603 ± 0.0134 | 0.0298 ± 0.0172 | 0.3280 ± 0.1433 | — |
| stage13_wn18rr / engram_tem | 5+ | 318 | 0.0597 ± 0.0355 | 0.1195 ± 0.0265 | 0.5738 ± 0.2329 | — |
| stage13_wn18rr / gru | 2 | 179 | 0.0715 ± 0.0195 | 0.0067 ± 0.0073 | 0.0125 ± 0.0280 | — |
| stage13_wn18rr / gru | 3 | 835 | 0.0623 ± 0.0202 | 0.0216 ± 0.0058 | 0.0394 ± 0.0337 | — |
| stage13_wn18rr / gru | 4 | 295 | 0.0603 ± 0.0134 | 0.0271 ± 0.0059 | 0.0125 ± 0.0280 | — |
| stage13_wn18rr / gru | 5+ | 318 | 0.0597 ± 0.0355 | 0.0862 ± 0.0152 | 0.1081 ± 0.2417 | — |
| stage13_wn18rr / gru_ewc | 2 | 179 | 0.0715 ± 0.0195 | 0.0056 ± 0.0068 | 0.0000 ± 0.0000 | — |
| stage13_wn18rr / gru_ewc | 3 | 835 | 0.0623 ± 0.0202 | 0.0326 ± 0.0084 | 0.0329 ± 0.0216 | — |
| stage13_wn18rr / gru_ewc | 4 | 295 | 0.0603 ± 0.0134 | 0.0149 ± 0.0092 | 0.0000 ± 0.0000 | — |
| stage13_wn18rr / gru_ewc | 5+ | 318 | 0.0597 ± 0.0355 | 0.0440 ± 0.0277 | 0.1081 ± 0.2417 | — |
| stage13_wn18rr / transformer | 2 | 179 | 0.0715 ± 0.0195 | 0.0112 ± 0.0068 | 0.0258 ± 0.0354 | — |
| stage13_wn18rr / transformer | 3 | 835 | 0.0623 ± 0.0202 | 0.0362 ± 0.0206 | 0.0209 ± 0.0172 | — |
| stage13_wn18rr / transformer | 4 | 295 | 0.0603 ± 0.0134 | 0.0353 ± 0.0153 | 0.0000 ± 0.0000 | — |
| stage13_wn18rr / transformer | 5+ | 318 | 0.0597 ± 0.0355 | 0.0585 ± 0.0310 | 0.0054 ± 0.0121 | — |
| stage13_wn18rr / transformer_replay | 2 | 179 | 0.0715 ± 0.0195 | 0.0268 ± 0.0083 | 0.0412 ± 0.0380 | — |
| stage13_wn18rr / transformer_replay | 3 | 835 | 0.0623 ± 0.0202 | 0.0628 ± 0.0155 | 0.0632 ± 0.0314 | — |
| stage13_wn18rr / transformer_replay | 4 | 295 | 0.0603 ± 0.0134 | 0.0603 ± 0.0170 | 0.0000 ± 0.0000 | — |
| stage13_wn18rr / transformer_replay | 5+ | 318 | 0.0597 ± 0.0355 | 0.0987 ± 0.0225 | 0.1081 ± 0.2417 | — |
| stage13_wn18rr / hopfield_transformer | 2 | 179 | 0.0715 ± 0.0195 | 0.0112 ± 0.0079 | 0.0412 ± 0.0380 | — |
| stage13_wn18rr / hopfield_transformer | 3 | 835 | 0.0623 ± 0.0202 | 0.0129 ± 0.0020 | 0.0441 ± 0.0292 | — |
| stage13_wn18rr / hopfield_transformer | 4 | 295 | 0.0603 ± 0.0134 | 0.0156 ± 0.0109 | 0.0316 ± 0.0301 | — |
| stage13_wn18rr / hopfield_transformer | 5+ | 318 | 0.0597 ± 0.0355 | 0.0774 ± 0.0121 | 0.1260 ± 0.2051 | — |
| stage14_wn18rr / sw_etem_base | 2 | 179 | 0.0715 ± 0.0195 | 0.0447 ± 0.0163 | 0.5062 ± 0.1390 | 0.0112 ± 0.0000 |
| stage14_wn18rr / sw_etem_base | 3 | 835 | 0.0623 ± 0.0202 | 0.0364 ± 0.0128 | 0.3990 ± 0.1631 | 0.0194 ± 0.0052 |
| stage14_wn18rr / sw_etem_base | 4 | 295 | 0.0603 ± 0.0134 | 0.0536 ± 0.0167 | 0.4728 ± 0.1977 | 0.0061 ± 0.0037 |
| stage14_wn18rr / sw_etem_base | 5+ | 318 | 0.0597 ± 0.0355 | 0.1113 ± 0.0563 | 0.4922 ± 0.2226 | 0.0119 ± 0.0075 |
| stage14_wn18rr / sw_etem_attractor2 | 2 | 179 | 0.0715 ± 0.0195 | 0.0447 ± 0.0163 | 0.5062 ± 0.1390 | 0.0156 ± 0.0025 |
| stage14_wn18rr / sw_etem_attractor2 | 3 | 835 | 0.0623 ± 0.0202 | 0.0364 ± 0.0128 | 0.3990 ± 0.1631 | 0.0268 ± 0.0112 |
| stage14_wn18rr / sw_etem_attractor2 | 4 | 295 | 0.0603 ± 0.0134 | 0.0536 ± 0.0167 | 0.4728 ± 0.1977 | 0.0108 ± 0.0061 |
| stage14_wn18rr / sw_etem_attractor2 | 5+ | 318 | 0.0597 ± 0.0355 | 0.1113 ± 0.0563 | 0.4922 ± 0.2226 | 0.0132 ± 0.0127 |
| stage14_wn18rr / sw_etem_attractor3 | 2 | 179 | 0.0715 ± 0.0195 | 0.0447 ± 0.0163 | 0.5062 ± 0.1390 | 0.0156 ± 0.0025 |
| stage14_wn18rr / sw_etem_attractor3 | 3 | 835 | 0.0623 ± 0.0202 | 0.0364 ± 0.0128 | 0.3990 ± 0.1631 | 0.0297 ± 0.0120 |
| stage14_wn18rr / sw_etem_attractor3 | 4 | 295 | 0.0603 ± 0.0134 | 0.0536 ± 0.0167 | 0.4728 ± 0.1977 | 0.0108 ± 0.0073 |
| stage14_wn18rr / sw_etem_attractor3 | 5+ | 318 | 0.0597 ± 0.0355 | 0.1113 ± 0.0563 | 0.4922 ± 0.2226 | 0.0151 ± 0.0127 |
| stage14_wn18rr / sw_etem_factorized | 2 | 179 | 0.0715 ± 0.0195 | 0.0391 ± 0.0153 | 0.4238 ± 0.1091 | 0.0179 ± 0.0073 |
| stage14_wn18rr / sw_etem_factorized | 3 | 835 | 0.0623 ± 0.0202 | 0.0467 ± 0.0148 | 0.1919 ± 0.0958 | 0.0285 ± 0.0077 |
| stage14_wn18rr / sw_etem_factorized | 4 | 295 | 0.0603 ± 0.0134 | 0.0346 ± 0.0168 | 0.2440 ± 0.1087 | 0.0149 ± 0.0092 |
| stage14_wn18rr / sw_etem_factorized | 5+ | 318 | 0.0597 ± 0.0355 | 0.0868 ± 0.0152 | 0.3296 ± 0.3215 | 0.0164 ± 0.0105 |
| stage14_wn18rr / sw_etem_gk_sparse | 2 | 179 | 0.0715 ± 0.0195 | 0.0436 ± 0.0183 | 0.4929 ± 0.1467 | 0.0101 ± 0.0073 |
| stage14_wn18rr / sw_etem_gk_sparse | 3 | 835 | 0.0623 ± 0.0202 | 0.0594 ± 0.0191 | 0.4850 ± 0.1960 | 0.0151 ± 0.0043 |
| stage14_wn18rr / sw_etem_gk_sparse | 4 | 295 | 0.0603 ± 0.0134 | 0.0576 ± 0.0213 | 0.4672 ± 0.1633 | 0.0068 ± 0.0048 |
| stage14_wn18rr / sw_etem_gk_sparse | 5+ | 318 | 0.0597 ± 0.0355 | 0.1075 ± 0.0569 | 0.5074 ± 0.1590 | 0.0063 ± 0.0059 |
| stage14_wn18rr / sw_etem_combined | 2 | 179 | 0.0715 ± 0.0195 | 0.0413 ± 0.0116 | 0.4811 ± 0.0638 | 0.0145 ± 0.0101 |
| stage14_wn18rr / sw_etem_combined | 3 | 835 | 0.0623 ± 0.0202 | 0.0422 ± 0.0180 | 0.3148 ± 0.1057 | 0.0338 ± 0.0080 |
| stage14_wn18rr / sw_etem_combined | 4 | 295 | 0.0603 ± 0.0134 | 0.0447 ± 0.0200 | 0.4404 ± 0.1903 | 0.0088 ± 0.0106 |
| stage14_wn18rr / sw_etem_combined | 5+ | 318 | 0.0597 ± 0.0355 | 0.0811 ± 0.0289 | 0.4280 ± 0.2212 | 0.0113 ± 0.0093 |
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
| fb15k237 | complex | 5 | 40932 | 2955600 | 11.27 | 0.1959 ± 0.0028 | 0.1080 ± 0.0028 | 0.2185 ± 0.0039 | 0.3800 ± 0.0027 | 59.6 | 68.4 |
| fb15k237 | rotate | 5 | 40932 | 2931900 | 11.18 | 0.1629 ± 0.0012 | 0.0996 ± 0.0010 | 0.1738 ± 0.0020 | 0.2877 ± 0.0024 | 65.5 | 74.6 |
| fb15k237 | transe | 5 | 40932 | 1477800 | 5.64 | 0.1600 ± 0.0025 | 0.1002 ± 0.0023 | 0.1690 ± 0.0036 | 0.2761 ± 0.0024 | 29.7 | 68.5 |
| wn18rr | complex | 5 | 6268 | 8190800 | 31.25 | 0.3837 ± 0.0032 | 0.3692 ± 0.0038 | 0.3897 ± 0.0026 | 0.4101 ± 0.0037 | 49.9 | 1.0 |
| wn18rr | rotate | 5 | 6268 | 8189700 | 31.24 | 0.4021 ± 0.0059 | 0.3399 ± 0.0068 | 0.4380 ± 0.0058 | 0.5167 ± 0.0050 | 56.7 | 3.1 |
| wn18rr | transe | 5 | 6268 | 4095400 | 15.62 | 0.1801 ± 0.0054 | 0.0399 ± 0.0028 | 0.2702 ± 0.0086 | 0.4372 ± 0.0120 | 24.5 | 1.0 |

## Stage 19 measured efficiency

Device: `NVIDIA GeForce RTX 4050 Laptop GPU`; seed 42; single-step query latency and actual implementation storage/FLOPs.

| Model | Kind | Stored MB | Mem MB | Params | Active params | Impl FLOPs/step | Active analytic FLOPs/step | Query ms | Steps/s | Retrieval us | Update us | Train s/epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cap_slots_1024 | — | 1.884 | 1.259 | 98306.000 | 40962.000 | 264967 | 81920 | 0.427 | 2344.0 | 55.4 | 306.3 | 0.337 |
| cap_slots_128 | — | 0.782 | 0.157 | 98306.000 | 40962.000 | 264967 | 81920 | 0.429 | 2332.0 | 55.1 | 305.6 | 0.327 |
| cap_slots_256 | — | 0.940 | 0.315 | 98306.000 | 40962.000 | 264967 | 81920 | 0.424 | 2358.4 | 55.0 | 306.1 | 0.341 |
| cap_slots_512 | — | 1.254 | 0.629 | 98306.000 | 40962.000 | 264967 | 81920 | 0.429 | 2332.0 | 55.1 | 305.3 | 0.331 |
| cap_slots_64 | — | 0.704 | 0.079 | 98306.000 | 40962.000 | 264967 | 81920 | 0.433 | 2309.7 | 55.4 | 306.1 | 0.334 |
| dense_engram_tem | — | 0.940 | 0.315 | 98306.000 | 98306.000 | 264967 | 196608 | 0.444 | 2260.2 | 55.9 | 306.1 | 0.325 |
| dense_vanilla_tem | — | 0.688 | 0.062 | 98306.000 | 98306.000 | 295879 | 196608 | 0.298 | 3356.1 | 67.2 | 49.2 | 0.320 |
| gru | — | 0.127 | 0.000 | 33280.000 | 33280.000 | 16384 | — | 0.072 | 13827.2 | — | — | — |
| hopfield_transformer | — | 4.962 | 0.315 | 1218370.000 | 1218370.000 | 68103 | 196608 | 0.988 | 1012.0 | — | — | 1.318 |
| random_sparse_etem | — | 0.940 | 0.315 | 98306.000 | 41018.000 | 264967 | 82032 | 0.431 | 2318.4 | 55.4 | 305.3 | 0.341 |
| rel_factorized_r128 | — | 1.201 | 0.315 | 166786.000 | 109442.000 | 17074951 | 81920 | 0.466 | 2145.9 | 55.6 | 306.5 | 0.328 |
| rel_factorized_r16 | — | 0.972 | 0.315 | 106866.000 | 49522.000 | 2366215 | 81920 | 0.457 | 2188.9 | 57.4 | 302.8 | 0.330 |
| rel_factorized_r32 | — | 1.005 | 0.315 | 115426.000 | 58082.000 | 4467463 | 81920 | 0.454 | 2201.4 | 55.1 | 305.4 | 0.330 |
| rel_factorized_r64 | — | 1.070 | 0.315 | 132546.000 | 75202.000 | 8669959 | 81920 | 0.463 | 2160.6 | 55.2 | 304.7 | 0.331 |
| rel_factorized_r64_random | — | 1.070 | 0.315 | 132546.000 | 75258.000 | 8669959 | 82032 | 0.457 | 2188.6 | 55.3 | 306.9 | 0.331 |
| rel_factorized_r8 | — | 0.956 | 0.315 | 102586.000 | 45242.000 | 1315591 | 81920 | 0.456 | 2192.0 | 55.0 | 304.1 | 0.331 |
| rel_full | — | 6.690 | 0.315 | 1605634.000 | 229378.000 | 264967 | 81920 | 0.439 | 2276.3 | 56.0 | 307.6 | 0.328 |
| sw_etem | — | 0.940 | 0.315 | 98306.000 | 40962.000 | 264967 | 81920 | 0.431 | 2320.5 | 54.8 | 301.3 | 0.320 |
| transformer | — | 0.412 | 0.000 | 108032.000 | 108032.000 | 16384 | — | 0.011 | 92202.3 | — | — | — |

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
