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
| engram_tem | 3 | 28674 | 22528 | 0.1785 ± 0.0687 | 0.2409 ± 0.0372 | 0.2778 ± 0.1925 | — | 0.1066 ± 0.0180 | 0.0022 ± 0.0134 | reference (Stage 14 full model) |
| gru_ewc | 3 | 31216 | 0 | 0.1495 ± 0.0435 | 0.2409 ± 0.0372 | 0.1667 ± 0.2887 | — | 0.0402 ± 0.0022 | -0.0062 ± 0.0054 | reference (Stage 14 full model) |
| hopfield_transformer | 3 | 342962 | 22528 | 0.1689 ± 0.0391 | 0.2409 ± 0.0372 | 0.5556 ± 0.3849 | — | 0.0798 ± 0.0172 | -0.0326 ± 0.0172 | reference (Stage 14 full model) |
| random_sparse_etem | 3 | 14410 | 22528 | 0.1980 ± 0.0304 | 0.2409 ± 0.0372 | 0.3889 ± 0.5358 | — | 0.0956 ± 0.0171 | -0.0080 ± 0.0118 | reference (Stage 14 full model) |
| sw_etem | 3 | 14338 | 22528 | 0.1980 ± 0.0304 | 0.2409 ± 0.0372 | 0.3889 ± 0.5358 | — | 0.0961 ± 0.0105 | 0.0018 ± 0.0228 | reference (Stage 14 full model) |
| transformer_replay | 3 | 105968 | 22528 | 0.1495 ± 0.0435 | 0.2409 ± 0.0372 | 0.1667 ± 0.2887 | — | 0.0429 ± 0.0041 | -0.0035 ± 0.0076 | reference (Stage 14 full model) |
| vanilla_tem | 3 | 28674 | 6144 | 0.1495 ± 0.0435 | 0.2409 ± 0.0372 | 0.1667 ± 0.2887 | — | 0.0390 ± 0.0004 | -0.0015 ± 0.0026 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=+0.0290 (95% CI ±0.0627), p_exact=0.5000 (n=3)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=+0.0096 (95% CI ±0.2404), p_exact=1.0000 (n=3)
- `engram_tem__vs__random_sparse_etem__raw_top1`: Δ=-0.0194 (95% CI ±0.1809), p_exact=1.0000 (n=3)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=-0.0194 (95% CI ±0.1809), p_exact=1.0000 (n=3)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=+0.0290 (95% CI ±0.0627), p_exact=0.5000 (n=3)
- `engram_tem__vs__vanilla_tem__raw_top1`: Δ=+0.0290 (95% CI ±0.0627), p_exact=0.5000 (n=3)
- `engram_tem__vs__gru_ewc__covered_top1`: Δ=+0.1111 (95% CI ±0.2391), p_exact=0.5000 (n=3)
- `engram_tem__vs__hopfield_transformer__covered_top1`: Δ=-0.2778 (95% CI ±0.4781), p_exact=0.2500 (n=3)
- `engram_tem__vs__random_sparse_etem__covered_top1`: Δ=-0.1111 (95% CI ±0.8619), p_exact=1.0000 (n=3)
- `engram_tem__vs__sw_etem__covered_top1`: Δ=-0.1111 (95% CI ±0.8619), p_exact=1.0000 (n=3)
- `engram_tem__vs__transformer_replay__covered_top1`: Δ=+0.1111 (95% CI ±0.2391), p_exact=0.5000 (n=3)
- `engram_tem__vs__vanilla_tem__covered_top1`: Δ=+0.1111 (95% CI ±0.2391), p_exact=0.5000 (n=3)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.0664 (95% CI ±0.0495), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=+0.0268 (95% CI ±0.0521), p_exact=0.2500 (n=3)
- `engram_tem__vs__random_sparse_etem__acc`: Δ=+0.0110 (95% CI ±0.0389), p_exact=0.5000 (n=3)
- `engram_tem__vs__sw_etem__acc`: Δ=+0.0105 (95% CI ±0.0306), p_exact=0.5000 (n=3)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.0637 (95% CI ±0.0349), p_exact=0.2500 (n=3)
- `engram_tem__vs__vanilla_tem__acc`: Δ=+0.0676 (95% CI ±0.0444), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru_ewc__bwt`: Δ=+0.0084 (95% CI ±0.0293), p_exact=0.5000 (n=3)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0348 (95% CI ±0.0758), p_exact=0.5000 (n=3)
- `engram_tem__vs__random_sparse_etem__bwt`: Δ=+0.0102 (95% CI ±0.0612), p_exact=0.5000 (n=3)
- `engram_tem__vs__sw_etem__bwt`: Δ=+0.0003 (95% CI ±0.0896), p_exact=1.0000 (n=3)
- `engram_tem__vs__transformer_replay__bwt`: Δ=+0.0056 (95% CI ±0.0227), p_exact=0.5000 (n=3)
- `engram_tem__vs__vanilla_tem__bwt`: Δ=+0.0037 (95% CI ±0.0267), p_exact=0.5000 (n=3)

## Stage 11 complex grid — doorway revealed

Headline key `100|doorway|revealed`; n_queries = 64

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 3 | 28674 | 22528 | 0.0938 ± 0.0625 | 0.1615 ± 0.0705 | 0.5333 ± 0.1764 | — | 0.1066 ± 0.0180 | 0.0022 ± 0.0134 | reference (Stage 14 full model) |
| gru_ewc | 3 | 31216 | 0 | 0.0156 ± 0.0000 | 0.1615 ± 0.0705 | 0.0556 ± 0.0962 | — | 0.0402 ± 0.0022 | -0.0062 ± 0.0054 | reference (Stage 14 full model) |
| hopfield_transformer | 3 | 342962 | 22528 | 0.0573 ± 0.0239 | 0.1615 ± 0.0705 | 0.3556 ± 0.0385 | — | 0.0798 ± 0.0172 | -0.0326 ± 0.0172 | reference (Stage 14 full model) |
| random_sparse_etem | 3 | 14410 | 22528 | 0.0573 ± 0.0361 | 0.1615 ± 0.0705 | 0.3333 ± 0.1667 | — | 0.0956 ± 0.0171 | -0.0080 ± 0.0118 | reference (Stage 14 full model) |
| sw_etem | 3 | 14338 | 22528 | 0.0625 ± 0.0469 | 0.1615 ± 0.0705 | 0.3444 ± 0.1575 | — | 0.0961 ± 0.0105 | 0.0018 ± 0.0228 | reference (Stage 14 full model) |
| transformer_replay | 3 | 105968 | 22528 | 0.0104 ± 0.0090 | 0.1615 ± 0.0705 | 0.0778 ± 0.0839 | — | 0.0429 ± 0.0041 | -0.0035 ± 0.0076 | reference (Stage 14 full model) |
| vanilla_tem | 3 | 28674 | 6144 | 0.0000 ± 0.0000 | 0.1615 ± 0.0705 | 0.0000 ± 0.0000 | — | 0.0390 ± 0.0004 | -0.0015 ± 0.0026 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=+0.0781 (95% CI ±0.1553), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=+0.0365 (95% CI ±0.0977), p_exact=0.5000 (n=3)
- `engram_tem__vs__random_sparse_etem__raw_top1`: Δ=+0.0365 (95% CI ±0.0896), p_exact=0.2500 (n=3)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=+0.0312 (95% CI ±0.0388), p_exact=0.2500 (n=3)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=+0.0833 (95% CI ±0.1569), p_exact=0.2500 (n=3)
- `engram_tem__vs__vanilla_tem__raw_top1`: Δ=+0.0938 (95% CI ±0.1553), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru_ewc__covered_top1`: Δ=+0.4778 (95% CI ±0.6745), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__covered_top1`: Δ=+0.1778 (95% CI ±0.4168), p_exact=0.5000 (n=3)
- `engram_tem__vs__random_sparse_etem__covered_top1`: Δ=+0.2000 (95% CI ±0.2986), p_exact=0.2500 (n=3)
- `engram_tem__vs__sw_etem__covered_top1`: Δ=+0.1889 (95% CI ±0.0478), p_exact=0.2500 (n=3)
- `engram_tem__vs__transformer_replay__covered_top1`: Δ=+0.4556 (95% CI ±0.6215), p_exact=0.2500 (n=3)
- `engram_tem__vs__vanilla_tem__covered_top1`: Δ=+0.5333 (95% CI ±0.4382), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.0664 (95% CI ±0.0495), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=+0.0268 (95% CI ±0.0521), p_exact=0.2500 (n=3)
- `engram_tem__vs__random_sparse_etem__acc`: Δ=+0.0110 (95% CI ±0.0389), p_exact=0.5000 (n=3)
- `engram_tem__vs__sw_etem__acc`: Δ=+0.0105 (95% CI ±0.0306), p_exact=0.5000 (n=3)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.0637 (95% CI ±0.0349), p_exact=0.2500 (n=3)
- `engram_tem__vs__vanilla_tem__acc`: Δ=+0.0676 (95% CI ±0.0444), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru_ewc__bwt`: Δ=+0.0084 (95% CI ±0.0293), p_exact=0.5000 (n=3)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0348 (95% CI ±0.0758), p_exact=0.5000 (n=3)
- `engram_tem__vs__random_sparse_etem__bwt`: Δ=+0.0102 (95% CI ±0.0612), p_exact=0.5000 (n=3)
- `engram_tem__vs__sw_etem__bwt`: Δ=+0.0003 (95% CI ±0.0896), p_exact=1.0000 (n=3)
- `engram_tem__vs__transformer_replay__bwt`: Δ=+0.0056 (95% CI ±0.0227), p_exact=0.5000 (n=3)
- `engram_tem__vs__vanilla_tem__bwt`: Δ=+0.0037 (95% CI ±0.0267), p_exact=0.5000 (n=3)

## Stage 11 complex grid — doorway strict

Headline key `100|doorway|strict`; n_queries = 64

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 3 | 28674 | 22528 | 0.0052 ± 0.0090 | 0.0000 ± 0.0000 | — | — | 0.1066 ± 0.0180 | 0.0022 ± 0.0134 | reference (Stage 14 full model) |
| gru_ewc | 3 | 31216 | 0 | 0.0052 ± 0.0090 | 0.0000 ± 0.0000 | — | — | 0.0402 ± 0.0022 | -0.0062 ± 0.0054 | reference (Stage 14 full model) |
| hopfield_transformer | 3 | 342962 | 22528 | 0.0104 ± 0.0090 | 0.0000 ± 0.0000 | — | — | 0.0798 ± 0.0172 | -0.0326 ± 0.0172 | reference (Stage 14 full model) |
| random_sparse_etem | 3 | 14410 | 22528 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | — | — | 0.0956 ± 0.0171 | -0.0080 ± 0.0118 | reference (Stage 14 full model) |
| sw_etem | 3 | 14338 | 22528 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | — | — | 0.0961 ± 0.0105 | 0.0018 ± 0.0228 | reference (Stage 14 full model) |
| transformer_replay | 3 | 105968 | 22528 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | — | — | 0.0429 ± 0.0041 | -0.0035 ± 0.0076 | reference (Stage 14 full model) |
| vanilla_tem | 3 | 28674 | 6144 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | — | — | 0.0390 ± 0.0004 | -0.0015 ± 0.0026 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=+0.0000 (95% CI ±0.0388), p_exact=1.0000 (n=3)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=-0.0052 (95% CI ±0.0224), p_exact=1.0000 (n=3)
- `engram_tem__vs__random_sparse_etem__raw_top1`: Δ=+0.0052 (95% CI ±0.0224), p_exact=1.0000 (n=3)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=+0.0052 (95% CI ±0.0224), p_exact=1.0000 (n=3)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=+0.0052 (95% CI ±0.0224), p_exact=1.0000 (n=3)
- `engram_tem__vs__vanilla_tem__raw_top1`: Δ=+0.0052 (95% CI ±0.0224), p_exact=1.0000 (n=3)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.0664 (95% CI ±0.0495), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=+0.0268 (95% CI ±0.0521), p_exact=0.2500 (n=3)
- `engram_tem__vs__random_sparse_etem__acc`: Δ=+0.0110 (95% CI ±0.0389), p_exact=0.5000 (n=3)
- `engram_tem__vs__sw_etem__acc`: Δ=+0.0105 (95% CI ±0.0306), p_exact=0.5000 (n=3)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.0637 (95% CI ±0.0349), p_exact=0.2500 (n=3)
- `engram_tem__vs__vanilla_tem__acc`: Δ=+0.0676 (95% CI ±0.0444), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru_ewc__bwt`: Δ=+0.0084 (95% CI ±0.0293), p_exact=0.5000 (n=3)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0348 (95% CI ±0.0758), p_exact=0.5000 (n=3)
- `engram_tem__vs__random_sparse_etem__bwt`: Δ=+0.0102 (95% CI ±0.0612), p_exact=0.5000 (n=3)
- `engram_tem__vs__sw_etem__bwt`: Δ=+0.0003 (95% CI ±0.0896), p_exact=1.0000 (n=3)
- `engram_tem__vs__transformer_replay__bwt`: Δ=+0.0056 (95% CI ±0.0227), p_exact=0.5000 (n=3)
- `engram_tem__vs__vanilla_tem__bwt`: Δ=+0.0037 (95% CI ±0.0267), p_exact=0.5000 (n=3)

## Stage 12a royal pedigrees

Headline key `100`; n_queries = 1007

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 3 | 32770 | 24576 | 0.0341 ± 0.0099 | 0.0689 ± 0.0196 | 0.3418 ± 0.1517 | — | 0.0337 ± 0.0072 | -0.0284 ± 0.0164 | reference (Stage 14 full model) |
| gru_ewc | 3 | 33280 | 0 | 0.0126 ± 0.0060 | 0.0689 ± 0.0196 | 0.0077 ± 0.0133 | — | 0.0218 ± 0.0067 | -0.0058 ± 0.0045 | reference (Stage 14 full model) |
| hopfield_transformer | 3 | 347074 | 24576 | 0.0467 ± 0.0139 | 0.0689 ± 0.0196 | 0.5960 ± 0.0513 | — | 0.0525 ± 0.0112 | -0.0257 ± 0.0143 | reference (Stage 14 full model) |
| random_sparse_etem | 3 | 18506 | 24576 | 0.0506 ± 0.0224 | 0.0689 ± 0.0196 | 0.6641 ± 0.2271 | — | 0.0525 ± 0.0066 | -0.0325 ± 0.0125 | reference (Stage 14 full model) |
| sw_etem | 3 | 18434 | 24576 | 0.0533 ± 0.0197 | 0.0689 ± 0.0196 | 0.7564 ± 0.1579 | — | 0.0555 ± 0.0139 | -0.0220 ± 0.0070 | reference (Stage 14 full model) |
| transformer_replay | 3 | 108032 | 24576 | 0.0225 ± 0.0216 | 0.0689 ± 0.0196 | 0.0584 ± 0.0508 | — | 0.0208 ± 0.0071 | -0.0294 ± 0.0070 | reference (Stage 14 full model) |
| vanilla_tem | 3 | 32770 | 8192 | 0.0166 ± 0.0023 | 0.0689 ± 0.0196 | 0.0153 ± 0.0049 | — | 0.0131 ± 0.0035 | -0.0527 ± 0.0019 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=+0.0215 (95% CI ±0.0396), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=-0.0126 (95% CI ±0.0294), p_exact=0.2500 (n=3)
- `engram_tem__vs__random_sparse_etem__raw_top1`: Δ=-0.0166 (95% CI ±0.0353), p_exact=0.2500 (n=3)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=-0.0192 (95% CI ±0.0266), p_exact=0.2500 (n=3)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=+0.0116 (95% CI ±0.0657), p_exact=0.7500 (n=3)
- `engram_tem__vs__vanilla_tem__raw_top1`: Δ=+0.0175 (95% CI ±0.0296), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru_ewc__covered_top1`: Δ=+0.3342 (95% CI ±0.3842), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__covered_top1`: Δ=-0.2542 (95% CI ±0.3406), p_exact=0.2500 (n=3)
- `engram_tem__vs__random_sparse_etem__covered_top1`: Δ=-0.3223 (95% CI ±0.2517), p_exact=0.2500 (n=3)
- `engram_tem__vs__sw_etem__covered_top1`: Δ=-0.4145 (95% CI ±0.0281), p_exact=0.2500 (n=3)
- `engram_tem__vs__transformer_replay__covered_top1`: Δ=+0.2834 (95% CI ±0.4945), p_exact=0.2500 (n=3)
- `engram_tem__vs__vanilla_tem__covered_top1`: Δ=+0.3265 (95% CI ±0.3843), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.0119 (95% CI ±0.0042), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=-0.0188 (95% CI ±0.0458), p_exact=0.2500 (n=3)
- `engram_tem__vs__random_sparse_etem__acc`: Δ=-0.0188 (95% CI ±0.0258), p_exact=0.2500 (n=3)
- `engram_tem__vs__sw_etem__acc`: Δ=-0.0218 (95% CI ±0.0451), p_exact=0.2500 (n=3)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.0129 (95% CI ±0.0349), p_exact=0.5000 (n=3)
- `engram_tem__vs__vanilla_tem__acc`: Δ=+0.0206 (95% CI ±0.0098), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru_ewc__bwt`: Δ=-0.0226 (95% CI ±0.0482), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=-0.0027 (95% CI ±0.0384), p_exact=0.7500 (n=3)
- `engram_tem__vs__random_sparse_etem__bwt`: Δ=+0.0041 (95% CI ±0.0682), p_exact=0.7500 (n=3)
- `engram_tem__vs__sw_etem__bwt`: Δ=-0.0064 (95% CI ±0.0539), p_exact=0.7500 (n=3)
- `engram_tem__vs__transformer_replay__bwt`: Δ=+0.0010 (95% CI ±0.0471), p_exact=1.0000 (n=3)
- `engram_tem__vs__vanilla_tem__bwt`: Δ=+0.0243 (95% CI ±0.0361), p_exact=0.2500 (n=3)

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
| engram_tem | 3 | 24578 | 20480 | 0.1042 ± 0.0184 | 0.1968 ± 0.0281 | 0.5179 ± 0.0194 | — | 0.1319 ± 0.0162 | -0.0093 ± 0.0160 | reference (Stage 14 full model) |
| gru_ewc | 3 | 29152 | 0 | 0.0139 ± 0.0069 | 0.1968 ± 0.0281 | 0.0000 ± 0.0000 | — | 0.0123 ± 0.0048 | 0.0028 ± 0.0028 | reference (Stage 14 full model) |
| gru | 3 | 29152 | 0 | 0.0023 ± 0.0040 | 0.1968 ± 0.0281 | 0.0128 ± 0.0222 | — | 0.0100 ± 0.0058 | 0.0074 ± 0.0085 | reference (Stage 14 full model) |
| hopfield_transformer | 3 | 338850 | 20480 | 0.0579 ± 0.0175 | 0.1968 ± 0.0281 | 0.2786 ± 0.1275 | — | 0.0795 ± 0.0210 | -0.0102 ± 0.0239 | reference (Stage 14 full model) |
| sw_etem | 3 | 10242 | 20480 | 0.1019 ± 0.0175 | 0.1968 ± 0.0281 | 0.4922 ± 0.0610 | — | 0.1397 ± 0.0158 | 0.0009 ± 0.0085 | reference (Stage 14 full model) |
| transformer_replay | 3 | 103904 | 20480 | 0.0069 ± 0.0069 | 0.1968 ± 0.0281 | 0.0357 ± 0.0387 | — | 0.0123 ± 0.0035 | 0.0083 ± 0.0073 | reference (Stage 14 full model) |
| transformer | 3 | 103904 | 0 | 0.0069 ± 0.0000 | 0.1968 ± 0.0281 | 0.0128 ± 0.0222 | — | 0.0108 ± 0.0074 | 0.0074 ± 0.0058 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=+0.0903 (95% CI ±0.0598), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru__raw_top1`: Δ=+0.1019 (95% CI ±0.0527), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=+0.0463 (95% CI ±0.0815), p_exact=0.2500 (n=3)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=+0.0023 (95% CI ±0.0199), p_exact=1.0000 (n=3)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=+0.0972 (95% CI ±0.0518), p_exact=0.2500 (n=3)
- `engram_tem__vs__transformer__raw_top1`: Δ=+0.0972 (95% CI ±0.0456), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru_ewc__covered_top1`: Δ=+0.5179 (95% CI ±0.0481), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru__covered_top1`: Δ=+0.5051 (95% CI ±0.0980), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__covered_top1`: Δ=+0.2393 (95% CI ±0.2783), p_exact=0.2500 (n=3)
- `engram_tem__vs__sw_etem__covered_top1`: Δ=+0.0256 (95% CI ±0.1103), p_exact=1.0000 (n=3)
- `engram_tem__vs__transformer_replay__covered_top1`: Δ=+0.4821 (95% CI ±0.1434), p_exact=0.2500 (n=3)
- `engram_tem__vs__transformer__covered_top1`: Δ=+0.5051 (95% CI ±0.0980), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.1196 (95% CI ±0.0347), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru__acc`: Δ=+0.1219 (95% CI ±0.0515), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=+0.0525 (95% CI ±0.0465), p_exact=0.2500 (n=3)
- `engram_tem__vs__sw_etem__acc`: Δ=-0.0077 (95% CI ±0.0145), p_exact=0.2500 (n=3)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.1196 (95% CI ±0.0317), p_exact=0.2500 (n=3)
- `engram_tem__vs__transformer__acc`: Δ=+0.1211 (95% CI ±0.0347), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru_ewc__bwt`: Δ=-0.0120 (95% CI ±0.0404), p_exact=0.5000 (n=3)
- `engram_tem__vs__gru__bwt`: Δ=-0.0167 (95% CI ±0.0602), p_exact=0.5000 (n=3)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0009 (95% CI ±0.0261), p_exact=1.0000 (n=3)
- `engram_tem__vs__sw_etem__bwt`: Δ=-0.0102 (95% CI ±0.0211), p_exact=0.2500 (n=3)
- `engram_tem__vs__transformer_replay__bwt`: Δ=-0.0176 (95% CI ±0.0536), p_exact=0.5000 (n=3)
- `engram_tem__vs__transformer__bwt`: Δ=-0.0167 (95% CI ±0.0316), p_exact=0.2500 (n=3)

## Stage 13 grid (strict)

Headline key `100|strict`; n_queries = 144

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 3 | 24578 | 20480 | 0.0069 ± 0.0069 | 0.0000 ± 0.0000 | — | — | 0.1319 ± 0.0162 | -0.0093 ± 0.0160 | reference (Stage 14 full model) |
| gru_ewc | 3 | 29152 | 0 | 0.0278 ± 0.0184 | 0.0000 ± 0.0000 | — | — | 0.0123 ± 0.0048 | 0.0028 ± 0.0028 | reference (Stage 14 full model) |
| gru | 3 | 29152 | 0 | 0.0093 ± 0.0040 | 0.0000 ± 0.0000 | — | — | 0.0100 ± 0.0058 | 0.0074 ± 0.0085 | reference (Stage 14 full model) |
| hopfield_transformer | 3 | 338850 | 20480 | 0.0023 ± 0.0040 | 0.0000 ± 0.0000 | — | — | 0.0795 ± 0.0210 | -0.0102 ± 0.0239 | reference (Stage 14 full model) |
| sw_etem | 3 | 10242 | 20480 | 0.0023 ± 0.0040 | 0.0000 ± 0.0000 | — | — | 0.1397 ± 0.0158 | 0.0009 ± 0.0085 | reference (Stage 14 full model) |
| transformer_replay | 3 | 103904 | 20480 | 0.0046 ± 0.0080 | 0.0000 ± 0.0000 | — | — | 0.0123 ± 0.0035 | 0.0083 ± 0.0073 | reference (Stage 14 full model) |
| transformer | 3 | 103904 | 0 | 0.0046 ± 0.0040 | 0.0000 ± 0.0000 | — | — | 0.0108 ± 0.0074 | 0.0074 ± 0.0058 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=-0.0208 (95% CI ±0.0622), p_exact=0.5000 (n=3)
- `engram_tem__vs__gru__raw_top1`: Δ=-0.0023 (95% CI ±0.0264), p_exact=1.0000 (n=3)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=+0.0046 (95% CI ±0.0100), p_exact=0.5000 (n=3)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=+0.0046 (95% CI ±0.0100), p_exact=0.5000 (n=3)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=+0.0023 (95% CI ±0.0100), p_exact=1.0000 (n=3)
- `engram_tem__vs__transformer__raw_top1`: Δ=+0.0023 (95% CI ±0.0199), p_exact=1.0000 (n=3)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.1196 (95% CI ±0.0347), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru__acc`: Δ=+0.1219 (95% CI ±0.0515), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=+0.0525 (95% CI ±0.0465), p_exact=0.2500 (n=3)
- `engram_tem__vs__sw_etem__acc`: Δ=-0.0077 (95% CI ±0.0145), p_exact=0.2500 (n=3)
- `engram_tem__vs__transformer_replay__acc`: Δ=+0.1196 (95% CI ±0.0317), p_exact=0.2500 (n=3)
- `engram_tem__vs__transformer__acc`: Δ=+0.1211 (95% CI ±0.0347), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru_ewc__bwt`: Δ=-0.0120 (95% CI ±0.0404), p_exact=0.5000 (n=3)
- `engram_tem__vs__gru__bwt`: Δ=-0.0167 (95% CI ±0.0602), p_exact=0.5000 (n=3)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0009 (95% CI ±0.0261), p_exact=1.0000 (n=3)
- `engram_tem__vs__sw_etem__bwt`: Δ=-0.0102 (95% CI ±0.0211), p_exact=0.2500 (n=3)
- `engram_tem__vs__transformer_replay__bwt`: Δ=-0.0176 (95% CI ±0.0536), p_exact=0.5000 (n=3)
- `engram_tem__vs__transformer__bwt`: Δ=-0.0167 (95% CI ±0.0316), p_exact=0.2500 (n=3)

## Stage 13 WN18RR

Headline key `200|guided`; n_queries = 1627

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| engram_tem | 3 | 98306 | 81920 | 0.0527 ± 0.0082 | 0.0533 ± 0.0050 | 0.4119 ± 0.1172 | — | 0.0462 ± 0.0101 | -0.0113 ± 0.0068 | reference (Stage 14 full model) |
| gru_ewc | 3 | 33280 | 0 | 0.0244 ± 0.0052 | 0.0533 ± 0.0050 | 0.0163 ± 0.0141 | — | 0.0187 ± 0.0042 | -0.0614 ± 0.0253 | reference (Stage 14 full model) |
| gru | 3 | 33280 | 0 | 0.0338 ± 0.0027 | 0.0533 ± 0.0050 | 0.0314 ± 0.0156 | — | 0.0296 ± 0.0035 | -0.0787 ± 0.0278 | reference (Stage 14 full model) |
| hopfield_transformer | 3 | 1218370 | 81920 | 0.0238 ± 0.0009 | 0.0533 ± 0.0050 | 0.0477 ± 0.0266 | — | 0.0191 ± 0.0010 | -0.0739 ± 0.0068 | reference (Stage 14 full model) |
| sw_etem | 3 | 40962 | 81920 | 0.0611 ± 0.0108 | 0.0533 ± 0.0050 | 0.4687 ± 0.0749 | — | 0.0535 ± 0.0095 | -0.0113 ± 0.0016 | reference (Stage 14 full model) |
| transformer_replay | 3 | 108032 | 81920 | 0.0680 ± 0.0196 | 0.0533 ± 0.0050 | 0.0303 ± 0.0159 | — | 0.0593 ± 0.0158 | -0.0162 ± 0.0126 | reference (Stage 14 full model) |
| transformer | 3 | 108032 | 0 | 0.0457 ± 0.0121 | 0.0533 ± 0.0050 | 0.0121 ± 0.0120 | — | 0.0398 ± 0.0127 | -0.0513 ± 0.0411 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `engram_tem__vs__gru_ewc__raw_top1`: Δ=+0.0283 (95% CI ±0.0229), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru__raw_top1`: Δ=+0.0188 (95% CI ±0.0245), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__raw_top1`: Δ=+0.0289 (95% CI ±0.0185), p_exact=0.2500 (n=3)
- `engram_tem__vs__sw_etem__raw_top1`: Δ=-0.0084 (95% CI ±0.0078), p_exact=0.2500 (n=3)
- `engram_tem__vs__transformer_replay__raw_top1`: Δ=-0.0154 (95% CI ±0.0641), p_exact=0.5000 (n=3)
- `engram_tem__vs__transformer__raw_top1`: Δ=+0.0070 (95% CI ±0.0208), p_exact=0.5000 (n=3)
- `engram_tem__vs__gru_ewc__covered_top1`: Δ=+0.3957 (95% CI ±0.3120), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru__covered_top1`: Δ=+0.3805 (95% CI ±0.2810), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__covered_top1`: Δ=+0.3642 (95% CI ±0.3052), p_exact=0.2500 (n=3)
- `engram_tem__vs__sw_etem__covered_top1`: Δ=-0.0567 (95% CI ±0.1351), p_exact=0.5000 (n=3)
- `engram_tem__vs__transformer_replay__covered_top1`: Δ=+0.3817 (95% CI ±0.2517), p_exact=0.2500 (n=3)
- `engram_tem__vs__transformer__covered_top1`: Δ=+0.3998 (95% CI ±0.3184), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru_ewc__acc`: Δ=+0.0275 (95% CI ±0.0266), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru__acc`: Δ=+0.0166 (95% CI ±0.0275), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__acc`: Δ=+0.0271 (95% CI ±0.0226), p_exact=0.2500 (n=3)
- `engram_tem__vs__sw_etem__acc`: Δ=-0.0073 (95% CI ±0.0051), p_exact=0.2500 (n=3)
- `engram_tem__vs__transformer_replay__acc`: Δ=-0.0130 (95% CI ±0.0585), p_exact=0.5000 (n=3)
- `engram_tem__vs__transformer__acc`: Δ=+0.0064 (95% CI ±0.0240), p_exact=0.5000 (n=3)
- `engram_tem__vs__gru_ewc__bwt`: Δ=+0.0501 (95% CI ±0.0797), p_exact=0.2500 (n=3)
- `engram_tem__vs__gru__bwt`: Δ=+0.0674 (95% CI ±0.0572), p_exact=0.2500 (n=3)
- `engram_tem__vs__hopfield_transformer__bwt`: Δ=+0.0627 (95% CI ±0.0321), p_exact=0.2500 (n=3)
- `engram_tem__vs__sw_etem__bwt`: Δ=+0.0001 (95% CI ±0.0207), p_exact=1.0000 (n=3)
- `engram_tem__vs__transformer_replay__bwt`: Δ=+0.0050 (95% CI ±0.0478), p_exact=1.0000 (n=3)
- `engram_tem__vs__transformer__bwt`: Δ=+0.0400 (95% CI ±0.0892), p_exact=0.2500 (n=3)

## Stage 14 family trees

Headline key `100`; n_queries = 144

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| sw_etem_attractor2 | 3 | 20482 | 20480 | 0.1713 ± 0.0145 | 0.6181 ± 0.0318 | 0.2241 ± 0.0189 | 0.0486 ± 0.0139 | 0.1613 ± 0.0094 | -0.1222 ± 0.0227 | reference (Stage 14 full model) |
| sw_etem_attractor3 | 3 | 20482 | 20480 | 0.1713 ± 0.0145 | 0.6181 ± 0.0318 | 0.2241 ± 0.0189 | 0.0486 ± 0.0184 | 0.1613 ± 0.0094 | -0.1222 ± 0.0227 | reference (Stage 14 full model) |
| sw_etem_base | 3 | 20482 | 20480 | 0.1713 ± 0.0145 | 0.6181 ± 0.0318 | 0.2241 ± 0.0189 | 0.0509 ± 0.0212 | 0.1613 ± 0.0094 | -0.1222 ± 0.0227 | reference (Stage 14 full model) |
| sw_etem_combined | 3 | 26946 | 20480 | 0.1713 ± 0.0382 | 0.6181 ± 0.0318 | 0.2018 ± 0.0562 | 0.0509 ± 0.0145 | 0.1096 ± 0.0035 | -0.1333 ± 0.0313 | reference (Stage 14 full model) |
| sw_etem_factorized | 3 | 26946 | 20480 | 0.1690 ± 0.0493 | 0.6181 ± 0.0318 | 0.2417 ± 0.0724 | 0.0440 ± 0.0160 | 0.1620 ± 0.0456 | -0.0370 ± 0.0567 | reference (Stage 14 full model) |
| sw_etem_gk_sparse | 3 | 20482 | 20480 | 0.1713 ± 0.0106 | 0.6181 ± 0.0318 | 0.1832 ± 0.0167 | 0.0370 ± 0.0160 | 0.0849 ± 0.0140 | -0.1991 ± 0.0226 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `sw_etem_attractor2__vs__sw_etem_attractor3__raw_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_base__raw_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_combined__raw_top1`: Δ=-0.0000 (95% CI ±0.1244), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_factorized__raw_top1`: Δ=+0.0023 (95% CI ±0.1405), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__raw_top1`: Δ=+0.0000 (95% CI ±0.0345), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_attractor3__covered_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_base__covered_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_combined__covered_top1`: Δ=+0.0223 (95% CI ±0.1249), p_exact=0.5000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_factorized__covered_top1`: Δ=-0.0176 (95% CI ±0.1417), p_exact=0.7500 (n=3)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__covered_top1`: Δ=+0.0409 (95% CI ±0.0278), p_exact=0.2500 (n=3)
- `sw_etem_attractor2__vs__sw_etem_attractor3__chained_top1`: Δ=+0.0000 (95% CI ±0.0173), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_base__chained_top1`: Δ=-0.0023 (95% CI ±0.0199), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_combined__chained_top1`: Δ=-0.0023 (95% CI ±0.0264), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_factorized__chained_top1`: Δ=+0.0046 (95% CI ±0.0527), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__chained_top1`: Δ=+0.0116 (95% CI ±0.0718), p_exact=0.7500 (n=3)
- `sw_etem_attractor2__vs__sw_etem_attractor3__acc`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_base__acc`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_combined__acc`: Δ=+0.0517 (95% CI ±0.0232), p_exact=0.2500 (n=3)
- `sw_etem_attractor2__vs__sw_etem_factorized__acc`: Δ=-0.0008 (95% CI ±0.1095), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__acc`: Δ=+0.0764 (95% CI ±0.0398), p_exact=0.2500 (n=3)
- `sw_etem_attractor2__vs__sw_etem_attractor3__bwt`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_base__bwt`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_combined__bwt`: Δ=+0.0111 (95% CI ±0.0881), p_exact=0.7500 (n=3)
- `sw_etem_attractor2__vs__sw_etem_factorized__bwt`: Δ=-0.0852 (95% CI ±0.0843), p_exact=0.2500 (n=3)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__bwt`: Δ=+0.0769 (95% CI ±0.0470), p_exact=0.2500 (n=3)

## Stage 14 WN18RR (relation-aware)

Headline key `200`; n_queries = 1627

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| sw_etem_attractor2 | 3 | 229378 | 81920 | 0.0508 ± 0.0150 | 0.0533 ± 0.0050 | 0.4735 ± 0.0973 | 0.0172 ± 0.0093 | 0.0449 ± 0.0124 | -0.0108 ± 0.0061 | reference (Stage 14 full model) |
| sw_etem_attractor3 | 3 | 229378 | 81920 | 0.0508 ± 0.0150 | 0.0533 ± 0.0050 | 0.4735 ± 0.0973 | 0.0193 ± 0.0105 | 0.0449 ± 0.0124 | -0.0108 ± 0.0061 | reference (Stage 14 full model) |
| sw_etem_base | 3 | 229378 | 81920 | 0.0508 ± 0.0150 | 0.0533 ± 0.0050 | 0.4735 ± 0.0973 | 0.0150 ± 0.0043 | 0.0449 ± 0.0124 | -0.0108 ± 0.0061 | reference (Stage 14 full model) |
| sw_etem_combined | 3 | 75202 | 81920 | 0.0498 ± 0.0099 | 0.0533 ± 0.0050 | 0.3923 ± 0.0293 | 0.0223 ± 0.0075 | 0.0431 ± 0.0090 | -0.0112 ± 0.0090 | reference (Stage 14 full model) |
| sw_etem_factorized | 3 | 75202 | 81920 | 0.0529 ± 0.0081 | 0.0533 ± 0.0050 | 0.2415 ± 0.0976 | 0.0193 ± 0.0028 | 0.0465 ± 0.0096 | -0.0038 ± 0.0050 | reference (Stage 14 full model) |
| sw_etem_gk_sparse | 3 | 229378 | 81920 | 0.0664 ± 0.0154 | 0.0533 ± 0.0050 | 0.4541 ± 0.1341 | 0.0113 ± 0.0020 | 0.0569 ± 0.0134 | -0.0049 ± 0.0025 | reference (Stage 14 full model) |

Paired exact permutation tests (same seeds):

- `sw_etem_attractor2__vs__sw_etem_attractor3__raw_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_base__raw_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_combined__raw_top1`: Δ=+0.0010 (95% CI ±0.0156), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_factorized__raw_top1`: Δ=-0.0020 (95% CI ±0.0486), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__raw_top1`: Δ=-0.0156 (95% CI ±0.0072), p_exact=0.2500 (n=3)
- `sw_etem_attractor2__vs__sw_etem_attractor3__covered_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_base__covered_top1`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_combined__covered_top1`: Δ=+0.0812 (95% CI ±0.1691), p_exact=0.2500 (n=3)
- `sw_etem_attractor2__vs__sw_etem_factorized__covered_top1`: Δ=+0.2321 (95% CI ±0.0516), p_exact=0.2500 (n=3)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__covered_top1`: Δ=+0.0194 (95% CI ±0.0922), p_exact=0.7500 (n=3)
- `sw_etem_attractor2__vs__sw_etem_attractor3__chained_top1`: Δ=-0.0020 (95% CI ±0.0064), p_exact=0.5000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_base__chained_top1`: Δ=+0.0023 (95% CI ±0.0123), p_exact=0.7500 (n=3)
- `sw_etem_attractor2__vs__sw_etem_combined__chained_top1`: Δ=-0.0051 (95% CI ±0.0354), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_factorized__chained_top1`: Δ=-0.0020 (95% CI ±0.0299), p_exact=0.7500 (n=3)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__chained_top1`: Δ=+0.0059 (95% CI ±0.0199), p_exact=0.5000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_attractor3__acc`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_base__acc`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_combined__acc`: Δ=+0.0017 (95% CI ±0.0102), p_exact=0.5000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_factorized__acc`: Δ=-0.0016 (95% CI ±0.0441), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__acc`: Δ=-0.0120 (95% CI ±0.0060), p_exact=0.2500 (n=3)
- `sw_etem_attractor2__vs__sw_etem_attractor3__bwt`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_base__bwt`: Δ=+0.0000 (95% CI ±0.0000), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_combined__bwt`: Δ=+0.0004 (95% CI ±0.0358), p_exact=1.0000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_factorized__bwt`: Δ=-0.0070 (95% CI ±0.0218), p_exact=0.5000 (n=3)
- `sw_etem_attractor2__vs__sw_etem_gk_sparse__bwt`: Δ=-0.0059 (95% CI ±0.0143), p_exact=0.2500 (n=3)

## Stage 16 component ablations (WN18RR)

Headline key `200`; n_queries = 1627

| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | Top-1\|cov | Chained | ACC | BWT | Spec / note |
|---|---|---|---|---|---|---|---|---|---|---|
| reference_full | 3 | 229378 | 81920 | 0.0508 ± 0.0150 | 0.0533 ± 0.0050 | 0.4735 ± 0.0973 | 0.0150 ± 0.0043 | 0.0449 ± 0.0124 | -0.0108 ± 0.0061 | reference (Stage 14 full model) |
| budget_hebbian | 3 | 229378 | 81920 | 0.0313 ± 0.0046 | 0.0533 ± 0.0050 | 0.0156 ± 0.0074 | 0.0086 ± 0.0011 | 0.0250 ± 0.0035 | -0.0390 ± 0.0069 | mem=budget_hebbian; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=16 |
| cosine_top1 | 3 | 229378 | 81920 | 0.0537 ± 0.0080 | 0.0533 ± 0.0050 | 0.4977 ± 0.0750 | 0.0088 ± 0.0052 | 0.0479 ± 0.0064 | -0.0070 ± 0.0024 | mem=engram; read=gated; scale=True; alloc=competitive; retr=cosine_top1; rel=full/64; slots=256/topk=16 |
| fixed_blend_0.5 | 1 | 229378 | 81920 | 0.0375 ± 0.0000 | 0.0498 ± 0.0000 | 0.5679 ± 0.0000 | 0.0068 ± 0.0000 | 0.0350 ± 0.0000 | -0.0124 ± 0.0000 | mem=engram; read=constant; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=16 |
| hopfield_all_slots | 3 | 229378 | 81920 | 0.0563 ± 0.0206 | 0.0533 ± 0.0050 | 0.5047 ± 0.0734 | 0.0170 ± 0.0068 | 0.0503 ± 0.0157 | -0.0050 ± 0.0047 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=None |
| hopfield_fifo | 3 | 229378 | 81920 | 0.0860 ± 0.0139 | 0.0533 ± 0.0050 | 0.5201 ± 0.0438 | 0.0301 ± 0.0011 | 0.0835 ± 0.0180 | -0.0004 ± 0.0101 | mem=engram; read=gated; scale=True; alloc=fifo; retr=hopfield; rel=full/64; slots=256/topk=16 |
| no_gate_additive | 3 | 229378 | 81920 | 0.0348 ± 0.0092 | 0.0533 ± 0.0050 | 0.0939 ± 0.0590 | 0.0102 ± 0.0018 | 0.0274 ± 0.0078 | -0.0354 ± 0.0103 | mem=engram; read=fixed; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=16 |
| no_memory | 3 | 229378 | 0 | 0.0311 ± 0.0047 | 0.0533 ± 0.0050 | 0.0156 ± 0.0074 | 0.0086 ± 0.0012 | 0.0248 ± 0.0034 | -0.0393 ± 0.0058 | mem=none; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=16 |
| no_scale_match | 3 | 229378 | 81920 | 0.0440 ± 0.0030 | 0.0533 ± 0.0050 | 0.0313 ± 0.0091 | 0.0082 ± 0.0014 | 0.0337 ± 0.0019 | -0.0528 ± 0.0022 | mem=engram; read=gated; scale=False; alloc=competitive; retr=hopfield; rel=full/64; slots=256/topk=16 |
| rank_128 | 1 | 109442 | 81920 | 0.0652 ± 0.0000 | 0.0498 ± 0.0000 | 0.2593 ± 0.0000 | 0.0344 ± 0.0000 | 0.0585 ± 0.0000 | 0.0059 ± 0.0000 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=factorized/128; slots=256/topk=16 |
| rank_16 | 1 | 49522 | 81920 | 0.0412 ± 0.0000 | 0.0498 ± 0.0000 | 0.2469 ± 0.0000 | 0.0154 ± 0.0000 | 0.0341 ± 0.0000 | -0.0044 ± 0.0000 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=factorized/16; slots=256/topk=16 |
| rank_32 | 1 | 58082 | 81920 | 0.0578 ± 0.0000 | 0.0498 ± 0.0000 | 0.2840 ± 0.0000 | 0.0252 ± 0.0000 | 0.0536 ± 0.0000 | 0.0107 ± 0.0000 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=factorized/32; slots=256/topk=16 |
| rank_8 | 1 | 45242 | 81920 | 0.0332 ± 0.0000 | 0.0498 ± 0.0000 | 0.3333 ± 0.0000 | 0.0135 ± 0.0000 | 0.0275 ± 0.0000 | -0.0100 ± 0.0000 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=factorized/8; slots=256/topk=16 |
| slots_128 | 1 | 229378 | 40960 | 0.0553 ± 0.0000 | 0.0498 ± 0.0000 | 0.5432 ± 0.0000 | 0.0104 ± 0.0000 | 0.0478 ± 0.0000 | -0.0343 ± 0.0000 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=128/topk=8 |
| slots_512 | 1 | 229378 | 163840 | 0.0363 ± 0.0000 | 0.0498 ± 0.0000 | 0.5802 ± 0.0000 | 0.0135 ± 0.0000 | 0.0363 ± 0.0000 | 0.0036 ± 0.0000 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=512/topk=32 |
| slots_64 | 1 | 229378 | 20480 | 0.0455 ± 0.0000 | 0.0498 ± 0.0000 | 0.3951 ± 0.0000 | 0.0104 ± 0.0000 | 0.0395 ± 0.0000 | -0.0336 ± 0.0000 | mem=engram; read=gated; scale=True; alloc=competitive; retr=hopfield; rel=full/64; slots=64/topk=4 |

Paired exact permutation tests (same seeds):

- `reference_full__vs__budget_hebbian__raw_top1`: Δ=+0.0195 (95% CI ±0.0488), p_exact=0.5000 (n=3)
- `reference_full__vs__budget_hebbian__covered_top1`: Δ=+0.4579 (95% CI ±0.2571), p_exact=0.2500 (n=3)
- `reference_full__vs__budget_hebbian__chained_top1`: Δ=+0.0064 (95% CI ±0.0132), p_exact=0.2500 (n=3)
- `reference_full__vs__budget_hebbian__acc`: Δ=+0.0199 (95% CI ±0.0389), p_exact=0.2500 (n=3)
- `reference_full__vs__budget_hebbian__bwt`: Δ=+0.0282 (95% CI ±0.0293), p_exact=0.2500 (n=3)
- `reference_full__vs__cosine_top1__raw_top1`: Δ=-0.0029 (95% CI ±0.0217), p_exact=1.0000 (n=3)
- `reference_full__vs__cosine_top1__covered_top1`: Δ=-0.0242 (95% CI ±0.0791), p_exact=0.5000 (n=3)
- `reference_full__vs__cosine_top1__chained_top1`: Δ=+0.0061 (95% CI ±0.0079), p_exact=0.2500 (n=3)
- `reference_full__vs__cosine_top1__acc`: Δ=-0.0031 (95% CI ±0.0187), p_exact=1.0000 (n=3)
- `reference_full__vs__cosine_top1__bwt`: Δ=-0.0038 (95% CI ±0.0171), p_exact=0.5000 (n=3)
- `reference_full__vs__hopfield_all_slots__raw_top1`: Δ=-0.0055 (95% CI ±0.0172), p_exact=0.2500 (n=3)
- `reference_full__vs__hopfield_all_slots__covered_top1`: Δ=-0.0311 (95% CI ±0.0635), p_exact=0.2500 (n=3)
- `reference_full__vs__hopfield_all_slots__chained_top1`: Δ=-0.0020 (95% CI ±0.0062), p_exact=0.5000 (n=3)
- `reference_full__vs__hopfield_all_slots__acc`: Δ=-0.0054 (95% CI ±0.0104), p_exact=0.2500 (n=3)
- `reference_full__vs__hopfield_all_slots__bwt`: Δ=-0.0058 (95% CI ±0.0059), p_exact=0.2500 (n=3)
- `reference_full__vs__hopfield_fifo__raw_top1`: Δ=-0.0352 (95% CI ±0.0574), p_exact=0.2500 (n=3)
- `reference_full__vs__hopfield_fifo__covered_top1`: Δ=-0.0466 (95% CI ±0.1387), p_exact=0.5000 (n=3)
- `reference_full__vs__hopfield_fifo__chained_top1`: Δ=-0.0152 (95% CI ±0.0113), p_exact=0.2500 (n=3)
- `reference_full__vs__hopfield_fifo__acc`: Δ=-0.0386 (95% CI ±0.0634), p_exact=0.2500 (n=3)
- `reference_full__vs__hopfield_fifo__bwt`: Δ=-0.0104 (95% CI ±0.0134), p_exact=0.2500 (n=3)
- `reference_full__vs__no_gate_additive__raw_top1`: Δ=+0.0160 (95% CI ±0.0592), p_exact=0.5000 (n=3)
- `reference_full__vs__no_gate_additive__covered_top1`: Δ=+0.3797 (95% CI ±0.1169), p_exact=0.2500 (n=3)
- `reference_full__vs__no_gate_additive__chained_top1`: Δ=+0.0047 (95% CI ±0.0075), p_exact=0.2500 (n=3)
- `reference_full__vs__no_gate_additive__acc`: Δ=+0.0175 (95% CI ±0.0485), p_exact=0.5000 (n=3)
- `reference_full__vs__no_gate_additive__bwt`: Δ=+0.0246 (95% CI ±0.0288), p_exact=0.2500 (n=3)
- `reference_full__vs__no_memory__raw_top1`: Δ=+0.0197 (95% CI ±0.0490), p_exact=0.5000 (n=3)
- `reference_full__vs__no_memory__covered_top1`: Δ=+0.4579 (95% CI ±0.2571), p_exact=0.2500 (n=3)
- `reference_full__vs__no_memory__chained_top1`: Δ=+0.0064 (95% CI ±0.0138), p_exact=0.2500 (n=3)
- `reference_full__vs__no_memory__acc`: Δ=+0.0201 (95% CI ±0.0388), p_exact=0.2500 (n=3)
- `reference_full__vs__no_memory__bwt`: Δ=+0.0285 (95% CI ±0.0288), p_exact=0.2500 (n=3)
- `reference_full__vs__no_scale_match__raw_top1`: Δ=+0.0068 (95% CI ±0.0401), p_exact=0.5000 (n=3)
- `reference_full__vs__no_scale_match__covered_top1`: Δ=+0.4422 (95% CI ±0.2429), p_exact=0.2500 (n=3)
- `reference_full__vs__no_scale_match__chained_top1`: Δ=+0.0068 (95% CI ±0.0140), p_exact=0.2500 (n=3)
- `reference_full__vs__no_scale_match__acc`: Δ=+0.0112 (95% CI ±0.0316), p_exact=0.5000 (n=3)
- `reference_full__vs__no_scale_match__bwt`: Δ=+0.0419 (95% CI ±0.0150), p_exact=0.2500 (n=3)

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
| sw_etem | TEMCore | 0.940 | 0.315 | 98,306 | 40,962 | 264,967 | 81,920 | 0.464 | 2156.4 | 63.7 | 358.4 | 0.358 |
| random_sparse_etem | TEMCore | 0.940 | 0.315 | 98,306 | 41,018 | 264,967 | 82,032 | 0.475 | 2105.4 | 62.6 | 346.1 | 0.370 |
| dense_engram_tem | TEMCore | 0.940 | 0.315 | 98,306 | 98,306 | 264,967 | 196,608 | 0.462 | 2163.1 | 59.9 | 334.4 | 0.331 |
| dense_vanilla_tem | TEMCore | 0.688 | 0.062 | 98,306 | 98,306 | 295,879 | 196,608 | 0.303 | 3299.0 | 69.8 | 51.7 | 0.335 |
| gru | GRUBaseline | 0.127 | 0.000 | 33,280 | 33,280 | 16,384 | — | 0.075 | 13264.9 | — | — | — |
| transformer | TransformerBaseline | 0.412 | 0.000 | 108,032 | 108,032 | 16,384 | — | 0.012 | 86165.6 | — | — | — |
| hopfield_transformer | HopfieldTransformer | 4.962 | 0.315 | 1,218,370 | 1,218,370 | 68,103 | 196,608 | 1.023 | 977.2 | — | — | 1.406 |
| rel_full | TEMCore | 6.690 | 0.315 | 1,605,634 | 229,378 | 264,967 | 81,920 | 0.487 | 2054.0 | 60.7 | 327.0 | 0.358 |
| rel_factorized_r8 | TEMCore | 0.956 | 0.315 | 102,586 | 45,242 | 1,315,591 | 81,920 | 0.477 | 2096.3 | 58.5 | 324.8 | 0.342 |
| rel_factorized_r16 | TEMCore | 0.972 | 0.315 | 106,866 | 49,522 | 2,366,215 | 81,920 | 0.481 | 2080.6 | 58.7 | 330.4 | 0.348 |
| rel_factorized_r32 | TEMCore | 1.005 | 0.315 | 115,426 | 58,082 | 4,467,463 | 81,920 | 0.495 | 2020.1 | 60.8 | 336.9 | 0.438 |
| rel_factorized_r64 | TEMCore | 1.070 | 0.315 | 132,546 | 75,202 | 8,669,959 | 81,920 | 0.513 | 1947.7 | 60.2 | 333.3 | 0.350 |
| rel_factorized_r128 | TEMCore | 1.201 | 0.315 | 166,786 | 109,442 | 17,074,951 | 81,920 | 0.500 | 2001.0 | 61.8 | 339.1 | 0.363 |
| rel_factorized_r64_random | TEMCore | 1.070 | 0.315 | 132,546 | 75,258 | 8,669,959 | 82,032 | 0.501 | 1996.1 | 59.1 | 330.8 | 0.353 |

Note: the current dense PyTorch implementation stores `W_a` as a dense masked tensor and materialises the factorized `W_r` per step, so active parameters and analytic active-arithmetic FLOPs are capacity/lower-bound metrics rather than achieved costs; stored MB and implemented FLOPs/latency are actual costs. `Impl FLOPs` counts matrix products and elementwise arithmetic observed on the forward pass (multiply-add = 2 FLOPs).

## Seed coverage by stage

| Stage | Seeds available |
|---|---|
| stage10_wn18rr | 42, 43, 44, 45, 46 |
| stage11_complex_grid | 42, 43, 44 |
| stage12a_royal_pedigrees | 42, 43, 44 |
| stage12b_fb15k237 | 42, 43, 44, 45, 46 |
| stage13_continual_baselines | 42, 43, 44 |
| stage14_tem_variations | 42, 43, 44 |
| stage16_component_ablations | 42, 43, 44 |
