# Efficiency report (verified measurements)

Device: NVIDIA GeForce RTX 4050 Laptop GPU; 5 seeds [42, 43, 44, 45, 46]; mean $\pm$ SD from `results/stage19_efficiency/efficiency.json`.

## Methodology

- **Stored MB** = parameters + buffers + memory tensors actually allocated by the PyTorch implementation.
- **Total / active parameters** = all `nn.Parameter` elements vs non-deleted entries under the sparse mask (capacity metric).
- **Impl FLOPs/step** = observed matrix products and elementwise ops on one forward pass (multiply-add = 2 FLOPs), counted via `TorchDispatchMode`.
- **Analytic active FLOPs/step** = lower bound for a true sparse kernel (`2 × active W_a entries`), not achieved by the dense masked implementation.
- **Query latency / throughput / retrieval / update cost** = CUDA-synchronised repeated timings after warm-up.

## Results

| Model | Stored MB | Total params | Active params | Impl FLOPs/step | Analytic active FLOPs | Query ms | Steps/s | Retrieval $\mu$s | Update $\mu$s | Train s/epoch |
|---|---|---|---|---|---|---|---|---|---|---|
| `cap_slots_1024` | 1.884$\pm$0.000 | 98306 | 40962 | 264967 | 81920 | 0.427$\pm$0.001 | 2344 | 55.4$\pm$0.2 | 306.3$\pm$0.7 | 0.337$\pm$0.010 |
| `cap_slots_128` | 0.782$\pm$0.000 | 98306 | 40962 | 264967 | 81920 | 0.429$\pm$0.003 | 2332 | 55.1$\pm$0.3 | 305.6$\pm$0.4 | 0.327$\pm$0.002 |
| `cap_slots_256` | 0.940$\pm$0.000 | 98306 | 40962 | 264967 | 81920 | 0.424$\pm$0.002 | 2358 | 55.0$\pm$0.1 | 306.1$\pm$3.9 | 0.341$\pm$0.018 |
| `cap_slots_512` | 1.254$\pm$0.000 | 98306 | 40962 | 264967 | 81920 | 0.429$\pm$0.011 | 2332 | 55.1$\pm$0.4 | 305.3$\pm$1.8 | 0.331$\pm$0.003 |
| `cap_slots_64` | 0.704$\pm$0.000 | 98306 | 40962 | 264967 | 81920 | 0.433$\pm$0.003 | 2310 | 55.4$\pm$0.6 | 306.1$\pm$2.2 | 0.334$\pm$0.005 |
| `dense_engram_tem` | 0.940$\pm$0.000 | 98306 | 98306 | 264967 | 196608 | 0.444$\pm$0.032 | 2260 | 55.9$\pm$1.2 | 306.1$\pm$5.4 | 0.325$\pm$0.003 |
| `dense_vanilla_tem` | 0.688$\pm$0.000 | 98306 | 98306 | 295879 | 196608 | 0.298$\pm$0.004 | 3356 | 67.2$\pm$0.6 | 49.2$\pm$0.2 | 0.320$\pm$0.004 |
| `gru` | 0.127$\pm$0.000 | 33280 | 33280 | 16384 | --- | --- | 13827 | --- | --- | --- |
| `hopfield_transformer` | 4.962$\pm$0.000 | 1218370 | 1218370 | 68103 | 196608 | 0.988$\pm$0.014 | 1012 | --- | --- | 1.318$\pm$0.705 |
| `random_sparse_etem` | 0.940$\pm$0.000 | 98306 | 41018 | 264967 | 82032 | 0.431$\pm$0.003 | 2318 | 55.4$\pm$0.3 | 305.3$\pm$3.8 | 0.341$\pm$0.035 |
| `rel_factorized_r128` | 1.201$\pm$0.000 | 166786 | 109442 | 17074951 | 81920 | 0.466$\pm$0.005 | 2146 | 55.6$\pm$0.5 | 306.5$\pm$1.3 | 0.328$\pm$0.003 |
| `rel_factorized_r16` | 0.972$\pm$0.000 | 106866 | 49522 | 2366215 | 81920 | 0.457$\pm$0.004 | 2189 | 57.4$\pm$6.1 | 302.8$\pm$2.8 | 0.330$\pm$0.007 |
| `rel_factorized_r32` | 1.005$\pm$0.000 | 115426 | 58082 | 4467463 | 81920 | 0.454$\pm$0.003 | 2201 | 55.1$\pm$0.4 | 305.4$\pm$2.3 | 0.330$\pm$0.003 |
| `rel_factorized_r64` | 1.070$\pm$0.000 | 132546 | 75202 | 8669959 | 81920 | 0.463$\pm$0.004 | 2161 | 55.2$\pm$0.2 | 304.7$\pm$1.9 | 0.331$\pm$0.003 |
| `rel_factorized_r64_random` | 1.070$\pm$0.000 | 132546 | 75258 | 8669959 | 82032 | 0.457$\pm$0.006 | 2189 | 55.3$\pm$0.1 | 306.9$\pm$1.0 | 0.331$\pm$0.005 |
| `rel_factorized_r8` | 0.956$\pm$0.000 | 102586 | 45242 | 1315591 | 81920 | 0.456$\pm$0.009 | 2192 | 55.0$\pm$0.4 | 304.1$\pm$1.1 | 0.331$\pm$0.005 |
| `rel_full` | 6.690$\pm$0.000 | 1605634 | 229378 | 264967 | 81920 | 0.439$\pm$0.006 | 2276 | 56.0$\pm$0.7 | 307.6$\pm$4.3 | 0.328$\pm$0.004 |
| `sw_etem` | 0.940$\pm$0.000 | 98306 | 40962 | 264967 | 81920 | 0.431$\pm$0.004 | 2321 | 54.8$\pm$0.2 | 301.3$\pm$2.2 | 0.320$\pm$0.007 |
| `transformer` | 0.412$\pm$0.000 | 108032 | 108032 | --- | --- | --- | 92202 | --- | --- | --- |

## Interpretation and caveats

1. The current implementation stores $W_a$ as a **dense masked tensor** and materialises the factorised $W_r$ per step. Active parameters and analytic active FLOPs therefore describe *capacity/lower-bound arithmetic*, not achieved runtime savings.
2. Sparse and dense masked TEM arms have nearly identical stored MB and measured query latency: the mask saves parameters in the accounting, not FLOPs or memory in this implementation.
3. Factorised relation pathways reduce stored parameters/MB substantially (e.g. `rel_factorized_r8` 0.956 MB vs `rel_full` 6.690 MB), but materialising $W_r$ per step raises measured FLOPs with rank while latency changes only modestly.
4. Memory-capacity sweep (`cap_slots_*`) separates the cost of the episodic bank from the recurrent operator.
5. All timings are mean $\pm$ SD over five seeds on one device; no across-device CI is claimed.
