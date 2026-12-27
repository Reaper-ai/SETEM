# Efficiency report (verified measurements)

Device: NVIDIA GeForce RTX 4050 Laptop GPU; seed 42; active measurements from `results/stage19_efficiency/efficiency.json`.

## Methodology

- **Stored MB** = parameters + buffers + memory tensors actually allocated by the PyTorch implementation.
- **Total / active parameters** = all `nn.Parameter` elements vs non-deleted entries under the sparse mask (capacity metric).
- **Impl FLOPs/step** = observed matrix products and elementwise ops on one forward pass (multiply-add = 2 FLOPs), counted via `TorchDispatchMode`.
- **Analytic active FLOPs/step** = lower bound for a true sparse kernel (`2 × active W_a entries`), not achieved by the dense masked implementation.
- **Query latency / throughput / retrieval / update cost** = CUDA-synchronised repeated timings after warm-up.

## Results

| Model | Stored MB | Total params | Active params | Impl FLOPs/step | Analytic active FLOPs | Query ms | Steps/s | Retrieval $\mu$s | Update $\mu$s | Train s/epoch |
|---|---|---|---|---|---|---|---|---|---|---|
| `sw_etem` | 0.940 | 98,306 | 40,962 | 264,967 | 81,920 | 0.464 | 2156 | 63.7 | 358.4 | 0.358 |
| `random_sparse_etem` | 0.940 | 98,306 | 41,018 | 264,967 | 82,032 | 0.475 | 2105 | 62.6 | 346.1 | 0.370 |
| `dense_engram_tem` | 0.940 | 98,306 | 98,306 | 264,967 | 196,608 | 0.462 | 2163 | 59.9 | 334.4 | 0.331 |
| `dense_vanilla_tem` | 0.688 | 98,306 | 98,306 | 295,879 | 196,608 | 0.303 | 3299 | 69.8 | 51.7 | 0.335 |
| `gru` | 0.127 | 33,280 | 33,280 | 16,384 | --- | 0.075 | 13265 | --- | --- | --- |
| `transformer` | 0.412 | 108,032 | 108,032 | --- | --- | 0.012 | 86166 | --- | --- | --- |
| `hopfield_transformer` | 4.962 | 1,218,370 | 1,218,370 | 68,103 | 196,608 | 1.023 | 977 | --- | --- | 1.406 |
| `rel_full` | 6.690 | 1,605,634 | 229,378 | 264,967 | 81,920 | 0.487 | 2054 | 60.7 | 327.0 | 0.358 |
| `rel_factorized_r8` | 0.956 | 102,586 | 45,242 | 1,315,591 | 81,920 | 0.477 | 2096 | 58.5 | 324.8 | 0.342 |
| `rel_factorized_r16` | 0.972 | 106,866 | 49,522 | 2,366,215 | 81,920 | 0.481 | 2081 | 58.7 | 330.4 | 0.348 |
| `rel_factorized_r32` | 1.005 | 115,426 | 58,082 | 4,467,463 | 81,920 | 0.495 | 2020 | 60.8 | 336.9 | 0.438 |
| `rel_factorized_r64` | 1.070 | 132,546 | 75,202 | 8,669,959 | 81,920 | 0.513 | 1948 | 60.2 | 333.3 | 0.350 |
| `rel_factorized_r128` | 1.201 | 166,786 | 109,442 | 17,074,951 | 81,920 | 0.500 | 2001 | 61.8 | 339.1 | 0.363 |
| `rel_factorized_r64_random` | 1.070 | 132,546 | 75,258 | 8,669,959 | 82,032 | 0.501 | 1996 | 59.1 | 330.8 | 0.353 |

## Interpretation and caveats

1. The current implementation stores $W_a$ as a **dense masked tensor** and materialises the factorised $W_r$ per step. Active parameters and analytic active FLOPs therefore describe *capacity/lower-bound arithmetic*, not achieved runtime savings.
2. Sparse and dense masked TEM arms have nearly identical stored MB and measured query latency: the mask saves parameters in the accounting, not FLOPs or memory in this implementation.
3. Factorised relation pathways reduce stored parameters/MB substantially (e.g. `rel_factorized_r8` 0.956 MB vs `rel_full` 6.690 MB), but materialising $W_r$ per step raises measured FLOPs with rank while latency changes only modestly.
4. Memory-capacity sweep (`cap_slots_*`) separates the cost of the episodic bank from the recurrent operator.
5. All timings are single-seed, single-device measurements; no across-device or multi-seed latency CI is claimed.
