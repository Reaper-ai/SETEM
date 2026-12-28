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
| `sw_etem` | 0.940 | 98,306 | 40,962 | 264,967 | 81,920 | 0.418 | 2391 | 57.4 | 295.6 | 0.328 |
| `random_sparse_etem` | 0.940 | 98,306 | 41,018 | 264,967 | 82,032 | 0.416 | 2402 | 57.3 | 296.3 | 0.321 |
| `dense_engram_tem` | 0.940 | 98,306 | 98,306 | 264,967 | 196,608 | 0.415 | 2411 | 73.7 | 302.1 | 0.330 |
| `dense_vanilla_tem` | 0.688 | 98,306 | 98,306 | 295,879 | 196,608 | 0.295 | 3389 | 70.7 | 51.5 | 0.340 |
| `gru` | 0.127 | 33,280 | 33,280 | 16,384 | --- | 0.074 | 13595 | --- | --- | --- |
| `transformer` | 0.412 | 108,032 | 108,032 | --- | --- | 0.011 | 90050 | --- | --- | --- |
| `hopfield_transformer` | 4.962 | 1,218,370 | 1,218,370 | 68,103 | 196,608 | 0.970 | 1031 | --- | --- | 1.278 |
| `rel_full` | 6.690 | 1,605,634 | 229,378 | 264,967 | 81,920 | 0.424 | 2359 | 57.4 | 297.4 | 0.336 |
| `rel_factorized_r8` | 0.956 | 102,586 | 45,242 | 1,315,591 | 81,920 | 0.432 | 2317 | 57.5 | 296.2 | 0.333 |
| `rel_factorized_r16` | 0.972 | 106,866 | 49,522 | 2,366,215 | 81,920 | 0.441 | 2266 | 57.8 | 296.2 | 0.330 |
| `rel_factorized_r32` | 1.005 | 115,426 | 58,082 | 4,467,463 | 81,920 | 0.436 | 2296 | 57.6 | 298.7 | 0.328 |
| `rel_factorized_r64` | 1.070 | 132,546 | 75,202 | 8,669,959 | 81,920 | 0.444 | 2254 | 58.1 | 297.6 | 0.332 |
| `rel_factorized_r128` | 1.201 | 166,786 | 109,442 | 17,074,951 | 81,920 | 0.441 | 2266 | 58.1 | 297.9 | 0.333 |
| `rel_factorized_r64_random` | 1.070 | 132,546 | 75,258 | 8,669,959 | 82,032 | 0.445 | 2248 | 59.7 | 306.8 | 0.335 |
| `cap_slots_64` | 0.704 | 98,306 | 40,962 | 264,967 | 81,920 | 0.413 | 2421 | 57.3 | 296.7 | 0.326 |
| `cap_slots_128` | 0.782 | 98,306 | 40,962 | 264,967 | 81,920 | 0.422 | 2371 | 59.5 | 319.6 | 0.336 |
| `cap_slots_256` | 0.940 | 98,306 | 40,962 | 264,967 | 81,920 | 0.418 | 2393 | 57.5 | 297.3 | 0.326 |
| `cap_slots_512` | 1.254 | 98,306 | 40,962 | 264,967 | 81,920 | 0.413 | 2424 | 58.0 | 299.7 | 0.338 |
| `cap_slots_1024` | 1.884 | 98,306 | 40,962 | 264,967 | 81,920 | 0.411 | 2433 | 58.1 | 301.6 | 0.341 |

## Interpretation and caveats

1. The current implementation stores $W_a$ as a **dense masked tensor** and materialises the factorised $W_r$ per step. Active parameters and analytic active FLOPs therefore describe *capacity/lower-bound arithmetic*, not achieved runtime savings.
2. Sparse and dense masked TEM arms have nearly identical stored MB and measured query latency: the mask saves parameters in the accounting, not FLOPs or memory in this implementation.
3. Factorised relation pathways reduce stored parameters/MB substantially (e.g. `rel_factorized_r8` 0.956 MB vs `rel_full` 6.690 MB), but materialising $W_r$ per step raises measured FLOPs with rank while latency changes only modestly.
4. Memory-capacity sweep (`cap_slots_*`) separates the cost of the episodic bank from the recurrent operator.
5. All timings are single-seed, single-device measurements; no across-device or multi-seed latency CI is claimed.
