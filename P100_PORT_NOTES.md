# Strata v0.2.40 + P100 (sm_60) port + local Qwen4 mods

This tree is a snapshot of Strata v0.2.40 (`715c2c3b1`) with the P100/sm_60 kernel port from the
v0.2.35 line and the local Qwen4 top-16 / loop / ncx mods carried over.

## Included commits (on top of `715c2c3b1`)

- `c98b0cd09` — port P100 sm60 kernels to v0.2.35 (cherry-pick of `a402cf2c2`)
- `40b7e66df` — iq_kernels: close the HIP WMMA guard (cherry-pick of `de27b9691`)
- `a76db802a` — qsa_select: return true from the sm60 HFMA2 branch of scores_dx_launch (v40 returns bool)
- `e39cd2c10` — local top-16 routing, loop adapter and sm60 ncx trunk mods

## What changed vs. vanilla v0.2.40

- P100/sm60: adds `engine/src/kernels/cuda/kq_dense_sm60.cuh`,
  `engine/src/kernels/cuda/kq_expert_sm60.cuh`, CPU q6k/q8 AVX2 multi-token kernels, and the
  sm60 hooks in `iq_kernels.cu`, `native_mmvq.cu`, `fused_gr.cu`, `qsa_select.cu`,
  `qsa_decode_attn.cu`, `qsa_attn_sm60.cuh`, `q8_sm60.cuh`, `gemm.cu`.
- Local Qwen4 mods: top-16 expert routing with `token_alpha` calibration
  (`q4_lite.hpp`, `generate.cpp`, `router_top10.cu`, `prefill/kernels.cu`, `native_moe.cu`,
  `peer_experts.cpp`, `remote_experts.cpp`, `q4_moe.cu`), loop adapter updates, and the
  NemoChonk `ncx_main.cu` FP16 trunk tweak.
- No model weights, packs, MTP, PLE n-gram tables, or compiled binaries are stored here.

## Conflict-resolution notes (v0.2.35 patch -> v0.2.40)

- `native_head.cpp`: kept the v0.2.35 `native_q8_0_inplace_enabled()` check.
- `kq_avx2.cpp` / `kq_dots_avx2.*`: kept v40 Zen3 dispatch and added the Q8_0 row helpers.
- `dot_avx2.cpp` / `gemm.cu`: kept v0.2.40's implementations; removed duplicate P100 definitions
  introduced by the patch (v40 already carries its own sm60 hgemm path).
- `q8_sm60.cuh`, `qsa_attn_sm60.cuh`, `qsa_decode_attn.cu`: took the v0.2.40 versions (they already
  contain the new P100/hybrid hooks). The old v0.2.35-only P100 q8 / attention variants are not kept.
- `qsa_select.cu`: fixed `scores_dx_launch()` returning `true` from the HFMA2 branch.

## Build

Tested with CUDA 12.6 on Linux x86-64, `CMAKE_CUDA_ARCHITECTURES=60;75`,
`STRATA_EXPERIMENTAL_SM60=ON`, `STRATA_GEOMETRY=q4_lite`, `STRATA_NATIVE_EXPERTS=ON`,
`STRATA_BUILD_TESTS=OFF`:

```sh
cmake -S engine -B build-sm60 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES="60;75" \
  -DSTRATA_GEOMETRY=q4_lite
ninja -C build-sm60 -j 6 strata
```

## Validation done

- Build succeeded (binary `build-sm60/strata`, 285 MB).
- Server start on P100 + CMP 40HX: `/health` OK, `images: true`, split 14, loop off, MTP on.
- Short generation sanity: `2+2` -> `4`, 41.5 tok/s.
- No long-context / numerical parity / performance regression run.
