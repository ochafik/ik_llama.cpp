# ggml conv_3d / im2col_3d port status

Branch: `ggml-conv3d-port` (off `video-conv3d-cpp`).

## Done

- Step 1 (`08c7c5436`) - `GGML_OP_IM2COL_3D` + `GGML_OP_CONV_3D` enum entries,
  `ggml_im2col_3d` / `ggml_conv_3d` / `ggml_conv_3d_direct` public API, op-name +
  op-symbol tables, `GGML_OP_COUNT` bump 102 -> 104.
- Step 2 (`676de2dde`) - factory functions in `ggml/src/ggml.c`.
- Step 3 (`e2dffc832`) - CPU kernels in `ggml/src/ggml.c`
  (`ggml_compute_forward_im2col_3d`, `ggml_compute_forward_conv_3d`) +
  dispatch + n_tasks + wsize wiring.
- Step 4 (`58dd05c44`) - Metal `kernel_conv_3d` (f32/f16 weights) in
  `ggml/src/ggml-metal.metal` + host-side dispatch in `ggml/src/ggml-metal.m` +
  `supports_op` arm.
- Step 5 (`8ca2722c7`) - `tests/test-conv3d.cpp`: builds a small Conv3D twice
  (CPU backend and Metal backend) and compares element-wise. PASS with
  max_abs_diff = 4.77e-7, max_rel_diff = 2.37e-6 (M2 Max).

## Deviations from mainline

- **Single enum for both `_direct` and composed conv_3d**. Mainline reuses
  `GGML_OP_CONV_3D` for both code paths: `ggml_conv_3d` composes via
  `ggml_im2col_3d + ggml_mul_mat` (the resulting tensor never has
  `op == GGML_OP_CONV_3D`), and only `ggml_conv_3d_direct` actually sets
  `result->op = GGML_OP_CONV_3D`. We follow that design rather than adding a
  separate `GGML_OP_CONV_3D_DIRECT` enum. The task brief lists three enums; we
  added only two and the dispatch / kernel coverage is exactly mainline's
  (`/Users/ochafik/github/llama.cpp-video-conv3d/ggml/src/ggml.c:4858`).

- **CPU adaptations from mainline `ggml-cpu/ops.cpp:6450-6976`**:
  - `params->threadpool` -> `params->shared` (ik_llama's compute-params shape).
  - `ggml_get_type_traits(t)` -> `&type_traits[t]`.
  - `std::min` -> `MIN`.
  - `GGML_CPU_FP32_TO_FP16` -> `GGML_FP32_TO_FP16`.
  - Reuses the existing `ggml_call_mul_mat` helper at `ggml.c:20585` (already
    present for the CONV_2D port). Same shape as mainline's helper.
  - Added the same `bool is_node = ...; if (a->grad || b->grad) { GGML_ABORT(); }`
    grad-tracking stub the existing `ggml_im2col` / `ggml_conv_2d` factories
    use - mainline's mainline ops don't have this because mainline has dropped
    the legacy auto-grad path.

- **Metal adaptations from mainline
  `ggml-metal/ggml-metal-ops.cpp:3721-3789` and `ggml-metal.metal:5092-5180`**:
  - mainline's `ggml-metal-impl.h` is monolithic in ik_llama; the
    `ggml_metal_kargs_conv_3d` struct is defined inline in the dispatch case in
    `ggml-metal.m` and a second time in `ggml-metal.metal` (same layout).
  - mainline uses a JIT-pipeline resolver
    (`ggml_metal_library_get_pipeline_conv_3d`); ik_llama uses the static
    `GGML_METAL_KERNEL_TYPE_*` table with `GGML_METAL_ADD_KERNEL`. Added
    `CONV_3D_F32_F32` and `CONV_3D_F16_F32` entries.
  - Same threadgroup geometry: 32-wide SIMD x OC x N, spatial volume packed
    into Grid.X.

- **Test driver caveat**: `ggml_backend_metal_init()` in ik_llama leaves
  `ctx->encode_async = nil`, and `graph_compute` then segfaults at offset 0x10.
  The test explicitly calls `ggml_backend_metal_set_n_cb(mtl, 1)` after init,
  which is the only thing that initializes the encode block. Mainline has a
  different metal backend layout and is unaffected. The same workaround exists
  in `examples/llava/clip.cpp` and `src/llama.cpp` of ik_llama.

## Not done (skipped per task brief Step 6)

- vlib-video Conv3D encoder mode. The pair2d path remains the working video
  encoder. Wiring real `ggml_conv_3d_direct` into clip.cpp would require:
  - Per-arch (qwen2vl, qwen2_5vl, qwen3vl) packing of `patch_embeddings_0` and
    `patch_embeddings_1` into a single 5D weight at model load.
  - A new branch in clip's `build_graph` that uses `ggml_conv_3d_direct` on the
    packed weight instead of two `ggml_conv_2d` calls.
  - An optional cgraph param to select pair2d-vs-conv3d at runtime.

  This is the right next step but is invasive (touches per-arch clip loading
  code). The op is fully functional and validated on Metal so the work is
  ready to be picked up.

## Build / test commands

```
cmake -B build -DGGML_METAL=ON -DLLAMA_CURL=OFF -DGGML_BLAS=OFF
cmake --build build --target ggml -j8
cmake --build build --target test-conv3d -j8
./build/bin/test-conv3d         # or: cd build && ctest -R test-conv3d
```
