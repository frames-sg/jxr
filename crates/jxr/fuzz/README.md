# JPEG XR fuzzing

| Target | Checks |
| --- | --- |
| `parse_and_decode` | Raw T.832 and Annex-A parsing and bounded CPU decodes at full, quarter, and sixteenth scale. |
| `typed_batch` | For known Annex-A formats, compare owned output, caller-provided typed storage, and a duplicate native batch. |
| `cuda_plan` | Check the coefficient handoff, CUDA ABI, geometry, crop, overlap, and resource limits before runtime discovery or submission. No toolkit or driver required. |
| `encode_roundtrip` | Encode twice and check determinism, readability, dimensions, and sample fidelity. |

The harness accepts expected syntax, truncation, resource-limit, and
unsupported-format errors. Panics, aborts, sanitizer findings, and mismatched
output fail.

`encode_roundtrip` covers every declared pixel format and tight or padded
images up to 64 × 64. It varies samples, quantizers or quality, overlap,
bands, flexbits trimming, tiles, alpha mode, chroma sampling, direct CMYK,
shift bits, and float precision.

Each request must return a file or a classified error. An internal invariant
failure always fails the run. Plain lossless requests for declared formats
must succeed. Every file must parse with the source dimensions and decode on
CPU in the original format.

Check color and alpha separately. Representable samples must match with
lossless quantizers, all bands, no trimming, and no encoder chroma
subsampling. Float images must survive a second encode.

Run from this directory with a nightly toolchain and `cargo-fuzz`:

```sh
cargo fuzz run parse_and_decode
cargo fuzz run typed_batch
cargo fuzz run cuda_plan
cargo fuzz run encode_roundtrip -- -max_len=256
```

Use the harness in `src/` without a fuzzing engine. `cargo test` covers
declared formats, flat power-of-two images, and a fixed pseudorandom sequence.
It lists the first input for each distinct finding.

```sh
cargo test --release
JXR_FUZZ_CASES=300000 JXR_FUZZ_SEED=7 cargo test --release pseudo_random
JXR_FUZZ_INPUTS=artifacts/encode_roundtrip cargo test --release saved_inputs
```

The last form replays saved inputs, a corpus, or fuzzing artifacts.

Supply licensed T.834 inputs locally. The repository excludes official
vectors.
