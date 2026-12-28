# Releasing JXR

The public repository is https://github.com/frames-sg/jxr. Crates use exact versions for dependencies within JXR. The workspace version
is the initial baseline; package-level patch versions are used for focused fixes.
`jxr-test-support` and downloaded reference corpora are not published.

Run the CI checks from `.github/workflows/ci.yml`, then the external CPU oracle:

```sh
cargo run -p jxr-test-support --bin jxr-t834 -- --backend cpu
```

Publish only changed packages and their exact-version dependents. Do not
republish unchanged package versions that already exist on crates.io. Use this
dependency order, first running `cargo publish -p NAME --dry-run` and then
`cargo publish -p NAME` after reviewing the package contents:

1. jxr-math
2. jxr-core
3. jxr-native
4. jxr-metal
5. jxr-cuda
6. jxr
7. jxr-image
8. jxr-mpsgraph

Optional dependencies must also exist in the registry before publishing the
facade. The default `jxr` feature set remains CPU-only. CUDA hardware correctness
requires the separate hardware workflow and is not implied by a successful
all-feature compilation or tests on a Mac.

For the initial 0.1.0 release on 2026-09-04, local formatting, all-feature Clippy,
all-feature workspace tests and documentation passed on aarch64 macOS with Rust
1.96. The T.834/T.835 CPU comparison passed 517 in-scope cases; 179 cases were
outside the declared scope, with zero failures and zero harness-unsupported
cases. This is differential evidence, not a claim of complete conformance.

The 0.1.1 patches for `jxr-metal` and `jxr` make non-macOS Metal stubs pass
all-target Clippy without changing the ownership contract or decode behavior.
The patch was checked locally on macOS and with Clippy targeting x86_64 Linux.

## 0.1.2 patch release

This patch set publishes the shared CPU-side device reconstruction plans
used by Metal and CUDA, and the MPSGraph submission lifetime owner. Public decode
contracts and the default CPU-only feature set are unchanged.

Publish the changed packages and their exact-version dependents in this order:

1. `jxr-core` 0.1.1
2. `jxr-native` 0.1.1
3. `jxr-metal` 0.1.2
4. `jxr-cuda` 0.1.1
5. `jxr` 0.1.2
6. `jxr-image` 0.1.1
7. `jxr-mpsgraph` 0.1.1

`jxr-math` remains at the already-published 0.1.0 version. The graph adapter
uses the published `j2k-mpsgraph-support` 0.11.0 registry dependency. Its source
matches the previous Git pin. The other J2K dependencies remain at 0.10.0;
the graph owner does not depend on them.

## 0.2.0 release

[Version 0.2.0](https://github.com/frames-sg/jxr/releases/tag/v0.2.0) is published
on crates.io for all seven packages below. The
[hosted checks](https://github.com/frames-sg/jxr/actions/runs/36360496727),
[Metal hardware validation](https://github.com/frames-sg/jxr/actions/runs/36359668987),
and [CUDA hardware validation](https://github.com/frames-sg/jxr/actions/runs/36360508404)
passed. CPU, Annex-A writer, Metal, and CUDA reference comparisons each passed
517 in-scope cases, with 179 declared out-of-scope cases and no failures. The
reports are attached to the release. Metal tested the reviewed PR source; its
tree is identical to the release merge used by CUDA.

This release moves the J2K dependencies to the 0.11 line, `jxr-native` to
`fearless_simd` 1.0.0, and `jxr-cuda` to `cudarc` 0.19.10. `jxr-core` re-exports
`j2k_core::{BackendKind, BackendRequest, Rect}`, so the J2K upgrade changes public
types and every published crate that exposes them moves to 0.2.0. The
`fearless_simd` upgrade is private to `jxr-native`.

`j2k-core`, `j2k-metal-support`, and `j2k-mpsgraph-support` are pinned to
0.11.2, the J2K release used by the downstream WSI crates. J2K crates pin each
other exactly, so one dependency graph cannot hold two J2K 0.11 patch releases.

The packages were published in this order:

1. `jxr-core` 0.2.0
2. `jxr-native` 0.2.0
3. `jxr-metal` 0.2.0
4. `jxr-cuda` 0.2.0
5. `jxr` 0.2.0
6. `jxr-image` 0.2.0
7. `jxr-mpsgraph` 0.2.0

`jxr-math` remains at the already-published 0.1.0 version.

## 0.2.1 release

This dependency-only patch aligns the exact J2K dependencies with 0.11.3 so
applications can use the native JPEG 2000 tag-tree fix alongside JPEG XR.
The published 0.2.0 packages pin J2K 0.11.2 and cannot resolve with J2K 0.11.3
in one dependency graph. Decoder source and public signatures are unchanged.

Published `jxr-core`, `jxr-native`, `jxr-metal`, `jxr-cuda`, `jxr`, `jxr-image`,
and `jxr-mpsgraph` at 0.2.1 in the dependency order above.
`jxr-math` remains at 0.1.0.

The [hosted checks](https://github.com/frames-sg/jxr/actions/runs/36435652621),
[Metal hardware validation](https://github.com/frames-sg/jxr/actions/runs/36435651913),
and [CUDA hardware validation](https://github.com/frames-sg/jxr/actions/runs/36435655712)
passed for the tagged source. CPU, Annex-A writer, Metal, and CUDA reference
comparisons each passed 517 in-scope cases, with 179 declared out of scope and
no failures. The reports are attached to the
[0.2.1 release](https://github.com/frames-sg/jxr/releases/tag/v0.2.1).

## 0.3.0 release line

This release aligns JXR with J2K 0.12.0 and requires Rust 1.99.0.
Public J2K types now come from the 0.12 line, so downstream applications
must update their direct J2K dependencies at the same time. The entropy
decoder adds inlining hints and places highpass coefficients directly into
their adaptive scan destinations, avoiding a temporary run/level block.
Malformed input still returns a typed error and discards the failed tile.

Published `jxr-math` 0.1.1 and the other seven libraries at 0.3.0 in the
order above. The [hosted checks](https://github.com/frames-sg/jxr/actions/runs/37444721162),
[Metal hardware validation](https://github.com/frames-sg/jxr/actions/runs/37444774439),
and [CUDA hardware validation](https://github.com/frames-sg/jxr/actions/runs/37444777485)
passed for the tagged source. CPU, Annex-A writer, Metal, and CUDA reference
comparisons each passed 517 in-scope cases, with 179 declared scope exclusions
and no failures. The reports and hardware benchmark results are attached to
the [0.3.0 release](https://github.com/frames-sg/jxr/releases/tag/v0.3.0).

## 0.3.1 patch release

This patch release makes decoding faster without changing decoded output or
the existing decode contracts. CPU entropy decoding caches packet bits, decodes
run prefixes and per-symbol codes inline, and places coefficients directly in
their adaptive scan. Spatial tiles decode straight into the coefficient arena
or caller-owned Metal staging instead of being copied after the tile decode.
CPU inverse transforms, overlap filters, and common integer output packing use
four-lane and row-parallel paths with checked scalar fallbacks.

Metal specializes output stores, batches overlap dispatches, reuses
coefficient staging across submissions, and overlaps `MetalBatchDecoder`
preparation with GPU reconstruction. Automatic Metal routing now promotes at
2^21 reconstructed coefficients instead of 16,384, so `Auto` decodes smaller
images on the CPU; explicit Metal requests are unchanged. MPSGraph batch
preparation runs on the decoder's worker pool and decodes entropy directly into
Metal staging, so prepared groups run without a coefficient upload. A staging
allocation failure now fails `prepare` rather than a later run.

Additions are `MetalDecoderSession::stage_diagnostics` with
`MetalStageDiagnostics`, the `staging` field of the non-exhaustive
`MetalBufferPoolsDiagnostics`, and `CpuBatchDecoder::install`. Per-change
measurements are in pull requests #12 through #19.

Publish the changed packages and their exact-version dependents in this order:

1. `jxr-native` 0.3.1
2. `jxr-metal` 0.3.1
3. `jxr` 0.3.1
4. `jxr-image` 0.3.1
5. `jxr-mpsgraph` 0.4.0

`jxr-math` 0.1.1, `jxr-core` 0.3.0, and `jxr-cuda` 0.3.0 are unchanged and stay
at their published versions. `jxr-image` changes only its exact `jxr` pin.
`jxr-mpsgraph` moves to 0.4.0 because `MpsGraphPreparedGroup` and
`MpsGraphPreparedBatch` now hold staged Metal plans and are no longer
`UnwindSafe` or `RefUnwindSafe`; its other public API is unchanged.

## 0.4.0 release line

This release aligns JXR with J2K 0.13 and replaces the CUDA C kernels with
CUDA Oxide Rust kernels.

`jxr-core` re-exports `j2k_core::{BackendKind, BackendRequest, Rect}`, which now
come from the 0.13 line, so downstream applications must move their direct J2K
dependencies to 0.13 at the same time. The J2K requirements are `0.13.1` rather
than exact pins, so later J2K 0.13 patch releases resolve without a JXR release.
`jxr-mpsgraph` also requires `j2k-mpsgraph-support` 0.13.1.

`jxr-cuda` compiles its 13 kernel entry points from Rust to embedded PTX at build
time instead of embedding CUDA C for NVRTC, and the runtime no longer invokes
NVRTC. CUDA execution builds need the Linux CUDA Oxide toolchain or
`JXR_CUDA_OXIDE_PTX`; builds without either keep the device-free contracts and
report CUDA as unavailable. Routing, output formats, asynchronous ownership and
overflow reporting are unchanged. The kernels reuse the checked transform and
overlap arithmetic in `jxr-math`, which adds `MathError`, removes the
`CUDA_RECONSTRUCTION_CONSTANTS` table, and declares Rust 1.96 as its minimum so
the device build's pinned compiler can use it.

J2K 0.13.1 (`j2k-core`, `j2k-metal-support` and `j2k-mpsgraph-support`) must be
on crates.io first. Then publish in this order:

1. `jxr-math` 0.2.0
2. `jxr-core` 0.4.0
3. `jxr-native` 0.4.0
4. `jxr-metal` 0.4.0
5. `jxr-cuda` 0.4.0
6. `jxr` 0.4.0
7. `jxr-image` 0.4.0
8. `jxr-mpsgraph` 0.5.0

`jxr-math` moves to 0.2.0 because a public constant was removed, which
`cargo semver-checks` reports. `jxr-mpsgraph` moves to 0.5.0 because its public
API takes `jxr` types, such as `BatchDecodeOptions` and `Rect`, from the 0.4
line.

## 0.5.0 release line

This release aligns JXR with J2K 0.14. Decoder source is unchanged.

`jxr-core` re-exports `j2k_core::{BackendKind, BackendRequest, Rect}`, which now
come from the 0.14 line, so downstream applications must move their direct J2K
dependencies to 0.14 at the same time. As in 0.4, the J2K requirements are
`0.14.0` rather than exact pins, so later J2K 0.14 patch releases resolve
without a JXR release. `jxr-mpsgraph` also requires `j2k-mpsgraph-support`
0.14.0.

J2K 0.14.0 (`j2k-core`, `j2k-metal-support` and `j2k-mpsgraph-support`) is on
crates.io. Publish in this order:

1. `jxr-core` 0.5.0
2. `jxr-native` 0.5.0
3. `jxr-metal` 0.5.0
4. `jxr-cuda` 0.5.0
5. `jxr` 0.5.0
6. `jxr-image` 0.5.0
7. `jxr-mpsgraph` 0.6.0

`jxr-math` 0.2.0 does not depend on J2K and stays at its published version.
`jxr-mpsgraph` moves to 0.6.0 because its public API takes `jxr` types, such as
`BatchDecodeOptions` and `Rect`, from the 0.5 line.

## 0.5.1 patch release

This patch release decodes Annex-A files that 0.5.0 rejected or misclassified.
The public API is unchanged, and images that already decoded produce the same
output.

- A separate alpha plane may declare a different `SCALED_FLAG` from the
  primary plane. JXRLib-based encoders such as ImageMagick pair a scaled
  primary plane with an unscaled lossless alpha plane, and those files were
  rejected with "separate alpha output depth"
  ([#29](https://github.com/frames-sg/jxr/issues/29)). The Metal F16 and F32
  output kernels now select the alpha plane's flag deterministically.
- Separate-alpha images whose `ALPHA_BYTE_COUNT` holds the absolute end offset,
  as some Microsoft reference-encoder files do, are accepted when the value
  equals the file length.
- The WIC 32-bit RGBA, 32-bit premultiplied RGBA, and 96-bit RGB float pixel
  GUIDs are classified, so premultiplied separate-alpha images take their
  declaration from the container.

The changes are in pull requests #27, #28, and #30.

Publish the changed packages and their exact-version dependents in this order:

1. `jxr-native` 0.5.1
2. `jxr-metal` 0.5.1
3. `jxr` 0.5.1
4. `jxr-image` 0.5.1
5. `jxr-mpsgraph` 0.6.1

`jxr-math` 0.2.0, `jxr-core` 0.5.0, and `jxr-cuda` 0.5.0 are unchanged and stay
at their published versions. `jxr-image` and `jxr-mpsgraph` change only their
exact pins.

## 0.5.2 release

This release adds a CPU encoder. The additions are compatible with 0.5:
`cargo semver-checks` reports no semver update required for any published
package, so 0.5 applications take the encoder with `cargo update`.

- `jxr::encode` writes an Annex-A `.jxr` file from a `SourceImage`;
  `encode_codestream` and `encode_codestreams` return the raw codestreams.
  `EncodeRequest::lossless`, `EncodeRequest::quality` (0 to 100), or
  per-band quantizers choose the coding, with overlap filtering, tiling,
  frequency bands, flexbits trimming, and packet layout as options.
- The encoder takes grayscale, RGB, and BGR samples at every depth the
  decoder returns, from 1-bit to 32-bit float, packed RGB, and RGBE; 8-bit
  and 16-bit CMYK; three- to eight-channel samples; and YUV 4:4:4, 4:2:2, and
  4:2:0 at 8, 10, and 16 bits. `SourceSamples` converts from
  `DecodedSamples`, so decoder output can be re-encoded.
- `EncodeRequest::with_bitstream_mode` writes frequency-mode files whose
  thumbnails decode at a quarter or a sixteenth of full size.
  `EncodeRequest::with_chroma_sampling` codes RGB and YUV 4:4:4 chroma at
  4:2:2 or 4:2:0. `EncodeRequest::with_alpha_mode` stores alpha as a separate
  image (the default) or integrated in the codestream, and alpha can be
  quantized apart from colour.
- Full-resolution CPU decodes run as a stream of row strips, shared with the
  encoder's analysis stages; see [architecture](architecture.md).
- With `SCALED_FLAG` set, every component after the first is reconstructed at
  double weight in any colour format, where 0.5.1 did this only for YUV. The
  CPU, Metal, and CUDA backends share the rule through
  `jxr_core::scaled_after_first_transform`. Decoded output changes only for
  scaled CMYK and N-component images.

Every published package changes. `jxr-math`, `jxr-core`, `jxr-native`,
`jxr-metal`, `jxr-cuda`, and `jxr` have source changes; `jxr-image` and
`jxr-mpsgraph` change only their exact pins. Publish in this order:

1. `jxr-math` 0.2.1
2. `jxr-core` 0.5.1
3. `jxr-native` 0.5.2
4. `jxr-metal` 0.5.2
5. `jxr-cuda` 0.5.1
6. `jxr` 0.5.2
7. `jxr-image` 0.5.2
8. `jxr-mpsgraph` 0.6.2

`jxr-math` takes a package-level version; the workspace version stays the
baseline for the unpublished crates.

## 0.5.3 patch release

`jxr-native` accepts compatible `fearless_simd` 1.x releases starting at
1.0.0. This lets applications use JXR alongside `egui` 0.38, whose renderer
requires `fearless_simd` 1.1 or newer. See [issue #33](https://github.com/frames-sg/jxr/issues/33).

The workspace and published crates both use the J2K 0.14 line from crates.io.
Publish `jxr-native` 0.5.3, then `jxr` 0.5.3, followed by `jxr-image` 0.5.3
and `jxr-mpsgraph` 0.6.3 to carry the fix through their exact JXR dependencies.

## 0.6.0 release line

`jxr-core` re-exports `BackendKind`, `BackendRequest` and `Rect` from
`j2k-core`. Cargo treats the 0.14 and 0.15 versions of each type as distinct.
Applications using J2K 0.15 should upgrade to JXR 0.6 and, if used,
`jxr-mpsgraph` 0.7. The codec implementation is unchanged.

The minimum version of `j2k-core`, `j2k-metal-support` and
`j2k-mpsgraph-support` is 0.15.1. Compatible 0.15 patch releases are allowed.
Run `cargo tree -i j2k-core` in the consuming application to verify that
both libraries resolve to the same version.

Publish `jxr-core`, `jxr-native`, `jxr-metal`, `jxr-cuda`, `jxr` and
`jxr-image` at 0.6.0 in that order, followed by `jxr-mpsgraph` 0.7.0.
`jxr-math` stays at 0.2.1 because it has no J2K dependency.

## 0.6.1 patch release

- Annex-A images coded as YONLY can declare integer RGB output. Callers can
  request `Luma` or `LumaAlpha` directly at unpacked integer depths, or decode
  to RGB with the luma value in all three channels. See
  [issue #35](https://github.com/frames-sg/jxr/issues/35).
- For interleaved alpha, a known pixel format determines whether the colour
  samples are premultiplied. This lets JXR read premultiplied JXRLib images
  with the codestream flag clear without multiplying the samples twice. See
  [issue #36](https://github.com/frames-sg/jxr/issues/36).
- The Annex-A writer rejects a straight-alpha format paired with an interleaved
  stream marked premultiplied. With separate alpha, neither input stream may
  declare interleaved or premultiplied alpha. See
  [issue #40](https://github.com/frames-sg/jxr/issues/40).

Publish `jxr-native` 0.6.1, then `jxr` 0.6.1, followed by `jxr-image` 0.6.1
and `jxr-mpsgraph` 0.7.1 to carry the fixes through their exact dependencies.
