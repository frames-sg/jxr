# T.835 differential oracle

This directory builds the official ITU-T T.835 (2012) JPEG XR reference
software 1.32 as an external validation executable. It is not a production
dependency and its source is never copied into this repository.

Setup requires `curl`, a SHA-256 utility, `make`, a C compiler, and either
`unzip` or Python 3. The archive checksum is verified before extraction.

Build it with:

```sh
tools/t835-oracle/build.sh
```

The script downloads the official software archive into `target/t835-oracle`,
checks SHA-256
`22526f45c09d5f7c77793aba68b3fbe480f0e1d58315868fc8fa2d60db6db79b`,
and builds the `jpegxr` reference program using the included Makefile. Set
`JXR_T835_ORACLE` to select a different compatible executable.

The official source carries its own ITU/ISO/IEC/Microsoft research and
conformance notice in `Software/COPYRIGHT.txt`. It is deliberately downloaded
on demand rather than vendored or linked into any Rust crate.

Compare one or more Annex-A images after building:

```sh
cargo run -p jxr-test-support --bin jxr-diff -- image.jxr
```

The comparison requests the Annex-A pixel representation from the Rust CPU
decoder, invokes T.835 with Main-profile limits, and compares the resulting raw
bytes. Unsupported or reference-padded layouts fail explicitly. `--advanced`
before the image names raises the reference's limit to the Advanced profile,
which images with a YUV or CMYKDIRECT output colour declare. T.835 writes
those plane by plane and the comparison arranges the Rust decoder's samples
the same way.

On macOS, run the same comparison through a strict Metal session:

```sh
cargo run -p jxr-test-support --features metal --bin jxr-diff -- --backend metal image.jxr
```

The Metal command does not permit CPU fallback. A device, pipeline, submission,
or arithmetic failure is returned instead of being hidden by the scalar route.

## Checking the encoder

`jxr-encode-check` encodes source images under a matrix of settings (lossless
and lossy quantizers, every overlap mode, tiling, band sets, flexbits
trimming, points on the quality scale, both packet layouts) and checks each
result three ways: the Rust decoder and T.835 must
produce identical bytes, T.835 must not warn about the declared profile or
level, and a lossless result must equal its source. Every CMYK source is
also coded as `CMYKDIRECT`, whose raw output T.835 writes one plane after
another; the comparison arranges the Rust decoder's samples the same way.

Eleven settings use frequency mode, covering every band set, trimmed
flexbits, soft and hard tiles, every overlap mode, and lossless and lossy
coding. Each runs in every coded form below. The file must declare frequency
mode and the Rust decoder must produce correctly sized quarter- and
sixteenth-scale images. T.835 has no reduced output for sample comparison.
Only the decoder's documented exclusions may fail: quarter scale without a
low-pass band, and sixteenth-scale subsampled planar YUV.

Every RGB, RGBE, and YUV 4:4:4 source runs each setting with 4:4:4, 4:2:2,
and 4:2:0 chroma. Subsampling discards source resolution, so only the two
decoders are compared. YUV sources use the decoder's planes at the file's
declared sampling, bit depth, and chroma centering. T.835 writes YUV output
plane by plane, like `CMYKDIRECT`.

T.835 forbids second-level overlap for subsampled chroma in a one-macroblock
wide image, or tile under hard tiling. An explicit request for that
combination must be refused, which counts as a pass. Quality settings leave
overlap selection to the encoder; quality 3 with one-macroblock hard tiles
checks that it selects first-level overlap.

Every alpha source runs each setting in separate and integrated modes, plus
seven per-mode settings (two frequency mode) with independent alpha
quantization. Lossless alpha must equal its source regardless of colour
quantization.

Flexbits trimming runs only with separate alpha. T.835 reads integrated
alpha as untrimmed and fails even on its own encoder's output, so JXR refuses
that combination. For separate-alpha `CMYKDIRECT` or YUV, T.835 appends the
alpha image's output. The comparison expects its alpha plane followed by
three empty planes for `CMYKDIRECT`, or two chroma-sized planes filled with
the sample depth's mid-range value for YUV.

`--keep DIR` saves each source's files in a subdirectory named for the
source. If that name is already in use, the checker appends `-2`, `-3`,
and so on. Each file inside is named for its encode setting.

`--quality-scale` runs another check in place of the comparison, without
T.835: it codes every source at each quality from 100 down to 0, in each of
its coded forms, and lists the steps on which a file grew. Those are
counted, not failed: an image that is exact in a few coefficients of
unscaled arithmetic is cheapest coded losslessly, as described under
[Quality scale](../../docs/support.md#quality-scale).

With no arguments it uses a built-in set of synthetic images, among them
planar YUV 4:2:2 and 4:2:0 with and without alpha:

```sh
cargo run --release -p jxr-test-support --bin jxr-encode-check
```

Given `.jxr` files, it decodes each one and re-encodes its pixels, skipping
images whose pixel format the encoder does not support. To use every image of
the T.834 suite as a source:

```sh
find target/t834-conformance/suite-2014 -name '*.jxr' -print0 \
  | xargs -0 cargo run --release -p jxr-test-support --bin jxr-encode-check --
```

The exit status is non-zero if any case fails. Agreement between the two
decoders shows an encoded codestream is valid; it does not measure how well
it is compressed. `jxr-quality-curve` measures that for the quality scale:
size, PSNR, SSIM and largest error at every quality, for one picture stored
at each sample depth and in each colour format the scale is calibrated for,
as described under [Quality scale](../../docs/support.md#quality-scale).
