# JXR: JPEG XR for Rust

[![crates.io](https://img.shields.io/crates/v/jxr.svg)](https://crates.io/crates/jxr)
[![docs.rs](https://img.shields.io/docsrs/jxr)](https://docs.rs/jxr)
[![CI](https://github.com/frames-sg/jxr/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/frames-sg/jxr/actions/workflows/ci.yml?query=branch%3Amain+event%3Apush)
[![downloads](https://img.shields.io/crates/d/jxr.svg)](https://crates.io/crates/jxr)
[![license](https://img.shields.io/crates/l/jxr.svg)](#license)

[Project website](https://frames-sg.com/rust-jpeg-xr-codec/) ·
[API documentation](https://docs.rs/jxr)

JXR reads and writes raw JPEG XR codestreams and Annex-A still images in
Rust. The default CPU build needs no reference codec or GPU runtime.
Metal and CUDA can accelerate reconstruction during decoding.

```sh
cargo add jxr
```

Requires **Rust 1.99.0 or newer**. See the [0.6 migration notes](docs/releasing.md#060-release-line) for J2K compatibility.

## What it does

- Inspect dimensions, tiling, orientation, sample formats, alpha, and ICC
  profiles with `JxrView` before decoding pixels.
- Decode full images or just the tiles and overlap halo a region needs.
  Frequency-mode files also support native CPU thumbnails at 1/4 or 1/16
  of each dimension.
- Prepare batches once, group outputs by shape, and reuse CPU workers or
  GPU sessions. CPU batches support native and NCHW layouts. GPU output can
  stay on the device.
- Transfer pixels into `image::DynamicImage` with `jxr-image` or pass Metal
  batches to MPSGraph with `jxr-mpsgraph`.
- Encode losslessly, by quality, or with per-band quantizers. Control
  tiling, overlap, band selection, flexbits, and packet layout.
  `write_annex_a` wraps existing codestreams with validated metadata and
  optional separate alpha.

| Encoder input | Supported samples |
| --- | --- |
| Grayscale, RGB, BGR | Supported layouts from 1-bit gray to 32-bit float, including fixed point, half float, packed RGB and RGBE |
| CMYK, three to eight channels | 8- or 16-bit samples |
| YUV 4:4:4, 4:2:2, 4:2:0 | 8, 10, or 16 bits. Subsampled input uses separate planes. |

All supported RGBA depths and 8-bit BGRA accept straight or premultiplied
alpha. CMYK, YUV, and multichannel inputs can
also carry alpha. Use `EncodeRequest::with_alpha_mode` to integrate alpha
into the codestream. By default it has a separate image. You can quantize
alpha independently, including lossless alpha with lossy color.

Decoding covers Main-profile syntax and accepts more formats than encoding.
Advanced-only syntax, JPEG 2000 `.jpx` wrappers, Annex-F/HEIF sequences, and
transcoding are unsupported. See [format support](docs/support.md).

## Quick start

Decode an 8-bit color image to RGB and discard alpha.

```rust
use jxr::{AlphaHandling, ChannelLayout, DecodeRequest, JxrView, PixelFormat};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read("image.jxr")?;
    let view = JxrView::parse(&bytes)?;
    let request = DecodeRequest::new(PixelFormat::U8(ChannelLayout::Rgb))
        .with_alpha(AlphaHandling::Drop);
    let mut decoder = view.decoder();
    let image = decoder.decode(&request)?;

    println!(
        "{}x{}, {:?}, {} bytes",
        image.decoded_region.w,
        image.decoded_region.h,
        image.format,
        image.samples.byte_len(),
    );
    Ok(())
}
```

`image.samples` holds typed pixel storage, and `image.planes` describes its
layout. ICC bytes are available through `view.icc_profile()`; applying the
profile is the application's responsibility. Use `decode_oriented` to apply
the file's presentation orientation for supported full-image host outputs.

### Encode an image

Use `EncodeRequest::quality(75)` for a first lossy encode or
`EncodeRequest::lossless()` for quality 100. Lower values generally reduce
file size. `SourceSamples` also accepts converted `DecodedSamples`.

```rust
use jxr::{ChannelLayout, EncodeRequest, PixelFormat, SourceImage, SourceSamples};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (width, height) = (640, 480);
    let rgb = vec![0_u8; width as usize * height as usize * 3];
    let image = SourceImage::new(
        width,
        height,
        PixelFormat::U8(ChannelLayout::Rgb),
        SourceSamples::U8(&rgb),
    )?;

    std::fs::write("photo.jxr", jxr::encode(&image, &EncodeRequest::quality(75))?)?;
    std::fs::write("exact.jxr", jxr::encode(&image, &EncodeRequest::lossless())?)?;
    Ok(())
}
```

The encoder adapts its 0–100 [quality scale](docs/support.md#quality-scale)
to sample depth and color format. For explicit T.832 quantizers, use
`EncodeRequest::lossy` with `EncodeQuantizers`.

- Chroma defaults to full resolution. For RGB or YUV 4:4:4, use
  `with_chroma_sampling` to select 4:2:2 or 4:2:0.
- Spatial mode is the default. `with_bitstream_mode(BitstreamMode::Frequency)`
  stores one packet per band for [native thumbnails](#regions-and-thumbnails).
  Both layouts give the same full-resolution samples.
- `encode_codestream` returns raw bytes. For separate alpha,
  `encode_codestreams` returns both codestreams.

Unsupported source formats return `Unsupported`.

### Choose an output format

For unsigned 8- or 16-bit images, use `view.info()` to select grayscale or
RGB output and keep alpha. Replace the request and decode in `main` with
the following code.

```rust
use jxr::{AlphaMode, ColorFormat, SampleFormat};

let info = view.info();
println!("Source: {:?}, {:?}, alpha: {:?}",
    info.primary.color_format, info.primary.sample_format, info.alpha_mode);

let has_alpha = info.alpha_mode != AlphaMode::None;
let layout = match (info.primary.color_format, has_alpha) {
    (ColorFormat::Luma, false) => ChannelLayout::Luma,
    (ColorFormat::Luma, true) => ChannelLayout::LumaAlpha,
    (ColorFormat::Rgb | ColorFormat::Yuv(_), false) => ChannelLayout::Rgb,
    (ColorFormat::Rgb | ColorFormat::Yuv(_), true) => ChannelLayout::Rgba,
    _ => return Err("Choose an explicit output layout for this color format".into()),
};
let output = match info.primary.sample_format {
    SampleFormat::Unsigned { bits: 8 } => PixelFormat::U8(layout),
    SampleFormat::Unsigned { bits: 16 } => PixelFormat::U16(layout),
    _ => return Err("Choose an explicit output format for this sample depth".into()),
};
let request = DecodeRequest::new(output); // Preserve alpha by default.
let image = view.decoder().decode(&request)?;
```

`primary.color_format` describes the coded planes. RGB images often use
YUV internally. For the container's declared representation, check
`info.metadata.annex_a_pixel_format`.

CMYK, multichannel, signed, floating-point, and packed samples need an
explicit [`PixelFormat`](docs/support.md). Unsupported pairings return an error.

### Use with `image::DynamicImage`

Add the adapter alongside `jxr`:

```sh
cargo add jxr-image
```

Use `decode_view` in place of `decoder.decode` to avoid decoding twice.

```rust
let frame = jxr_image::decode_view(&view, &request)?;
let image: &jxr_image::image::DynamicImage = frame.image();
let preview = image.thumbnail(256, 256);
println!("Preview: {}x{}", preview.width(), preview.height());
```

The [adapter](crates/jxr-image/README.md) transfers the pixel allocation
without copying. It supports Luma, LumaA, RGB, and RGBA at `U8` and `U16`,
plus RGB and RGBA at `F32`. It leaves ICC transforms and orientation to you.

Keep `frame` for the ICC profile and alpha metadata. `into_image()` drops
both. `thumbnail` resizes a full decode. For frequency-mode files, you can
skip higher bands as shown below.

### Regions and thumbnails

Specify regions in full-resolution pixels.

```rust
use jxr::Rect;

let region = Rect { x: 0, y: 0, w: 256, h: 256 };
let crop = view.decoder().decode(&request.clone().with_region(region))?;
```

Decode a frequency-mode image at 1/16 of each dimension.

```rust
use jxr::{BackendRequest, DecodeScale};

let thumbnail_request = request.clone()
    .with_scale(DecodeScale::Sixteenth)
    .with_backend(BackendRequest::Cpu);
let thumbnail = view.decoder().decode(&thumbnail_request)?;
```

`DecodeScale::Quarter` also works. Both reductions require frequency-mode
input and CPU decoding.

### Inspect a file

Run the inspection example from a checkout to read metadata without
decoding pixels.

```sh
cargo run -p jxr --example inspect -- image.jxr
```

## GPU support

The CPU parses the container and decodes entropy; Metal or CUDA can run the
reconstruction and output stages. Both support host output, resident device
buffers, caller-owned destinations, and batches.

| Backend | Enable | Runtime requirements |
| --- | --- | --- |
| CPU | Default; no features needed | No GPU runtime |
| Metal | `cargo add jxr --features metal` | Apple-silicon macOS (M1 or newer) |
| CUDA | `cargo add jxr --features cuda` | Compatible NVIDIA GPU and driver; CUDA Oxide kernels built on Linux (see guide) |

For a single image, [attach a GPU session](docs/architecture.md#attach-a-gpu-session)
after enabling the feature. You can build CUDA support without a driver or
CUDA libraries.

`BackendRequest::Cpu` forces CPU decoding. `Auto` chooses before submission
using [workload thresholds](docs/architecture.md#route-model) measured for
Metal and provisional for CUDA. Explicit `Metal` and `Cuda` requests fail
on unsupported inputs or unavailable devices. GPU failures never retry on
the CPU. See the [CUDA guide](docs/cuda-backend.md) and
[hardware reports](https://github.com/frames-sg/jxr/releases/tag/v0.3.0)
for the tested configurations.

## Which crate do I need?

Most applications only need `jxr`.

| You want to | Use |
| --- | --- |
| Inspect, decode, or encode JPEG XR; wrap existing codestreams | [`jxr`](https://docs.rs/jxr) |
| Decode with an Apple or NVIDIA GPU | `jxr` with `metal` or `cuda` |
| Transfer decoded pixels to `image::DynamicImage` | [`jxr-image`](crates/jxr-image/README.md) |
| Feed Metal-resident batches to MPSGraph | [`jxr-mpsgraph`](crates/jxr-mpsgraph/README.md) |
| Manage device sessions and buffers directly | [`jxr-metal`](https://docs.rs/jxr-metal) or [`jxr-cuda`](https://docs.rs/jxr-cuda) |

`jxr-core`, `jxr-native`, and `jxr-math` provide the shared types, CPU engine,
and exact arithmetic behind those APIs. `jxr-test-support` is an unpublished
validation package. See [architecture](docs/architecture.md) for how they fit
together.

## Correctness and limits

In [release 0.3.0](docs/releasing.md#030-release-line), CPU, Metal, and
CUDA output matched T.835 byte for byte on 517 Main-profile T.834 cases.
The Annex-A writer passed the same cases. The other 179 use Advanced-only
syntax or `.jpx` wrappers. These comparisons cover that subset only.

`jxr-encode-check` exercises both packet layouts and each supported chroma
sampling. JXR and T.835 must decode identical samples without T.835 profile
or level warnings. Lossless cases must reproduce the source.

The public API forbids unsafe Rust. Set `DecodeLimits` to cap dimensions,
input bytes, coefficients, and host allocations. See the
[fuzz targets](crates/jxr/fuzz/README.md) for parser, decoder, batch,
and encoder coverage.

JXR 0.6 requires J2K 0.15.1 or a later 0.15 patch. Applications that pass `BackendKind`, `BackendRequest`
or `Rect` between the two libraries must update both dependencies together.
Applications on J2K 0.14 can stay on JXR 0.5.

## Documentation and contributing

- [API reference](https://docs.rs/jxr)
- [Supported formats and known limitations](docs/support.md)
- [Architecture and batch decoding](docs/architecture.md)
- [CUDA backend and validation](docs/cuda-backend.md)
- [`image` integration](crates/jxr-image/README.md)
- [MPSGraph integration](crates/jxr-mpsgraph/README.md)
- [Release history and migration notes](docs/releasing.md)
- [Contributing, local checks, and bug reports](CONTRIBUTING.md)
- [Issues](https://github.com/frames-sg/jxr/issues)

## License

Licensed under either [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your
option. See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and
reference-software boundaries.
