//! Image preprocessing on the host (`docs/nemochonk/notes/vision.md` §1): decoding to RGB as vLLM's `ImageMediaIO`
//! does, then mistral-common's `ImageEncoder`: the token grid, OpenCV's `INTER_AREA` resize in float32 (a port of the
//! `cv2.resize` paths a three-channel float image takes) and the CLIP normalization.

use std::io::Cursor;

use image::{DynamicImage, ImageDecoder, ImageReader, Limits};

use crate::{Error, Result};

/// Pixels per patch side.
pub const PATCH: usize = 14;
/// Patches per merged token side.
pub const MERGE: usize = 2;
/// The longest image side the encoder sees.
pub const MAX_SIZE: usize = 1540;
/// Pixels per token side.
pub(crate) const CELL: usize = PATCH * MERGE;
/// `[IMG]`, `[IMG_BREAK]`, `[IMG_END]`.
pub(crate) const IMG: u32 = 10;
pub(crate) const IMG_BREAK: u32 = 12;
pub(crate) const IMG_END: u32 = 13;

const MEAN: [f32; 3] = [0.481_454_67, 0.457_827_5, 0.408_210_72];
const STD: [f32; 3] = [0.268_629_55, 0.261_302_6, 0.275_777_1];
/// Pixels an image may have before it is resized: preprocessing takes about 20 bytes of host memory for each.
pub const MAX_PIXELS: u64 = 40_000_000;
/// Decoded bytes an image may take ([`MAX_PIXELS`] of 16-bit RGBA).
const MAX_DECODED_BYTES: u64 = 8 * MAX_PIXELS;

/// An image as the encoder takes it: normalized pixels of a whole number of tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct Pixels {
    /// Tokens per row and rows of tokens.
    pub ncols: usize,
    pub nrows: usize,
    /// f32 `[3, nrows * 28, ncols * 28]`.
    pub data: Vec<f32>,
}

impl Pixels {
    pub fn width(&self) -> usize {
        self.ncols * CELL
    }

    pub fn height(&self) -> usize {
        self.nrows * CELL
    }

    pub fn patches(&self) -> usize {
        self.ncols * self.nrows * MERGE * MERGE
    }

    /// Embedding rows: one per `[IMG]` token.
    pub fn rows(&self) -> usize {
        self.ncols * self.nrows
    }

    /// The image's prompt [`tokens`].
    pub fn tokens(&self) -> Vec<u32> {
        tokens(self.ncols, self.nrows)
    }
}

/// The prompt tokens of an image of `ncols` by `nrows` tokens: `([IMG] * ncols + [IMG_BREAK]) * nrows` with the last
/// one `[IMG_END]`.
pub fn tokens(ncols: usize, nrows: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(nrows * (ncols + 1));
    for _ in 0..nrows {
        out.extend(std::iter::repeat_n(IMG, ncols));
        out.push(IMG_BREAK);
    }
    if let Some(last) = out.last_mut() {
        *last = IMG_END;
    }
    out
}

/// Tokens per row and rows of tokens of a `width` by `height` image (`ImageEncoder._image_to_num_tokens`): the
/// longer side scaled down to 1540 with Python's `round`, then cells of 28 pixels, rounded up.
pub(crate) fn grid(width: usize, height: usize) -> (usize, usize) {
    let (mut w, mut h) = (width as f64, height as f64);
    let ratio = (h / MAX_SIZE as f64).max(w / MAX_SIZE as f64);
    if ratio > 1.0 {
        w = (w / ratio).round_ties_even().max(1.0);
        h = (h / ratio).round_ties_even().max(1.0);
    }
    ((w as usize - 1) / CELL + 1, (h as usize - 1) / CELL + 1)
}

/// An encoded image (PNG, JPEG, WebP, GIF, BMP or TIFF) as RGB bytes `[H, W, 3]`, with its width and height: the EXIF
/// orientation applied, transparency blended over white with Pillow's integer blend, anything else converted to RGB.
pub fn decode(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize)> {
    let fail = |e: image::ImageError| Error::Image(e.to_string());
    let mut reader =
        ImageReader::new(Cursor::new(bytes)).with_guessed_format().map_err(|e| Error::Image(e.to_string()))?;
    let mut limits = Limits::default();
    limits.max_alloc = Some(MAX_DECODED_BYTES);
    reader.limits(limits);
    let mut decoder = reader.into_decoder().map_err(fail)?;
    let (width, height) = decoder.dimensions();
    if u64::from(width) * u64::from(height) > MAX_PIXELS {
        return Err(Error::Image(format!(
            "{width} x {height} pixels are more than the {MAX_PIXELS} an image may have"
        )));
    }
    let orientation = decoder.orientation().map_err(fail)?;
    let mut picture = DynamicImage::from_decoder(decoder).map_err(fail)?;
    picture.apply_orientation(orientation);
    let (width, height) = (picture.width() as usize, picture.height() as usize);
    if width == 0 || height == 0 {
        return Err(Error::Image("the image has no pixels".into()));
    }
    let rgb = if picture.color().has_alpha() {
        // Pillow's paste with an L mask over a white background: MULDIV255 of each term, then their sum.
        let muldiv = |a: u32, b: u32| {
            let t = a * b + 128;
            ((t >> 8) + t) >> 8
        };
        picture
            .to_rgba8()
            .pixels()
            .flat_map(|p| {
                let a = u32::from(p[3]);
                [0, 1, 2].map(|c| (muldiv(255, 255 - a) + muldiv(u32::from(p[c]), a)) as u8)
            })
            .collect()
    } else {
        picture.to_rgb8().into_raw()
    };
    Ok((rgb, width, height))
}

/// Preprocesses an encoded image: [`decode`], then [`preprocess`].
pub fn load(bytes: &[u8]) -> Result<Pixels> {
    let (rgb, width, height) = decode(bytes)?;
    Ok(preprocess(&rgb, width, height))
}

/// mistral-common's `transform_image` on RGB bytes `[height, width, 3]`: `cv2.resize(INTER_AREA)` of the float image
/// to whole cells, then `(x / 255 - mean) / std` in float32, channels first.
pub(crate) fn preprocess(rgb: &[u8], width: usize, height: usize) -> Pixels {
    let (ncols, nrows) = grid(width, height);
    let (dw, dh) = (ncols * CELL, nrows * CELL);
    let source: Vec<f32> = rgb.iter().map(|&v| f32::from(v)).collect();
    let resized = resize_area(&source, width, height, dw, dh);
    let mut data = vec![0.0f32; 3 * dw * dh];
    for (i, pixel) in resized.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            data[c * dw * dh + i] = (pixel[c] / 255.0 - MEAN[c]) / STD[c];
        }
    }
    Pixels { ncols, nrows, data }
}

/// `cv2.resize(src, (dw, dh), interpolation=cv2.INTER_AREA)` of a float32 image `[h, w, 3]`.
pub(crate) fn resize_area(src: &[f32], w: usize, h: usize, dw: usize, dh: usize) -> Vec<f32> {
    assert_eq!(src.len(), w * h * 3, "source size");
    if (dw, dh) == (w, h) {
        return src.to_vec();
    }
    let (inv_x, inv_y) = (dw as f64 / w as f64, dh as f64 / h as f64);
    let (scale_x, scale_y) = (1.0 / inv_x, 1.0 / inv_y);
    if scale_x >= 1.0 && scale_y >= 1.0 {
        let (ix, iy) = (scale_x.round_ties_even(), scale_y.round_ties_even());
        if (scale_x - ix).abs() < f64::EPSILON && (scale_y - iy).abs() < f64::EPSILON {
            area_fast(src, w, dw, dh, ix as usize, iy as usize)
        } else {
            area_exact(src, w, h, dw, dh, scale_x, scale_y)
        }
    } else {
        area_linear(src, w, h, dw, dh, scale_x, scale_y, inv_x, inv_y)
    }
}

/// Integer shrink factors (`resizeAreaFast_Invoker`): the block's pixels summed row-major in float32, four at a time,
/// times `1 / area`.
fn area_fast(src: &[f32], w: usize, dw: usize, dh: usize, sx: usize, sy: usize) -> Vec<f32> {
    let area = sx * sy;
    let scale = 1.0f32 / area as f32;
    let mut out = vec![0.0f32; dw * dh * 3];
    let mut block = vec![0.0f32; area];
    for dy in 0..dh {
        for dx in 0..dw {
            for c in 0..3 {
                for (k, v) in block.iter_mut().enumerate() {
                    *v = src[((dy * sy + k / sx) * w + dx * sx + k % sx) * 3 + c];
                }
                let mut sum = 0.0f32;
                let (quads, rest) = block.as_chunks::<4>();
                for q in quads {
                    sum += q[0] + q[1] + q[2] + q[3];
                }
                for &v in rest {
                    sum += v;
                }
                out[(dy * dw + dx) * 3 + c] = sum * scale;
            }
        }
    }
    out
}

/// One source index and its weight for a destination index (`DecimateAlpha`).
struct Tap {
    dst: usize,
    src: usize,
    alpha: f32,
}

/// `computeResizeAreaTab`: the source cells each destination cell covers, with their fractions.
fn area_table(ssize: usize, dsize: usize, scale: f64) -> Vec<Tap> {
    let mut tab = Vec::with_capacity(dsize * (scale.ceil() as usize + 2));
    for dx in 0..dsize {
        let fsx1 = dx as f64 * scale;
        let fsx2 = fsx1 + scale;
        let cell = scale.min(ssize as f64 - fsx1);
        let mut sx1 = fsx1.ceil() as usize;
        let mut sx2 = fsx2.floor() as usize;
        sx2 = sx2.min(ssize - 1);
        sx1 = sx1.min(sx2);
        if sx1 as f64 - fsx1 > 1e-3 {
            tab.push(Tap { dst: dx, src: sx1 - 1, alpha: ((sx1 as f64 - fsx1) / cell) as f32 });
        }
        for sx in sx1..sx2 {
            tab.push(Tap { dst: dx, src: sx, alpha: (1.0 / cell) as f32 });
        }
        if fsx2 - sx2 as f64 > 1e-3 {
            tab.push(Tap { dst: dx, src: sx2, alpha: ((fsx2 - sx2 as f64).min(1.0).min(cell) / cell) as f32 });
        }
    }
    tab
}

/// Both axes shrink (`ResizeArea_Invoker`): each source row is reduced along x into a buffer, and the buffers of a
/// destination row are summed with their y weights, all in float32 with separate multiplies and adds.
fn area_exact(src: &[f32], w: usize, h: usize, dw: usize, dh: usize, scale_x: f64, scale_y: f64) -> Vec<f32> {
    let (xtab, ytab) = (area_table(w, dw, scale_x), area_table(h, dh, scale_y));
    let mut out = vec![0.0f32; dw * dh * 3];
    let mut buf = vec![0.0f32; dw * 3];
    let mut previous = usize::MAX;
    for tap in &ytab {
        let row = &src[tap.src * w * 3..][..w * 3];
        buf.fill(0.0);
        for x in &xtab {
            for c in 0..3 {
                buf[x.dst * 3 + c] += row[x.src * 3 + c] * x.alpha;
            }
        }
        let sum = &mut out[tap.dst * dw * 3..][..dw * 3];
        if tap.dst != previous {
            for (s, b) in sum.iter_mut().zip(&buf) {
                *s = tap.alpha * b;
            }
            previous = tap.dst;
        } else {
            for (s, b) in sum.iter_mut().zip(&buf) {
                *s += tap.alpha * b;
            }
        }
    }
    out
}

/// One axis of the two-tap resampler OpenCV uses for `INTER_AREA` when an axis grows: the lower source index and the
/// weight of the upper one, per destination index.
fn linear_table(ssize: usize, dsize: usize, scale: f64, inv_scale: f64) -> Vec<(usize, f32)> {
    (0..dsize)
        .map(|d| {
            let s = (d as f64 * scale).floor() as usize;
            let f = ((d + 1) as f64 - (s + 1) as f64 * inv_scale) as f32;
            let f = if f <= 0.0 { 0.0 } else { f - f.floor() };
            if s >= ssize - 1 { (ssize - 1, 0.0) } else { (s, f) }
        })
        .collect()
}

/// An axis grows (`resizeGeneric_` with the area coefficients): two source rows are resampled along x, then blended.
#[expect(clippy::too_many_arguments, reason = "both axes' scales, as OpenCV computes them")]
fn area_linear(
    src: &[f32],
    w: usize,
    h: usize,
    dw: usize,
    dh: usize,
    scale_x: f64,
    scale_y: f64,
    inv_x: f64,
    inv_y: f64,
) -> Vec<f32> {
    let (xtab, ytab) = (linear_table(w, dw, scale_x, inv_x), linear_table(h, dh, scale_y, inv_y));
    let horizontal = |sy: usize| -> Vec<f32> {
        let row = &src[sy * w * 3..][..w * 3];
        let mut out = vec![0.0f32; dw * 3];
        for (dx, &(sx, fx)) in xtab.iter().enumerate() {
            for c in 0..3 {
                out[dx * 3 + c] = if sx + 1 < w {
                    row[sx * 3 + c] * (1.0 - fx) + row[(sx + 1) * 3 + c] * fx
                } else {
                    row[sx * 3 + c]
                };
            }
        }
        out
    };
    let mut out = vec![0.0f32; dw * dh * 3];
    let mut rows: [(usize, Vec<f32>); 2] = [(usize::MAX, Vec::new()), (usize::MAX, Vec::new())];
    for (dy, &(sy, fy)) in ytab.iter().enumerate() {
        let wanted = [sy, (sy + 1).min(h - 1)];
        for k in 0..2 {
            if rows[k].0 != wanted[k] {
                rows[k] = if k == 1 && rows[0].0 == wanted[1] {
                    rows[0].clone()
                } else if k == 0 && rows[1].0 == wanted[0] {
                    rows[1].clone()
                } else {
                    (wanted[k], horizontal(wanted[k]))
                };
            }
        }
        let (b0, b1) = (1.0 - fy, fy);
        let dst = &mut out[dy * dw * 3..][..dw * 3];
        for ((d, s0), s1) in dst.iter_mut().zip(&rows[0].1).zip(&rows[1].1) {
            *d = s0 * b0 + s1 * b1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grids_and_tokens() {
        assert_eq!(grid(1540, 1540), (55, 55));
        assert_eq!(grid(4032, 3024), (55, 42));
        assert_eq!(grid(1024, 768), (37, 28));
        assert_eq!(grid(3850, 70), (55, 1));
        assert_eq!(grid(30, 4), (2, 1));
        assert_eq!(grid(20, 20), (1, 1));
        assert_eq!(tokens(2, 1), [IMG, IMG, IMG_END]);
        assert_eq!(tokens(1, 2), [IMG, IMG_BREAK, IMG, IMG_END]);
    }

    #[test]
    fn resize_keeps_or_averages() {
        let src: Vec<f32> = (0..4 * 2 * 3).map(|v| v as f32).collect();
        assert_eq!(resize_area(&src, 4, 2, 4, 2), src);
        // 4x2 -> 2x1: each destination pixel is the mean of a 2x2 block.
        let out = resize_area(&src, 4, 2, 2, 1);
        assert_eq!(out, [7.5, 8.5, 9.5, 13.5, 14.5, 15.5]);
        // 2x1 -> 4x2: an integer enlargement replicates pixels.
        let small = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let big = resize_area(&small, 2, 1, 4, 2);
        assert_eq!(&big[..12], [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 4.0, 5.0, 6.0]);
        assert_eq!(&big[12..], &big[..12]);
    }
}
