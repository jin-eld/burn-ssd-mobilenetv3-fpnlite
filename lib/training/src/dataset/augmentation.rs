//! Input augmentation for SSD training.
//!
//! Pixel-level transforms and their bounding-box counterparts live here so
//! that images and boxes can never drift out of sync. Photometric distortions
//! (brightness / contrast / hue) do not move pixels spatially and therefore
//! require no box adjustment; geometric transforms (horizontal flip) must be
//! mirrored on the normalized cxcywh boxes.
//!
//! The SSD-style random IoU crop ([`sample_crop`] / [`apply_crop`]) runs at
//! original resolution before all other transforms: it zooms into object
//! regions so that small instances occupy more of the 320x320 input and the
//! positive-anchor ratio rises.
//!
//! The random zoom-out ([`sample_zoomout`] / [`apply_zoomout`]) runs right
//! after the crop: it embeds the current frame into a larger mid-gray canvas
//! so objects appear smaller, teaching context and small-object robustness.

use image::{Rgb, RgbImage};
use rand::RngExt;

/// Random zoom-out probability: half of the samples are left untouched.
const ZOOMOUT_PROBABILITY: f64 = 0.5;
/// Canvas scale range: canvas side = image side * scale.
const ZOOMOUT_MIN_SCALE: f32 = 1.0;
const ZOOMOUT_MAX_SCALE: f32 = 2.0;
/// Fill value for the canvas border (mid gray).
const ZOOMOUT_FILL: u8 = 128;

/// One sample's augmentation draw.
#[derive(Clone, Debug, PartialEq)]
pub struct AugmentationParams {
    /// Whether to mirror the image horizontally.
    pub hflip: bool,
    /// Additive brightness offset in [-32, 32].
    pub brightness: i32,
    /// Multiplicative contrast factor in [0.5, 1.5].
    pub contrast: f32,
    /// Hue rotation in degrees in [-18, 18].
    pub hue: i32,
}

impl AugmentationParams {
    /// Draw a random augmentation (SSD-style ranges).
    pub fn random<R: RngExt>(rng: &mut R) -> Self {
        return Self {
            hflip: rng.random_bool(0.5),
            brightness: rng.random_range(-32..32),
            contrast: rng.random_range(0.5..1.5),
            hue: rng.random_range(-18..18),
        };
    }

    /// No-op parameters: identical pixels, identical boxes.
    pub fn identity() -> Self {
        return Self {
            hflip: false,
            brightness: 0,
            contrast: 1.0,
            hue: 0,
        };
    }
}

/// Apply photometric distortion. Pixel-only: safe for bounding boxes.
/// Neutral parameters are skipped so that identity() is exactly identity.
pub fn distort_image(img: RgbImage, p: &AugmentationParams) -> RgbImage {
    let mut img = img;
    if p.brightness != 0 {
        img = image::imageops::brighten(&img, p.brightness);
    }
    if (p.contrast - 1.0).abs() > f32::EPSILON {
        img = image::imageops::contrast(&img, p.contrast);
    }
    if p.hue != 0 {
        img = image::imageops::huerotate(&img, p.hue);
    }
    return img;
}

/// Mirror an RGB image horizontally.
pub fn flip_image(img: &RgbImage) -> RgbImage {
    return image::imageops::flip_horizontal(img);
}

/// Mirror normalized cxcywh boxes horizontally: cx -> 1 - cx.
/// cy, w and h are unchanged by a horizontal flip.
pub fn flip_boxes(boxes: &mut [[f32; 4]]) {
    for b in boxes.iter_mut() {
        b[0] = 1.0 - b[0];
    }
}

/// IoU of two axis-aligned rectangles in xywh format (same units).
fn iou_xywh(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = (a[0] + a[2]).min(b[0] + b[2]);
    let iy1 = (a[1] + a[3]).min(b[1] + b[3]);

    let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
    let union = a[2] * a[3] + b[2] * b[3] - inter;
    if union <= 0.0 {
        return 0.0;
    }
    return inter / union;
}

/// SSD-style min-IoU crop modes (classic set, sans the no-crop outcome).
pub const CROP_MIN_IOU_OPTIONS: [f32; 5] = [0.1, 0.3, 0.5, 0.7, 0.9];

/// Number of rectangle trials per sampled mode.
const CROP_TRIALS: usize = 40;
/// Crop area scale range (fraction of the image area, before clamping).
const CROP_MIN_SCALE: f32 = 0.2;
const CROP_MAX_SCALE: f32 = 1.0;
/// Crop aspect ratio range (w/h).
const CROP_MIN_ASPECT: f32 = 0.5;
const CROP_MAX_ASPECT: f32 = 2.0;

/// Draw an SSD-style random crop: with probability 1/6 the sample is left
/// uncropped, otherwise a min-IoU mode is drawn uniformly from
/// [`CROP_MIN_IOU_OPTIONS`] and delegated to [`sample_crop_mode`].
pub fn sample_crop<R: RngExt>(
    rng: &mut R,
    boxes: &[[f32; 4]], // xywh pixels, original resolution
    img_w: u32,
    img_h: u32,
) -> Option<[u32; 4]> {
    // 1 of 6 equally likely outcomes leaves the image untouched.
    let mode = rng.random_range(0usize..6);
    if mode == 0 {
        return None;
    }
    return sample_crop_mode(
        rng,
        boxes,
        img_w,
        img_h,
        CROP_MIN_IOU_OPTIONS[mode - 1],
        CROP_TRIALS,
    );
}

// Sample up to `trials` crop rectangles (pixel xywh) until one satisfies
/// `iou(crop, box) >= min_iou` for at least one ground-truth box.
/// Returns `None` when no rectangle satisfies the constraint, which also
/// covers images without any ground-truth boxes.
pub fn sample_crop_mode<R: RngExt>(
    rng: &mut R,
    boxes: &[[f32; 4]], // xywh pixels, original resolution
    img_w: u32,
    img_h: u32,
    min_iou: f32,
    trials: usize,
) -> Option<[u32; 4]> {
    let w = img_w as f32;
    let h = img_h as f32;

    for _ in 0..trials {
        let scale = rng.random_range(CROP_MIN_SCALE..CROP_MAX_SCALE);
        let aspect = rng.random_range(CROP_MIN_ASPECT..CROP_MAX_ASPECT);

        let cw = (w * (scale * aspect).sqrt()).min(w);
        let ch = (h * (scale / aspect).sqrt()).min(h);

        let x0 = rng.random_range(0.0..=(w - cw));
        let y0 = rng.random_range(0.0..=(h - ch));

        // round once; the same rounded rect is used for pixels and boxes.
        // the acceptance check is then applied to the ROUNDED rect, so the
        // actually-returned rectangle is guaranteed to satisfy min_iou.
        let rx = x0.round() as u32;
        let ry = y0.round() as u32;
        let rw = (cw.round() as u32).min(img_w - rx);
        let rh = (ch.round() as u32).min(img_h - ry);
        if rw < 1 || rh < 1 {
            continue;
        }

        let rounded = [rx as f32, ry as f32, rw as f32, rh as f32];
        if !boxes.iter().any(|b| iou_xywh(&rounded, b) >= min_iou) {
            continue;
        }
        return Some([rx, ry, rw, rh]);
    }
    return None;
}

/// Apply a pixel crop to boxes and labels: keep boxes whose center falls
/// inside the crop, intersect them with the crop (truncation is accepted)
/// and translate them into the crop frame.
pub fn apply_crop(
    boxes: &[[f32; 4]], // xywh pixels, original frame
    labels: &[usize],
    rect: &[u32; 4], // x0, y0, w, h pixels
) -> (Vec<[f32; 4]>, Vec<usize>) {
    let rx = rect[0] as f32;
    let ry = rect[1] as f32;
    let rw = rect[2] as f32;
    let rh = rect[3] as f32;

    let mut out_boxes = Vec::new();
    let mut out_labels = Vec::new();

    for (b, l) in boxes.iter().zip(labels.iter()) {
        let cx = b[0] + b[2] / 2.0;
        let cy = b[1] + b[3] / 2.0;
        if cx < rx || cx > rx + rw || cy < ry || cy > ry + rh {
            continue;
        }
        let x0 = b[0].max(rx);
        let y0 = b[1].max(ry);
        let x1 = (b[0] + b[2]).min(rx + rw);
        let y1 = (b[1] + b[3]).min(ry + rh);
        out_boxes.push([x0 - rx, y0 - ry, x1 - x0, y1 - y0]);
        out_labels.push(*l);
    }
    return (out_boxes, out_labels);
}

/// Sample SSD-style random zoom-out parameters.
///
/// With probability [`ZOOMOUT_PROBABILITY`] returns `Some((scale, ox, oy))`
/// describing a canvas of `image * scale` pixels in which the image is
/// placed at pixel offset `(ox, oy)`; otherwise `None` (sample untouched).
pub fn sample_zoomout<R: RngExt>(
    rng: &mut R,
    img_w: u32,
    img_h: u32,
) -> Option<(f32, f32, f32)> {
    if !rng.random_bool(ZOOMOUT_PROBABILITY) {
        return None;
    }
    let scale = rng.random_range(ZOOMOUT_MIN_SCALE..ZOOMOUT_MAX_SCALE);
    // same rounding as apply_zoomout, so the offset bounds match exactly
    let canvas_w = (img_w as f32 * scale).round();
    let canvas_h = (img_h as f32 * scale).round();
    let ox = rng.random_range(0.0..=(canvas_w - img_w as f32));
    let oy = rng.random_range(0.0..=(canvas_h - img_h as f32));
    return Some((scale, ox, oy));
}

/// Embed `img` into a larger mid-gray canvas at pixel offset `(ox, oy)` and
/// shift every box by the same offset. All boxes survive: the whole source
/// frame is inside the canvas. Returns the canvas, the shifted boxes and
/// the canvas dimensions (the new source frame for box scaling).
pub fn apply_zoomout(
    img: &RgbImage,
    boxes: &[[f32; 4]], // xywh pixels, current source frame
    scale: f32,
    ox: f32,
    oy: f32,
) -> (RgbImage, Vec<[f32; 4]>, u32, u32) {
    let w = img.width();
    let h = img.height();
    let canvas_w = (w as f32 * scale).round() as u32;
    let canvas_h = (h as f32 * scale).round() as u32;

    // round once and clamp so the image always fits the canvas
    let ox = (ox.round() as u32).min(canvas_w.saturating_sub(w));
    let oy = (oy.round() as u32).min(canvas_h.saturating_sub(h));

    let mut canvas =
        RgbImage::from_pixel(canvas_w, canvas_h, Rgb([ZOOMOUT_FILL; 3]));
    for y in 0..h {
        for x in 0..w {
            canvas.put_pixel(ox + x, oy + y, *img.get_pixel(x, y));
        }
    }

    let out_boxes = boxes
        .iter()
        .map(|b| [b[0] + ox as f32, b[1] + oy as f32, b[2], b[3]])
        .collect();

    return (canvas, out_boxes, canvas_w, canvas_h);
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    fn left_white_right_black() -> RgbImage {
        let mut img = RgbImage::new(8, 8);
        for x in 0..8u32 {
            for y in 0..8u32 {
                let v = if x < 4 { 255 } else { 0 };
                img.put_pixel(x, y, Rgb([v, v, v]));
            }
        }
        return img;
    }

    #[test]
    fn test_flip_boxes_flips_cx_only() {
        let mut boxes = vec![[0.25, 0.4, 0.2, 0.3]];
        flip_boxes(&mut boxes);
        assert_eq!(boxes[0], [0.75, 0.4, 0.2, 0.3]);
    }

    #[test]
    fn test_flip_boxes_is_involution() {
        let original = vec![[0.1, 0.2, 0.3, 0.4], [0.9, 0.8, 0.05, 0.05]];
        let mut boxes = original.clone();
        flip_boxes(&mut boxes);
        flip_boxes(&mut boxes);
        // f32 arithmetic on repeating decimals (like 0.1) introduces tiny
        // rounding errors (e.g. 1.0 - 0.9 = 0.100000024). Compare with epsilon.
        for (b, o) in boxes.iter().zip(original.iter()) {
            for i in 0..4 {
                assert!(
                    (b[i] - o[i]).abs() < 1e-6,
                    "expected {}, got {}",
                    o[i],
                    b[i]
                );
            }
        }
    }

    #[test]
    fn test_flip_boxes_empty_is_noop() {
        let mut boxes: Vec<[f32; 4]> = vec![];
        flip_boxes(&mut boxes);
        assert!(boxes.is_empty());
    }

    #[test]
    fn test_flipped_image_and_boxes_stay_in_sync() {
        let img = left_white_right_black();
        // box covering exactly the white (left) half: x in [0, 4)
        let mut boxes = vec![[0.25, 0.5, 0.5, 1.0]];
        let flipped = flip_image(&img);
        flip_boxes(&mut boxes);
        // after flip the white half is on the right: x in [4, 8)
        for x in 0..8u32 {
            for y in 0..8u32 {
                let expected = if x >= 4 { 255 } else { 0 };
                assert_eq!(
                    flipped.get_pixel(x, y).0,
                    [expected, expected, expected]
                );
            }
        }
        // flipped box must cover exactly the white region
        let cx = boxes[0][0];
        let w = boxes[0][2];
        let x0 = (cx - w / 2.0) * 8.0;
        let x1 = (cx + w / 2.0) * 8.0;
        assert_eq!(x0, 4.0);
        assert_eq!(x1, 8.0);
        for x in (x0 as u32)..(x1 as u32) {
            assert_eq!(flipped.get_pixel(x, 0).0, [255, 255, 255]);
        }
    }

    #[test]
    fn test_identity_params_leave_pixels_unchanged() {
        let img = left_white_right_black();
        let expected = img.clone();
        let out = distort_image(img, &AugmentationParams::identity());
        assert_eq!(out.into_raw(), expected.into_raw());
    }

    #[test]
    fn test_brightness_is_applied() {
        let img = RgbImage::from_pixel(4, 4, Rgb([100, 100, 100]));
        let p = AugmentationParams {
            hflip: false,
            brightness: 50,
            contrast: 1.0,
            hue: 0,
        };
        let out = distort_image(img, &p);
        assert_eq!(out.get_pixel(0, 0).0, [150, 150, 150]);
    }

    #[test]
    fn test_random_params_stay_in_ranges() {
        let mut rng = rand::rng();
        for _ in 0..64 {
            let p = AugmentationParams::random(&mut rng);
            assert!((-32..32).contains(&p.brightness));
            assert!((0.5..1.5).contains(&p.contrast));
            assert!((-18..18).contains(&p.hue));
        }
    }

    fn seeded_rng() -> rand::rngs::StdRng {
        use rand::SeedableRng;
        return rand::rngs::StdRng::seed_from_u64(469);
    }

    #[test]
    fn test_iou_xywh_basics() {
        let a = [0.0, 0.0, 10.0, 10.0];
        assert!((iou_xywh(&a, &a) - 1.0).abs() < 1e-6);
        assert!(iou_xywh(&a, &[20.0, 20.0, 5.0, 5.0]).abs() < 1e-6);
        // half overlap: inter 50, union 150
        let b = [5.0, 0.0, 10.0, 10.0];
        assert!((iou_xywh(&a, &b) - 50.0 / 150.0).abs() < 1e-6);
    }

    #[test]
    fn test_sample_crop_empty_boxes_is_identity() {
        let mut rng = seeded_rng();
        for _ in 0..32 {
            assert_eq!(sample_crop(&mut rng, &[], 64, 64), None);
        }
    }

    #[test]
    fn test_sample_crop_mode_tiny_box_high_iou_never_fires() {
        let mut rng = seeded_rng();
        // a 1%-area box cannot reach IoU 0.9 against crops of >= 20% area
        let boxes = vec![[30.0, 30.0, 6.0, 6.0]];
        assert_eq!(sample_crop_mode(&mut rng, &boxes, 64, 64, 0.9, 40), None);
    }

    #[test]
    fn test_sample_crop_mode_respects_constraint_and_bounds() {
        let mut rng = seeded_rng();
        let boxes = vec![[16.0, 16.0, 32.0, 32.0]];
        for _ in 0..32 {
            let rect = sample_crop_mode(&mut rng, &boxes, 64, 64, 0.3, 40)
                .expect("a crop must be found for a large box");
            let [x, y, w, h] = rect;
            assert!(x + w <= 64);
            assert!(y + h <= 64);
            assert!(w >= 1 && h >= 1);
            let crop_f = [x as f32, y as f32, w as f32, h as f32];
            assert!(iou_xywh(&crop_f, &boxes[0]) >= 0.3);
        }
    }

    #[test]
    fn test_apply_crop_keeps_centers_clips_and_translates() {
        let boxes = vec![
            [10.0, 10.0, 20.0, 20.0], // center (20,20): inside rect
            [40.0, 40.0, 10.0, 10.0], // center (45,45): outside rect
        ];
        let labels = vec![1, 2];
        let rect = [15, 15, 20, 20];

        let (cb, cl) = apply_crop(&boxes, &labels, &rect);
        assert_eq!(cl, vec![1]);
        assert_eq!(cb.len(), 1);
        // intersect [15,15,30,30] with rect [15,15,35,35] -> [0,0,15,15]
        assert_eq!(cb[0], [0.0, 0.0, 15.0, 15.0]);
    }

    #[test]
    fn test_sample_crop_is_deterministic_for_same_seed() {
        let boxes = vec![[16.0, 16.0, 32.0, 32.0]];
        let a = sample_crop(&mut seeded_rng(), &boxes, 64, 64);
        let b = sample_crop(&mut seeded_rng(), &boxes, 64, 64);
        assert_eq!(a, b);
    }

    #[test]
    fn test_sample_zoomout_params_stay_in_bounds() {
        let mut rng = seeded_rng();
        let mut seen_some = false;
        for _ in 0..64 {
            if let Some((scale, ox, oy)) = sample_zoomout(&mut rng, 64, 32) {
                seen_some = true;
                assert!((1.0..2.0).contains(&scale));
                let canvas_w = (64.0 * scale).round();
                let canvas_h = (32.0 * scale).round();
                assert!(ox >= 0.0 && ox <= canvas_w - 64.0);
                assert!(oy >= 0.0 && oy <= canvas_h - 32.0);
            }
        }
        assert!(seen_some, "zoom-out must fire at least once in 64 draws");
    }

    #[test]
    fn test_apply_zoomout_offsets_boxes_and_fills_border() {
        let mut img = RgbImage::new(8, 8);
        for x in 0..8u32 {
            for y in 0..8u32 {
                img.put_pixel(x, y, Rgb([x as u8 * 10, y as u8 * 10, 255]));
            }
        }
        let boxes = vec![[2.0, 2.0, 4.0, 4.0], [0.0, 0.0, 1.0, 1.0]];

        let (canvas, zb, cw, ch) = apply_zoomout(&img, &boxes, 2.0, 3.0, 5.0);
        assert_eq!((cw, ch), (16, 16));
        // every box survives, shifted by the rounded offset
        assert_eq!(zb.len(), 2);
        assert_eq!(zb[0], [5.0, 7.0, 4.0, 4.0]);
        assert_eq!(zb[1], [3.0, 5.0, 1.0, 1.0]);
        // border is mid gray fill
        assert_eq!(canvas.get_pixel(0, 0).0, [128, 128, 128]);
        assert_eq!(canvas.get_pixel(15, 15).0, [128, 128, 128]);
        // image content lands exactly at the offset
        assert_eq!(canvas.get_pixel(3, 5), img.get_pixel(0, 0));
        assert_eq!(canvas.get_pixel(10, 12), img.get_pixel(7, 7));
    }

    #[test]
    fn test_apply_zoomout_scale_one_is_pure_translation() {
        let img = RgbImage::from_pixel(4, 4, Rgb([7, 8, 9]));
        let boxes = vec![[1.0, 1.0, 2.0, 2.0]];
        let (canvas, zb, cw, ch) = apply_zoomout(&img, &boxes, 1.0, 0.0, 0.0);
        assert_eq!((cw, ch), (4, 4));
        assert_eq!(zb[0], [1.0, 1.0, 2.0, 2.0]);
        assert_eq!(canvas.get_pixel(2, 2).0, [7, 8, 9]);
    }
}
