use burn::data::dataset::vision::{
    Annotation, BoundingBox, ImageDatasetItem, ImageFolderDataset,
};
use burn::data::dataset::{Dataset, DatasetError};
use burn::tensor::{Shape, TensorData};
use transforms::{coco_to_cxcywh_normalized, img_resize_ssd, scale_coco_boxes};

#[derive(Clone, Debug)]
pub struct SSDSample {
    pub image_data: TensorData, // [H, W, C] U8
    pub boxes: Vec<[f32; 4]>,   // normalized cxcywh
    pub labels: Vec<usize>,     // class ids
}

pub struct SSDDataset {
    inner: ImageFolderDataset,
    input_w: u32,
    input_h: u32,
    indices: Vec<usize>,
    augment: bool,
}

impl SSDDataset {
    pub fn new(
        inner: ImageFolderDataset,
        input_w: u32,
        input_h: u32,
        indices: Vec<usize>,
        augment: bool,
    ) -> Self {
        return Self {
            inner,
            input_w,
            input_h,
            indices,
            augment,
        };
    }
}

impl Dataset<SSDSample> for SSDDataset {
    fn len(&self) -> usize {
        return self.indices.len();
    }

    fn get(&self, index: usize) -> Result<SSDSample, DatasetError> {
        let real_index = self.indices[index];
        let item: ImageDatasetItem = self.inner.get(real_index)?;
        // draw augmentation params once per sample (train split only)
        let params = if self.augment {
            super::augmentation::AugmentationParams::random(&mut rand::rng())
        } else {
            super::augmentation::AugmentationParams::identity()
        };

        let pixels_u8: Vec<u8> = match item.image {
            burn::data::dataset::vision::PixelData::U8(bytes) => bytes,
            burn::data::dataset::vision::PixelData::U16(words) => {
                words.iter().map(|&w| (w >> 8) as u8).collect()
            }
            burn::data::dataset::vision::PixelData::F32(floats) => floats
                .iter()
                .map(|&f| (f.clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect(),
        };

        let w = item.image_width as u32;
        let h = item.image_height as u32;
        let num_pixels = (w * h) as usize;

        // build DynamicImage, handling Grayscale (1-channel),
        // RGB (3-channel), and RGBA (4-channel)
        let dyn_img = match pixels_u8.len() {
            len if len == num_pixels => {
                let gray_img = image::GrayImage::from_raw(w, h, pixels_u8)
                    .expect("invalid grayscale image buffer size");
                image::DynamicImage::ImageLuma8(gray_img).to_rgb8().into()
            }
            len if len == num_pixels * 3 => {
                let rgb_img = image::RgbImage::from_raw(w, h, pixels_u8)
                    .expect("invalid RGB image buffer size");
                image::DynamicImage::ImageRgb8(rgb_img)
            }
            len if len == num_pixels * 4 => {
                let rgba_img = image::RgbaImage::from_raw(w, h, pixels_u8)
                    .expect("invalid RGBA image buffer size");
                image::DynamicImage::ImageRgba8(rgba_img).to_rgb8().into()
            }
            _ => panic!(
                "Unexpected pixel data length {} for {}x{} image (expected {}, {}, or {})",
                pixels_u8.len(),
                w,
                h,
                num_pixels,
                num_pixels * 3,
                num_pixels * 4
            ),
        };

        // extract boxes + labels from annotation
        let (mut boxes, mut labels): (Vec<[f32; 4]>, Vec<usize>) = match item
            .annotation
        {
            Annotation::BoundingBoxes(v) => {
                let b = v.iter().map(|bb: &BoundingBox| bb.coords).collect();
                let l = v.iter().map(|bb| bb.label).collect();
                (b, l)
            }
            _ => (Vec::new(), Vec::new()),
        };

        // SSD-style random IoU crop at original resolution (train only);
        // the crop frame becomes the new source frame for box scaling
        let mut src_w = w;
        let mut src_h = h;
        let mut rgb = dyn_img.to_rgb8();
        if self.augment {
            if let Some(rect) =
                super::augmentation::sample_crop(&mut rand::rng(), &boxes, w, h)
            {
                let (cb, cl) =
                    super::augmentation::apply_crop(&boxes, &labels, &rect);
                boxes = cb;
                labels = cl;
                rgb = image::imageops::crop_imm(
                    &rgb, rect[0], rect[1], rect[2], rect[3],
                )
                .to_image();
                src_w = rect[2];
                src_h = rect[3];
            }
        }

        // SSD-style random zoom-out (train only): embed the current frame
        // into a larger gray canvas so objects appear smaller; the canvas
        // becomes the new source frame for box scaling
        if self.augment {
            if let Some((scale, ox, oy)) = super::augmentation::sample_zoomout(
                &mut rand::rng(),
                src_w,
                src_h,
            ) {
                let (canvas, zb, cw, ch) = super::augmentation::apply_zoomout(
                    &rgb, &boxes, scale, ox, oy,
                );
                rgb = canvas;
                boxes = zb;
                src_w = cw;
                src_h = ch;
            }
        }

        // photometric distortion + optional horizontal flip (train only)
        rgb = super::augmentation::distort_image(rgb, &params);

        if params.hflip {
            rgb = super::augmentation::flip_image(&rgb);
        }
        let dyn_img = image::DynamicImage::ImageRgb8(rgb);

        // resize image to SSD input size
        let resized = img_resize_ssd(&dyn_img, self.input_w, self.input_h);

        // scale boxes to new size (still in [x,y,w,h] pixels)
        scale_coco_boxes(
            &mut boxes,
            src_w as f32,
            src_h as f32,
            self.input_w as f32,
            self.input_h as f32,
        );

        // convert to normalized cxcywh
        let mut boxes = coco_to_cxcywh_normalized(
            &boxes,
            self.input_w as f32,
            self.input_h as f32,
        );
        // mirror box centers if the image was mirrored
        if params.hflip {
            super::augmentation::flip_boxes(&mut boxes);
        }

        // extract raw pixels as Vec<u8> for device-agnostic batching
        let rgb_img = resized.to_rgb8();
        let raw_pixels = rgb_img.into_raw();
        let image_data = TensorData::new(
            raw_pixels,
            Shape::new([self.input_h as usize, self.input_w as usize, 3]),
        );

        return Ok(SSDSample {
            image_data,
            boxes,
            labels,
        });
    }
}

impl SSDDataset {
    pub fn num_classes(&self) -> usize {
        // scan all annotations in our subset and find the maximum label
        let mut max_label = 0;

        for &i in &self.indices {
            if let Ok(item) = self.inner.get(i) {
                if let Annotation::BoundingBoxes(v) = item.annotation {
                    for bb in v {
                        max_label = max_label.max(bb.label);
                    }
                }
            }
        }

        // labels are zero-based, so +1 gives the class count
        return max_label + 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::data::dataset::vision::ImageFolderDataset;

    const COCO_JSON: &str = "tests/dataset_coco.json";
    const COCO_IMAGES: &str = "tests/image_folder_coco";

    #[test]
    fn test_box_scaling_32_to_320() {
        let mut boxes = vec![[3.0, 4.0, 10.0, 12.0]];

        scale_coco_boxes(&mut boxes, 32.0, 32.0, 320.0, 320.0);

        let scaled = boxes[0];
        assert_eq!(scaled, [30.0, 40.0, 100.0, 120.0]);

        let norm = coco_to_cxcywh_normalized(&boxes, 320.0, 320.0)[0];

        assert!((norm[0] - 0.25).abs() < 1e-6);
        assert!((norm[1] - 0.3125).abs() < 1e-6);
        assert!((norm[2] - 0.3125).abs() < 1e-6);
        assert!((norm[3] - 0.375).abs() < 1e-6);
    }

    #[test]
    fn test_empty_annotations() {
        let coco =
            ImageFolderDataset::new_coco_detection(COCO_JSON, COCO_IMAGES)
                .unwrap();

        let indices: Vec<usize> = (0..coco.len()).collect();
        let dataset = SSDDataset::new(coco, 320, 320, indices, false);

        // Find an image with no boxes
        let sample_result =
            (0..dataset.len())
                .map(|i| dataset.get(i))
                .find(|res| match res {
                    Ok(s) => s.boxes.is_empty(),
                    Err(_) => true, // stop here to catch and surface the error
                });

        let sample = match sample_result {
            Some(Ok(s)) => s,
            Some(Err(e)) => {
                panic!("Dataset error encountered during scan: {:?}", e)
            }
            None => panic!("expected at least one empty annotation"),
        };

        assert!(sample.boxes.is_empty());
        assert!(sample.labels.is_empty());
    }

    #[test]
    fn test_ssd_dataset_with_coco() {
        // load the same test dataset that Burn uses
        let coco =
            ImageFolderDataset::new_coco_detection(COCO_JSON, COCO_IMAGES)
                .unwrap();

        let indices: Vec<usize> = (0..coco.len()).collect();
        let dataset = SSDDataset::new(coco, 320, 320, indices, false);

        let sample = dataset.get(0).expect("sample should exist");

        // image data shape is [H, W, C] before the batcher permutes it
        assert_eq!(sample.image_data.shape().dims(), [320, 320, 3]);

        // boxes normalized
        for b in &sample.boxes {
            assert!((0.0..=1.0).contains(&b[0]));
            assert!((0.0..=1.0).contains(&b[1]));
            assert!((0.0..=1.0).contains(&b[2]));
            assert!((0.0..=1.0).contains(&b[3]));
        }

        // labels exist
        assert!(!sample.labels.is_empty());
    }

    #[test]
    fn test_validation_split_is_deterministic() {
        let coco =
            ImageFolderDataset::new_coco_detection(COCO_JSON, COCO_IMAGES)
                .unwrap();
        let indices: Vec<usize> = (0..coco.len()).collect();
        let dataset = SSDDataset::new(coco, 320, 320, indices, false);
        let a = dataset.get(0).expect("sample should exist");
        let b = dataset.get(0).expect("sample should exist");
        assert_eq!(a.image_data, b.image_data);
        assert_eq!(a.boxes, b.boxes);
        assert_eq!(a.labels, b.labels);
    }

    #[test]
    fn test_train_split_augments() {
        let coco =
            ImageFolderDataset::new_coco_detection(COCO_JSON, COCO_IMAGES)
                .unwrap();
        let indices: Vec<usize> = (0..coco.len()).collect();
        let dataset = SSDDataset::new(coco, 320, 320, indices, true);
        let samples: Vec<SSDSample> = (0..4)
            .map(|_| dataset.get(0).expect("sample should exist"))
            .collect();
        // continuous jitter makes identical draws practically impossible
        let all_identical = samples
            .windows(2)
            .all(|w| w[0].image_data == w[1].image_data);
        assert!(!all_identical, "augment=true must alter the pixels");
    }

    #[test]
    fn test_subset_indices_mapping() {
        let coco1 =
            ImageFolderDataset::new_coco_detection(COCO_JSON, COCO_IMAGES)
                .unwrap();
        let coco2 =
            ImageFolderDataset::new_coco_detection(COCO_JSON, COCO_IMAGES)
                .unwrap();

        let full_len = coco1.len();
        assert!(full_len >= 2, "fixture must have at least 2 images");
        let full_indices: Vec<usize> = (0..full_len).collect();
        let full_dataset =
            SSDDataset::new(coco1, 320, 320, full_indices, false);

        // reversed pair: subset position 0 must reach the LAST full index,
        // so position != source and the mapping is genuinely exercised
        let subset_indices = vec![full_len - 1, 0];
        let subset_dataset =
            SSDDataset::new(coco2, 320, 320, subset_indices, false);

        assert_eq!(subset_dataset.len(), 2);

        // subset[0] must equal full[full_len - 1]
        let a = full_dataset.get(full_len - 1).unwrap();
        let b = subset_dataset.get(0).unwrap();
        assert_eq!(a.image_data, b.image_data);
        assert_eq!(a.boxes, b.boxes);
        assert_eq!(a.labels, b.labels);

        // subset[1] must equal full[0]
        let c = full_dataset.get(0).unwrap();
        let d = subset_dataset.get(1).unwrap();
        assert_eq!(c.image_data, d.image_data);
        assert_eq!(c.boxes, d.boxes);
        assert_eq!(c.boxes, d.boxes);
        assert_eq!(c.labels, d.labels);
    }
}
