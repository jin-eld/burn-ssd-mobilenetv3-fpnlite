# burn-ssd-mobilenetv3-fpnlite

SSD MobileNet V3 FPNLite implementation in Burn (0.22).

This project is still a work in progress, the goal is to be able to train an
SSD MobileNet FPNLite 320x320 model with an export possibility to TFLite for
final inference on the Coral Edge TPU.

## Current Status

* implemented SSD-MobilenetV3-FPNLite inference (320x320, per-class NMS)
* import of Pytorch `.pth` weights for MobileNetV3 "large" and "small"
  (ImageNet classification weights, used for transfer learning)
* implemented training (single GPU, targetting Vulkan/WGPU)
* transfer learning: ImageNet-pretrained backbone with an optional frozen
  warm-up phase (`--freeze-backbone-epochs`, two-phase training)
* training data augmentation: photometric distortion (brightness/contrast/
  hue), horizontal flip, and SSD-style RandomIoUCrop
* COCO-style mAP evaluation (0.50:0.95 plus a per-class AP table) and a
  bounding-box visualizer
* checkpointing and resume support
* focal classification loss + Smooth-L1 regression with SSD anchor matching
  (IoU >= 0.5 positive, < 0.4 negative, ignore band in between)

Current training results (COCO subset, ~3.4k images, 11 classes): a
171-epoch transfer-learning run reaches mAP@0.5 ~ 0.10 with several classes
already detecting reliably; still improving.

### In progress / missing

* TFLite export (design notes collected: y-first anchor/encoding order,
  sigmoid applied outside the postprocess op, `use_regular_nms=true`)
* multi GPU support: a DDP branch exists using
  `ExecutionStrategy::ddp`, but Vulkan/WGPU gradient collectives are not
  stable before Burn 0.23, so it is on hold until the 0.23 release
* further augmentation (e.g. RandomZoomOut) and class-imbalance work
* checkpoint-on-graceful-stop and resume UX improvements

## Project layout

```
lib/mobilenetv3   MobileNetV3 backbone + PyTorch weight import
lib/fpnlite       FPN-Lite feature pyramid blocks
lib/ssd           anchors, target matching, SSD-Lite head, box decoder,
                  postprocess, COCO mAP
lib/transforms    image transforms / normalizer used by the inference CLI
lib/training      dataset, batcher, augmentation, losses, trainer, eval
bin/mobilenetv3-cli    classification inference utility
bin/mobilenetv3-train  detection training + evaluation utility
```

## Running

### Inference

There is a mobilenetv3-cli utility for testing the current code.
```
Usage: mobilenetv3-cli <image_path> [-t <model-type>]

mobilenetv3-cli command line arguments

Positional Arguments:
  image_path        file name of the image for inference

Options:
  -t, --model-type  select model type, either "large" (default) or "small"
  --help, help      display usage information
```

`cargo run -- /path/to/image.jpg`

Running the cli utility without the `pretrained` feature will use an
empty model, which is only handy during development, but has no real value
otherwise.

### Training

There is a separate command line utility for training:

```
Usage: mobilenetv3-train --coco-json <coco-json> --coco-images <coco-images> 
                        [--epochs <epochs>] [--batch-size <batch-size>] 
                        [--seed <seed>] [--output <output>] [--resume] [--eval]
                        [--checkpoint <checkpoint>] [--visualize <visualize>] 
                        [--visualize-dir <visualize-dir>] 
                        [--visualize-threshold <visualize-threshold>] 
                        [--pretrained-backbone] 
                        [--freeze-backbone-epochs <freeze-backbone-epochs>] 
                        [--learning-rate <learning-rate>]

SSD-MobileNetV3-FPNLite training CLI.

Options:
  --coco-json       path to the COCO-format JSON annotation file
  --coco-images     path to the directory containing the training images
  --epochs          number of training epochs
  --batch-size      batch size for training and validation
  --seed            random seed for data loader shuffling
  --output          save training output (checkpoints, logs, etc) to this
                    directory
  --resume          resume training from the latest checkpoint in the output
                    directory
  --eval            evaluate a checkpoint instead of training
  --checkpoint      path to the checkpoint file to evaluate (required if --eval
                    is set)
  --visualize       number of validation images to visualize with bounding boxes
                    (requires --eval)
  --visualize-dir   directory to save visualized images
  --visualize-threshold
                    score threshold for drawing boxes (default 0.3 to avoid
                    clutter)
  --pretrained-backbone
                    initialize the backbone with ImageNet weights (PyTorch
                    MobileNetV3-Large)
  --freeze-backbone-epochs
                    number of initial epochs to freeze the backbone (requires
                    --pretrained-backbone)
  --learning-rate   base learning rate (defaults to 1e-3 for pretrained, 6e-3
                    for from-scratch)
  --help, help      display usage information
```

Example (transfer learning, the recommended recipe):
```
cargo run --release --bin mobilenetv3-train -- \
          --coco-json /path/to/coco/labels.json \
          --coco-images /path/to/coco/imagedata \
          --pretrained-backbone --freeze-backbone-epochs 5 \
          --epochs 300 --seed 469 --output run-300ep
```

### Evaluation

Evaluation reproduces the seeded validation split of a training run and
prints aggregate plus per-class mAP:

```
cargo run --release --bin mobilenetv3-train -- \
          --eval --checkpoint run-300ep/checkpoint/model-300.bpk \
          --coco-json /path/to/coco/labels.json \
          --coco-images /path/to/coco/imagedata \
          --seed 469 --visualize 5 --visualize-threshold 0.3
```

Note: the same `--seed` as the training run must be passed so that the
validation split matches.

## AI assistance

This is a Qwen-assisted project: architecture decisions, code reviews, the
test suite and most debugging sessions were done in
pair-programming conversations with Qwen 3.8 Max, the large language model by
Alibaba. Project state is carried between sessions in structured "SyncMemo"
documents, which keeps the collaboration reproducible across chat sessions.
