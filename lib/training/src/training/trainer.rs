use burn::{
    data::dataloader::{DataLoaderBuilder, Dataset},
    optim::{
        decay::WeightDecayConfig,
        lr_scheduler::{
            cosine::CosineAnnealingLrSchedulerConfig, LrSchedulerRecord,
        },
        momentum::MomentumConfig,
        SgdConfig,
    },
    store::ModuleRecord,
    tensor::{
        distributed::{DistributedConfig, ReduceOperation},
        Device,
    },
    train::{
        metric::LossMetric, ExecutionStrategy, Learner, SupervisedTraining,
        TrainingStrategy,
    },
};

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::path::{Path, PathBuf};

use crate::dataset::{SSDBatcher, SSDDataset};
use crate::loss::SSDLoss;
use crate::target::{matcher::Matcher, target_encoder::SSDTargetEncoder};
use crate::training::ssd_output::{
    AvgScalarMetric, ClsLossInput, PosCountInput, RegLossInput,
};
use crate::training::ssd_train_step::SSDTrainModel;

use mobilenetv3::MobileNetV3Arch;

#[cfg(feature = "pretrained")]
use mobilenetv3::{weights, MobileNetV3PretrainedConfig};

use ssd::model::SSDLiteMobileNetV3;

// Generate a deterministic 90/10 train/valid split of indices.
// Will be used by both the trainer and the standalone mAP evaluator to ensure
// they operate on the exact same held-out validation set.
pub fn split_indices(total_size: usize, seed: u64) -> (Vec<usize>, Vec<usize>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut all_indices: Vec<usize> = (0..total_size).collect();
    all_indices.shuffle(&mut rng);
    let split_point = (total_size as f64 * 0.9).round() as usize;
    let train_indices = all_indices[..split_point].to_vec();
    let valid_indices = all_indices[split_point..].to_vec();

    return (train_indices, valid_indices);
}

// Scans the checkpoint directory for `model-*.bpk` files and returns the
// highest epoch number.
// Returns `Ok(None)` if the directory exists but contains no valid checkpoints.
fn find_latest_checkpoint(
    checkpoint_dir: &Path,
) -> Result<Option<usize>, String> {
    let mut latest = 0;
    let entries = std::fs::read_dir(checkpoint_dir).map_err(|e| {
        format!(
            "Failed to read checkpoint directory {:?}: {}",
            checkpoint_dir, e
        )
    })?;

    for entry in entries.flatten() {
        let path = entry.path();
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            if name.starts_with("model-") && name.ends_with(".bpk") {
                if let Some(num_str) = name
                    .strip_prefix("model-")
                    .and_then(|s| s.strip_suffix(".bpk"))
                {
                    if let Ok(epoch) = num_str.parse::<usize>() {
                        latest = latest.max(epoch);
                    }
                }
            }
        }
    }

    if latest == 0 {
        return Ok(None);
    }
    return Ok(Some(latest));
}

/// Build the SSD model around a MobileNetV3-Large backbone hydrated with
/// ImageNet weights (PyTorch). The classifier head is loaded too but never
/// used — `forward_features` only touches the feature layers.
#[cfg(feature = "pretrained")]
fn load_ssd_with_pretrained_backbone(
    num_classes: usize,
    device: &Device,
) -> Result<SSDLiteMobileNetV3, String> {
    use burn_store::ModuleSnapshot;

    // Hydrate a bare MobileNetV3-Large using the proven CLI path
    // (downloads the weights and applies the PyTorch key remappings).
    let (mut backbone, mut store) =
        MobileNetV3PretrainedConfig::new(weights::MobileNetV3::PyTorchLarge)
            .init(device)
            .map_err(|e| {
                format!("Failed to init pretrained backbone: {}", e)
            })?;

    let result = backbone
        .load_from(&mut store)
        .map_err(|e| format!("Failed to load ImageNet weights: {}", e))?;
    println!(
        "Pretrained backbone: applied {} tensors",
        result.applied.len()
    );
    if !result.missing.is_empty() {
        println!("  missing: {:?}", result.missing);
    }

    return Ok(SSDLiteMobileNetV3::with_backbone(
        backbone,
        MobileNetV3Arch::Large,
        num_classes,
        device,
    ));
}

pub fn train(
    coco_json: &str,
    coco_images: &str,
    epochs: usize,
    batch_size: usize,
    seed: u64,
    output: &str,
    resume: bool,
    pretrained_backbone: bool,
    freeze_backbone_epochs: Option<usize>,
    base_lr: f64,
    devices: Vec<Device>,
) -> Result<(), String> {
    let input_w = 320;
    let input_h = 320;

    if devices.is_empty() {
        return Err("Can't start training with zero devices!".into());
    }

    // Use the first device as the main device for model init and dataloaders
    let device = devices[0].clone().autodiff();

    if let Some(freeze_epochs) = freeze_backbone_epochs {
        if !pretrained_backbone {
            return Err(
                "--freeze-backbone-epochs requires --pretrained-backbone"
                    .into(),
            );
        }
        if resume {
            return Err(
                "Cannot use --freeze-backbone-epochs with --resume".into()
            );
        }
        if freeze_epochs >= epochs {
            return Err(format!(
                "--freeze-backbone-epochs {} must be less than --epochs {}",
                freeze_epochs, epochs
            ));
        }
    }

    let checkpoint_dir = PathBuf::from(output).join("checkpoint");
    let epochs_file = PathBuf::from(output).join("epochs.txt");
    let mut start_epoch = 0;
    let mut total_epochs = epochs;

    if resume && pretrained_backbone {
        return Err("Cannot use --pretrained-backbone with --resume. \
          The checkpoint already contains the trained model weights."
            .into());
    }

    if resume {
        if !checkpoint_dir.exists() {
            return Err(format!(
                "Cannot resume: checkpoint directory {:?} does not exist. Did you pass the wrong --output directory?",
                checkpoint_dir
            ));
        }
        // enforce the originally configured epochs for schedule consistency
        if epochs_file.exists() {
            let saved_str = std::fs::read_to_string(&epochs_file).unwrap();
            if let Ok(saved) = saved_str.trim().parse::<usize>() {
                if saved != epochs {
                    println!(
                        "Note: overriding --epochs {} with saved value {} for cosine schedule consistency.",
                        epochs, saved
                    );
                }
                total_epochs = saved;
            }
        }
        match find_latest_checkpoint(&checkpoint_dir)? {
            Some(epoch) => {
                println!("Resuming from epoch {}", epoch);
                start_epoch = epoch;
            }
            None => {
                return Err(format!(
                    "Cannot resume: no checkpoint files found in {:?}",
                    checkpoint_dir
                ));
            }
        }
    } else {
        // save the epoch configuration for future resumes
        std::fs::create_dir_all(output)
            .map_err(|e| format!("Failed to create output dir: {}", e))?;
        std::fs::write(&epochs_file, total_epochs.to_string())
            .map_err(|e| format!("Failed to write epochs.txt: {}", e))?;
    }

    // Determine phase boundaries
    // Each phase is (num_epochs_for_this_phase, freeze_backbone)
    let mut phases: Vec<(usize, bool)> = Vec::new();
    if let Some(freeze_epochs) = freeze_backbone_epochs {
        phases.push((freeze_epochs, true));
        phases.push((total_epochs, false));
    } else {
        phases.push((total_epochs, false));
    }

    let mut current_epoch = start_epoch;

    for (phase_num_epochs, freeze_backbone) in phases {
        if current_epoch >= phase_num_epochs {
            // This phase is already completed (e.g. resuming past the freeze phase)
            continue;
        }

        println!(
            "\n=== Starting training phase: epochs {} to {} (freeze_backbone: {}) ===",
            current_epoch, phase_num_epochs, freeze_backbone
        );

        // 1. Build datasets and dataloaders
        // ImageFolderDataset is not Clone, need to build it twice
        let inner_train =
            burn::data::dataset::vision::ImageFolderDataset::new_coco_detection(
                coco_json,
                coco_images,
            )
            .map_err(|e| {
                format!("Failed to load COCO dataset (training): {}", e)
            })?;

        let inner_valid =
            burn::data::dataset::vision::ImageFolderDataset::new_coco_detection(
                coco_json,
                coco_images,
            )
            .map_err(|e| {
                format!("Failed to load COCO dataset (validation): {}", e)
            })?;

        // create a seeded split (90% train, 10% valid)
        let total_size = inner_train.len();
        let (train_indices, valid_indices) = split_indices(total_size, seed);

        if current_epoch == 0 {
            println!(
                "Dataset split: {} training images, {} validation images",
                train_indices.len(),
                valid_indices.len()
            );
        }

        let dataset_train =
            SSDDataset::new(inner_train, input_w, input_h, train_indices, true);
        let dataset_valid = SSDDataset::new(
            inner_valid,
            input_w,
            input_h,
            valid_indices,
            false,
        );

        let num_classes = dataset_train.num_classes();
        let dataset_size = dataset_train.len();

        let batcher_train = SSDBatcher::new();
        let batcher_valid = SSDBatcher::new();

        let train_loader = DataLoaderBuilder::new(batcher_train)
            .batch_size(batch_size)
            .shuffle(seed)
            .set_device(device.clone())
            .build(dataset_train);

        let valid_loader = DataLoaderBuilder::new(batcher_valid)
            .batch_size(batch_size)
            .shuffle(seed + 1)
            .set_device(device.clone())
            .build(dataset_valid);

        // 2. Build model
        let model = if pretrained_backbone && current_epoch == 0 {
            #[cfg(feature = "pretrained")]
            {
                load_ssd_with_pretrained_backbone(num_classes, &device)?
            }
            #[cfg(not(feature = "pretrained"))]
            {
                // The CLI gates this flag behind the feature, so this is
                // unreachable.
                unreachable!(
                    "pretrained_backbone cannot be true without the feature"
                );
            }
        } else {
            SSDLiteMobileNetV3::new(
                MobileNetV3Arch::Large,
                num_classes,
                &device,
            )
        };

        let matcher = Matcher::new(0.5, 0.4);
        let encoder = SSDTargetEncoder::new(matcher);
        let loss_fn = SSDLoss::new(1.0, 1.0);

        let anchors =
            model.generate_anchors_for_input(input_w, input_h, &device);

        let mut train_model = SSDTrainModel {
            model,
            anchors: anchors,
            encoder: encoder,
            loss_fn: loss_fn,
        };

        if freeze_backbone {
            println!(
                "Freezing backbone (gradients and BN training flags disabled)."
            );
            train_model.model = train_model.model.freeze_backbone();
        } else if pretrained_backbone && freeze_backbone_epochs.is_some() {
            println!("Unfreezing backbone for the remainder of training.");
        }

        // 3. Optimizer and Scheduler
        // calculate total iterations for the cosine schedule (always based on
        // total_epochs)
        let steps_per_epoch = dataset_size.div_ceil(batch_size);
        let num_iters = total_epochs * steps_per_epoch;

        let mut optim = SgdConfig::new()
            .with_momentum(Some(
                MomentumConfig::new().with_momentum(0.9).with_dampening(0.0),
            ))
            .with_weight_decay(Some(WeightDecayConfig::new(4e-5_f32)))
            .init();

        // load the optimizer state before passing it to the learner
        if current_epoch > 0 {
            let optim_path =
                checkpoint_dir.join(format!("optim-{}.bpk", current_epoch));
            optim = optim.load(&optim_path).map_err(|e| {
                format!(
                    "Failed to load optimizer record from {:?}: {:?}",
                    optim_path, e
                )
            })?;
        }

        let scheduler =
            CosineAnnealingLrSchedulerConfig::new(base_lr, num_iters)
                .with_min_lr(0.0)
                .init()
                .map_err(|e| {
                    format!("Failed to init cosine scheduler: {}", e)
                })?;

        let mut learner = Learner::new(train_model, optim, scheduler);

        // 4. Load model and scheduler from checkpoint
        if current_epoch > 0 {
            let model_path =
                checkpoint_dir.join(format!("model-{}.bpk", current_epoch));
            let sched_path =
                checkpoint_dir.join(format!("scheduler-{}.bpk", current_epoch));

            let model_record =
                ModuleRecord::load(&model_path).map_err(|e| {
                    format!(
                        "Failed to load model record from {:?}: {:?}",
                        model_path, e
                    )
                })?;

            let sched_record =
                LrSchedulerRecord::load(&sched_path).map_err(|e| {
                    format!(
                        "Failed to load scheduler record from {:?}: {:?}",
                        sched_path, e
                    )
                })?;

            learner.load_model(model_record);
            learner.load_scheduler(sched_record);
        }

        // 5. Setup and launch training
        let mut training =
            SupervisedTraining::new(output, train_loader, valid_loader)
                .metric_train_numeric(LossMetric::new())
                .metric_valid_numeric(LossMetric::new())
                .metric_train_numeric(AvgScalarMetric::<ClsLossInput>::new(
                    "Loss Cls",
                ))
                .metric_valid_numeric(AvgScalarMetric::<ClsLossInput>::new(
                    "Loss Cls",
                ))
                .metric_train_numeric(AvgScalarMetric::<RegLossInput>::new(
                    "Loss Reg",
                ))
                .metric_valid_numeric(AvgScalarMetric::<RegLossInput>::new(
                    "Loss Reg",
                ))
                .metric_train_numeric(AvgScalarMetric::<PosCountInput>::new(
                    "Pos Anchors",
                ))
                .metric_valid_numeric(AvgScalarMetric::<PosCountInput>::new(
                    "Pos Anchors",
                ))
                .num_epochs(phase_num_epochs)
                .with_default_checkpointers();

        if devices.len() > 1 {
            println!(
                "Injecting DDP strategy across {} devices...",
                devices.len()
            );
            let strategy = ExecutionStrategy::ddp(
                devices.clone(),
                DistributedConfig {
                    all_reduce_op: ReduceOperation::Mean,
                },
            );
            training = training
                .with_training_strategy(TrainingStrategy::Default(strategy));
        }

        // Tell the training loop to start counting from the resumed epoch
        if current_epoch > 0 {
            training = training.checkpoint(current_epoch);
        }

        let training = training.summary();
        let result = training.launch(learner);

        // Burn 0.22 stops training silently on metric/dataloader/checkpointer
        // errors instead of panicking, so we must check the result.
        if let Some(err) = result.error {
            return Err(format!("Training stopped due to error: {:?}", err));
        }

        if let Some(interrupted) = result.interrupted {
            return Err(format!("Training was interrupted: {:?}", interrupted));
        }

        current_epoch = phase_num_epochs;
    }

    println!("Training complete!");
    return Ok(());
}
