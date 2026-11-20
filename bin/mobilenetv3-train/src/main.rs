use argh::FromArgs;
use burn::tensor::{Device, DeviceType};

/// SSD-MobileNetV3-FPNLite training CLI.
#[derive(FromArgs)]
struct Args {
    /// path to the COCO-format JSON annotation file
    #[argh(option)]
    coco_json: String,

    /// path to the directory containing the training images
    #[argh(option)]
    coco_images: String,

    /// number of training epochs
    #[argh(option, default = "10")]
    epochs: usize,

    /// batch size for training and validation
    #[argh(option, default = "8")]
    batch_size: usize,

    /// random seed for data loader shuffling
    #[argh(option, default = "469")]
    seed: u64,

    /// save training output (checkpoints, logs, etc) to this directory
    #[argh(option, default = "String::from(\"training-output\")")]
    output: String,

    /// resume training from the latest checkpoint in the output directory
    #[argh(switch)]
    resume: bool,

    /// evaluate a checkpoint instead of training
    #[argh(switch)]
    eval: bool,

    /// path to the checkpoint file to evaluate (required if --eval is set)
    #[argh(option)]
    checkpoint: Option<String>,

    /// number of validation images to visualize with bounding boxes
    /// (requires --eval)
    #[argh(option)]
    visualize: Option<usize>,

    /// directory to save visualized images
    #[argh(option, default = "String::from(\"visualizations\")")]
    visualize_dir: String,

    /// score threshold for drawing boxes (default 0.3 to avoid clutter)
    #[argh(option, default = "0.3")]
    visualize_threshold: f32,

    /// initialize the backbone with ImageNet weights (PyTorch
    /// MobileNetV3-Large)
    #[cfg(feature = "pretrained")]
    #[argh(switch)]
    pretrained_backbone: bool,

    /// number of initial epochs to freeze the backbone (requires
    /// --pretrained-backbone)
    #[argh(option)]
    freeze_backbone_epochs: Option<usize>,

    /// base learning rate (defaults to 1e-3 for pretrained, 6e-3 for
    /// from-scratch)
    #[argh(option)]
    learning_rate: Option<f64>,

    /// enable distributed training on all available discrete GPUs
    #[argh(switch)]
    enable_ddp: bool,
}

fn main() {
    let args: Args = argh::from_env();

    if args.eval {
        let device = Device::wgpu(Default::default()); // no autodiff for eval
        let checkpoint_path = args.checkpoint.unwrap_or_else(|| {
            eprintln!("Error: --checkpoint is required when using --eval");
            std::process::exit(1);
        });

        let viz_config =
            args.visualize.map(|n| training::eval::VisualizeConfig {
                num_images: n,
                output_dir: args.visualize_dir.clone(),
                score_threshold: args.visualize_threshold,
            });

        if let Err(e) = training::eval::evaluate(
            &args.coco_json,
            &args.coco_images,
            &checkpoint_path,
            args.seed,
            &device,
            viz_config,
        ) {
            eprintln!("Evaluation failed: {}", e);
            std::process::exit(1);
        }
        return;
    }

    let devices = if args.enable_ddp {
        enumerate_discrete_gpus()
    } else {
        vec![Device::wgpu(Default::default())]
    };

    if devices.is_empty() {
        eprintln!("No discrete GPUs found");
        return;
    }

    if args.enable_ddp {
        println!("Using {} discrete GPU(s) for DDP training", devices.len());
    }

    #[cfg(feature = "pretrained")]
    let use_pretrained = args.pretrained_backbone;
    #[cfg(not(feature = "pretrained"))]
    let use_pretrained = false;

    let base_lr = args.learning_rate.unwrap_or_else(|| {
        if use_pretrained {
            1e-3
        } else {
            6e-3
        }
    });

    if let Err(e) = training::training::trainer::train(
        &args.coco_json,
        &args.coco_images,
        args.epochs,
        args.batch_size,
        args.seed,
        &args.output,
        args.resume,
        use_pretrained,
        args.freeze_backbone_epochs,
        base_lr,
        devices,
    ) {
        eprintln!("{}", e);
        std::process::exit(1);
    }
}

// CPU also shows up as a Vulkan device, but DDP crashes when the CPU
// is in the mix, we need to filter it out and use only actual GPUs
fn enumerate_discrete_gpus() -> Vec<Device> {
    let all_devices = Device::enumerate(DeviceType::Wgpu);
    let mut discrete = Vec::new();

    for device in all_devices.iter() {
        if let Some(desc) = device.description() {
            let name = desc.name.to_lowercase();
            // Filter out known software adapters
            let is_software = name.contains("llvmpipe")
                || name.contains("lavapipe")
                || name.contains("swiftshader");

            if !is_software {
                println!("Found discrete GPU: {}", desc.name);
                discrete.push(device.clone());
            } else {
                println!("Skipping software adapter: {}", desc.name);
            }
        }
    }

    return discrete;
}
