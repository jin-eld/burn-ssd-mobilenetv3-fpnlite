use burn::{
    module::Module,
    nn::{
        conv::{Conv2d, Conv2dConfig},
        PaddingConfig2d,
    },
    tensor::{Device, Tensor},
};

use mobilenetv3::Relu6;

#[derive(Module, Debug)]
pub struct DepthwiseSeparableBlock {
    depthwise: Conv2d,
    pointwise: Conv2d,
    activation: Option<Relu6>,
}

impl DepthwiseSeparableBlock {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        device: &Device,
    ) -> Self {
        return Self::build(in_channels, out_channels, 1, true, device);
    }

    pub fn new_stride2(
        in_channels: usize,
        out_channels: usize,
        device: &Device,
    ) -> Self {
        return Self::build(in_channels, out_channels, 2, true, device);
    }

    /// Creates a depthwise separable convolution without a final activation.
    /// Used for raw classification logits and bounding box deltas.
    pub fn new_no_activation(
        in_channels: usize,
        out_channels: usize,
        device: &Device,
    ) -> Self {
        return Self::build(in_channels, out_channels, 1, false, device);
    }

    fn build(
        in_channels: usize,
        out_channels: usize,
        stride: usize,
        use_activation: bool,
        device: &Device,
    ) -> Self {
        let depthwise = Conv2dConfig::new([in_channels, in_channels], [3, 3])
            .with_stride([stride, stride])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_groups(in_channels)
            .init(device);

        let pointwise = Conv2dConfig::new([in_channels, out_channels], [1, 1])
            .with_stride([1, 1])
            .init(device);

        let activation = if use_activation {
            Some(Relu6::new())
        } else {
            None
        };

        return Self {
            depthwise,
            pointwise,
            activation,
        };
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x = self.depthwise.forward(x);
        let x = self.pointwise.forward(x);
        match &self.activation {
            Some(act) => act.forward(x),
            None => x,
        }
    }
}
