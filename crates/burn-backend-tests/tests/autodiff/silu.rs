use super::*;
use burn_tensor::{TensorData, Tolerance, activation};

#[test]
fn should_diff_silu_with_nonuniform_upstream_gradient() {
    let device = AutodiffDevice::new();
    let input = TestTensor::<1>::from_floats([-2.0, -0.5, 0.0, 1.5], &device).require_grad();
    let upstream = TestTensor::<1>::from_floats([0.25, -2.0, 3.0, 0.5], &device);

    let output = activation::silu(input.clone()) * upstream;
    let grads = output.sum().backward();
    let actual = input.grad(&grads).unwrap();

    let expected = TensorData::from([-0.022696063, -0.52007765, 1.5, 0.5206471]);
    actual
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::absolute(1e-5));
}
