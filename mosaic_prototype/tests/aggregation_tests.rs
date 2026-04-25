use mosaic_prototype::mosaic::{K_FRAGMENTS, average_models_fragmentwise};

#[test]
fn fragmentwise_average_two_models() {
    let m1 = vec![1.0f32, 2.0, 3.0, 4.0];
    let m2 = vec![3.0f32, 4.0, 5.0, 6.0];

    let averaged =
        average_models_fragmentwise(&[m1, m2], K_FRAGMENTS).expect("average should succeed");

    assert_eq!(averaged, vec![2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn fragmentwise_average_rejects_mismatched_lengths() {
    let m1 = vec![1.0f32, 2.0, 3.0];
    let m2 = vec![4.0f32, 5.0];

    let averaged = average_models_fragmentwise(&[m1, m2], K_FRAGMENTS);
    assert!(averaged.is_none());
}

#[test]
fn fragmentwise_average_empty_input() {
    let averaged = average_models_fragmentwise(&[], K_FRAGMENTS);
    assert!(averaged.is_none());
}
