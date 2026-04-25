use mosaic_prototype::mosaic::evaluate_model;

/// Optional Python bridge smoke test.
/// Run explicitly with: cargo test -- --ignored
#[test]
#[ignore]
fn python_bridge_smoke_test() {
    let weights = vec![0.5f32; 100];
    let acc = evaluate_model(weights, 0);
    assert!(acc >= 0.0 && acc <= 1.0);
}
