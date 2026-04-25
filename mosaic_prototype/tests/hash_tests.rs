use mosaic_prototype::mosaic::compute_hash;

#[test]
fn hash_is_deterministic() {
    let data = b"hello world";
    let h1 = compute_hash(data);
    let h2 = compute_hash(data);
    assert_eq!(h1, h2);
}

#[test]
fn hash_changes_with_input() {
    let h1 = compute_hash(b"data-1");
    let h2 = compute_hash(b"data-2");
    assert_ne!(h1, h2);
}
