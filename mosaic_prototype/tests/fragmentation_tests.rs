use std::collections::HashMap;

use mosaic_prototype::mosaic::{
    Fragment, K_FRAGMENTS, assemble_model_from_fragments, bytes_to_weights, compute_hash,
    weights_to_bytes,
};

#[test]
fn weights_roundtrip_bytes() {
    let weights = vec![0.1f32, -2.5, 3.25, 4.0];
    let bytes = weights_to_bytes(&weights);
    let back = bytes_to_weights(&bytes).expect("bytes to weights should succeed");
    assert_eq!(weights, back);
}

#[test]
fn assemble_from_fragments_reconstructs_model() {
    let weights: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let bytes = weights_to_bytes(&weights);
    let chunk_size = (bytes.len() + K_FRAGMENTS - 1) / K_FRAGMENTS;

    let mut map: HashMap<(usize, usize), Fragment> = HashMap::new();
    for (i, chunk) in bytes.chunks(chunk_size).enumerate() {
        let data = chunk.to_vec();
        let hash = compute_hash(&data);
        let frag = Fragment {
            node_id: 0,
            fragment_index: i,
            data,
            hash,
        };
        map.insert((0, i), frag);
    }

    let rebuilt = assemble_model_from_fragments(&map, 0, K_FRAGMENTS)
        .expect("should reconstruct when all fragments exist");
    assert_eq!(weights, rebuilt);
}
