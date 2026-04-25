use std::collections::HashMap;

use pyo3::prelude::*;
use sha2::{Digest, Sha256};

use crate::blockchain;

/// Number of model fragments used in Mosaic Learning.
pub const K_FRAGMENTS: usize = 2;

/// A weight fragment exchanged between nodes.
#[derive(Debug, Clone)]
pub struct Fragment {
    pub node_id: usize,
    pub fragment_index: usize,
    pub data: Vec<u8>, // serialized weight chunk
    pub hash: String,  // SHA-256 hex digest
}

/// Convert model weights to raw bytes for transmission.
pub fn weights_to_bytes(weights: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(weights).to_vec()
}

/// Convert raw bytes back into model weights.
pub fn bytes_to_weights(bytes: &[u8]) -> Result<Vec<f32>, String> {
    bytemuck::try_cast_slice::<u8, f32>(bytes)
        .map(|s| s.to_vec())
        .map_err(|_| "Invalid byte length/alignment for f32 weights".to_string())
}

/// Compute SHA-256 hash of a byte slice.
pub fn compute_hash(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    format!("{:x}", hasher.finalize())
}

/// Call Python training for a node.
pub fn train_model(weights: Vec<f32>, node_id: usize) -> Vec<f32> {
    let start_idx = node_id * 64;
    let end_idx = start_idx + 64;
    let data_indices: Vec<usize> = (start_idx..end_idx).collect();

    Python::attach(|py| -> PyResult<Vec<f32>> {
        let sys = py.import("sys")?;
        let path = sys.getattr("path")?;
        path.call_method1("append", ("../python_training_module",))?;

        let trainer_module = py.import("trainer")?;
        let result = trainer_module.call_method1("train", (weights, data_indices))?;
        result.extract()
    })
    .unwrap_or_else(|e| {
        eprintln!(
            "[Rust] CRITICAL: Python execution failed for Node {}:\n{}",
            node_id, e
        );
        std::process::exit(1);
    })
}

/// Call Python evaluation for a node (accuracy on a subset).
pub fn evaluate_model(weights: Vec<f32>, node_id: usize) -> f32 {
    let start_idx = node_id * 1000;
    let end_idx = start_idx + 1000;
    let data_indices: Vec<usize> = (start_idx..end_idx).collect();

    Python::attach(|py| -> PyResult<f32> {
        let sys = py.import("sys")?;
        let path = sys.getattr("path")?;
        path.call_method1("append", ("../python_training_module",))?;

        let trainer_module = py.import("trainer")?;
        let result = trainer_module.call_method1("evaluate", (weights, data_indices))?;
        result.extract()
    })
    .unwrap_or_else(|e| {
        eprintln!(
            "[Rust] CRITICAL: Python evaluation failed for Node {}:\n{}",
            node_id, e
        );
        std::process::exit(1);
    })
}

/// Reassemble full weights from ordered fragments of a single origin node.
/// Returns None if any fragment is missing or if byte conversion fails.
pub fn assemble_model_from_fragments(
    fragments: &HashMap<(usize, usize), Fragment>,
    origin_id: usize,
    k: usize,
) -> Option<Vec<f32>> {
    let mut ordered: Vec<Option<Vec<u8>>> = vec![None; k];

    for idx in 0..k {
        if let Some(frag) = fragments.get(&(origin_id, idx)) {
            ordered[idx] = Some(frag.data.clone());
        } else {
            return None;
        }
    }

    let mut combined = Vec::new();
    for chunk in ordered {
        match chunk {
            Some(bytes) => combined.extend_from_slice(&bytes),
            None => return None,
        }
    }

    bytes_to_weights(&combined).ok()
}

/// Collect all complete models that can be reassembled from the fragment ledger.
pub fn collect_complete_models(
    fragments: &HashMap<(usize, usize), Fragment>,
    total_nodes: usize,
    k: usize,
) -> Vec<Vec<f32>> {
    let mut models = Vec::new();

    for origin_id in 0..total_nodes {
        if let Some(weights) = assemble_model_from_fragments(fragments, origin_id, k) {
            models.push(weights);
        }
    }

    models
}

/// Fragment-wise average across models.
pub fn average_models_fragmentwise(models: &[Vec<f32>], k: usize) -> Option<Vec<f32>> {
    if models.is_empty() {
        return None;
    }

    let len = models[0].len();
    if models.iter().any(|m| m.len() != len) {
        return None;
    }

    let chunk_size = (len + k - 1) / k;
    let mut averaged = Vec::with_capacity(len);

    for chunk_idx in 0..k {
        let start = chunk_idx * chunk_size;
        let end = ((chunk_idx + 1) * chunk_size).min(len);
        if start >= end {
            break;
        }

        for i in start..end {
            let mut sum = 0.0f32;
            for m in models {
                sum += m[i];
            }
            averaged.push(sum / models.len() as f32);
        }
    }

    if averaged.len() == len {
        Some(averaged)
    } else {
        None
    }
}

/// Commit local fragment hashes to the blockchain as a Merkle root.
/// Returns block hash if committed.
pub fn commit_merkle_root(
    ledger: &mut blockchain::MosaicLedger,
    fragment_hashes: &[String],
) -> Option<String> {
    let root = blockchain::merkle_root(fragment_hashes)?;
    ledger.record_merkle_root(root)
}
