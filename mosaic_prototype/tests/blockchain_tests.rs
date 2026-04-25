#[path = "../src/blockchain.rs"]
mod blockchain;

use blockchain::{merkle_proof, merkle_root, verify_merkle_proof, MosaicLedger};

fn sample_hashes() -> Vec<String> {
    vec!["a", "b", "c", "d"]
        .into_iter()
        .map(|s| s.to_string())
        .collect()
}

#[test]
fn merkle_root_is_stable() {
    let hashes = sample_hashes();
    let r1 = merkle_root(&hashes).unwrap();
    let r2 = merkle_root(&hashes).unwrap();
    assert_eq!(r1, r2);
}

#[test]
fn merkle_proof_verifies() {
    let hashes = sample_hashes();
    let root = merkle_root(&hashes).unwrap();
    let index = 2;
    let proof = merkle_proof(&hashes, index).unwrap();

    let ok = verify_merkle_proof(&hashes[index], &proof, index, &root);
    assert!(ok);
}

#[test]
fn merkle_proof_rejects_tamper() {
    let hashes = sample_hashes();
    let root = merkle_root(&hashes).unwrap();
    let index = 1;
    let proof = merkle_proof(&hashes, index).unwrap();

    let ok = verify_merkle_proof("tampered", &proof, index, &root);
    assert!(!ok);
}

#[test]
fn ledger_records_root() {
    let mut ledger = MosaicLedger::new(1);
    let hashes = sample_hashes();
    let root = merkle_root(&hashes).unwrap();

    let block_hash = ledger.record_merkle_root(root.clone());
    assert!(block_hash.is_some());
    assert_eq!(ledger.latest_root().unwrap(), root);
    assert!(ledger.height() >= 2);
}
