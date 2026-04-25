use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender};
use std::thread;
use std::time::Duration;

use pyo3::prelude::*;

use rand::Rng;

mod blockchain;
mod mosaic;
use blockchain::{MosaicLedger, merkle_proof, merkle_root, verify_merkle_proof};
use mosaic::{
    Fragment, K_FRAGMENTS, average_models_fragmentwise, collect_complete_models,
    commit_merkle_root, compute_hash, evaluate_model, train_model, weights_to_bytes,
};

// Fragment is defined in mosaic module.

/// Messages carried over channels.
#[derive(Debug, Clone)]
pub enum NodeMessage {
    Fragment(Fragment),
}

/// Core node state for simulation.
pub struct Node {
    pub id: usize,
    pub model_weights: Vec<f32>,
    pub fragments: Vec<Fragment>,
    pub received_fragments: HashMap<(usize, usize), Fragment>,
    pub ledger: MosaicLedger,
    pub rx: Receiver<NodeMessage>,
    pub tx_peers: Vec<Sender<NodeMessage>>,
}

impl Node {
    pub fn new(
        id: usize,
        model_weights: Vec<f32>,
        ledger: MosaicLedger,
        rx: Receiver<NodeMessage>,
        tx_peers: Vec<Sender<NodeMessage>>,
    ) -> Self {
        Self {
            id,
            model_weights,
            fragments: Vec::new(),
            received_fragments: HashMap::new(),
            ledger,
            rx,
            tx_peers,
        }
    }
}

//// The core lifecycle loop for each simulated node thread.
fn node_loop(mut node: Node, total_nodes: usize, rounds: usize) {
    let mut rng = rand::thread_rng();

    for round in 1..=rounds {
        println!("\n[Node {}] --- Starting Round {} ---", node.id, round);

        //  Train the model (Calling Python via PyO3)
        println!(
            "[Node {}] Initiating local training (Calling Python)...",
            node.id
        );

        // We pass a clone of the weights into Python, and replace our local state
        // with the newly updated weights returned by the PyTorch optimizer.
        node.model_weights = train_model(node.model_weights.clone(), node.id);

        println!(
            "[Node {}] Local training complete. Weight vector size: {}",
            node.id,
            node.model_weights.len()
        );

        //  Fragment the updated weights
        let bytes = weights_to_bytes(&node.model_weights);
        let chunk_size = (bytes.len() + K_FRAGMENTS - 1) / K_FRAGMENTS;

        // Compute and store hash for each fragment
        node.fragments.clear(); // Clear outgoing fragments from previous round
        for (i, chunk) in bytes.chunks(chunk_size).enumerate() {
            let data = chunk.to_vec();
            let hash = compute_hash(&data);

            let fragment = Fragment {
                node_id: node.id,
                fragment_index: i,
                data,
                hash,
            };
            node.fragments.push(fragment);
        }

        // Store own fragments for aggregation
        for frag in &node.fragments {
            node.received_fragments
                .insert((frag.node_id, frag.fragment_index), frag.clone());
        }

        // Commit Merkle root of local fragments to blockchain
        let fragment_hashes: Vec<String> = node.fragments.iter().map(|f| f.hash.clone()).collect();
        if let Some(root) = merkle_root(&fragment_hashes) {
            if let Some(block_hash) = commit_merkle_root(&mut node.ledger, &fragment_hashes) {
                println!(
                    "[Node {}] Committed Merkle root {} to blockchain (block {}).",
                    node.id, root, block_hash
                );
            }
        }

        // Gossip: send each fragment to a random peer
        for frag in &node.fragments {
            let target_peer = rng.gen_range(0..total_nodes);
            if let Err(e) = node.tx_peers[target_peer].send(NodeMessage::Fragment(frag.clone())) {
                println!(
                    "[Node {}] Failed to send to peer {}: {}",
                    node.id, target_peer, e
                );
            } else {
                println!(
                    "[Node {}] Gossiped fragment {} to Node {}",
                    node.id, frag.fragment_index, target_peer
                );
            }
        }

        thread::sleep(Duration::from_millis(200));

        //  Listen for incoming fragments and verify hashes
        while let Ok(msg) = node.rx.try_recv() {
            match msg {
                NodeMessage::Fragment(f) => {
                    let computed = compute_hash(&f.data);
                    if computed == f.hash {
                        let mut hashes: Vec<(usize, String)> = Vec::new();
                        for idx in 0..K_FRAGMENTS {
                            if idx == f.fragment_index {
                                hashes.push((idx, f.hash.clone()));
                            } else if let Some(existing) =
                                node.received_fragments.get(&(f.node_id, idx))
                            {
                                hashes.push((idx, existing.hash.clone()));
                            }
                        }

                        let mut merkle_ok = true;
                        if hashes.len() == K_FRAGMENTS {
                            hashes.sort_by_key(|(i, _)| *i);
                            let ordered: Vec<String> = hashes.into_iter().map(|(_, h)| h).collect();
                            if let Some(root) = merkle_root(&ordered) {
                                if let Some(chain_root) = node.ledger.latest_root() {
                                    if chain_root == root {
                                        if let Some(proof) =
                                            merkle_proof(&ordered, f.fragment_index)
                                        {
                                            merkle_ok = verify_merkle_proof(
                                                &f.hash,
                                                &proof,
                                                f.fragment_index,
                                                &root,
                                            );
                                        } else {
                                            merkle_ok = false;
                                        }
                                    } else {
                                        merkle_ok = false;
                                    }
                                } else {
                                    merkle_ok = false;
                                }
                            } else {
                                merkle_ok = false;
                            }
                        }

                        if merkle_ok {
                            println!(
                                "[Node {}] Block Verification PASSED: Fragment {} from Node {}",
                                node.id, f.fragment_index, f.node_id
                            );
                            node.received_fragments
                                .insert((f.node_id, f.fragment_index), f);
                        } else {
                            println!(
                                "[Node {}] Merkle Verification FAILED: Fragment {} from Node {}",
                                node.id, f.fragment_index, f.node_id
                            );
                        }
                    } else {
                        println!(
                            "[Node {}] Block Verification FAILED (Hash mismatch): Fragment {} from Node {}",
                            node.id, f.fragment_index, f.node_id
                        );
                    }
                }
            }
        }

        let models = collect_complete_models(&node.received_fragments, total_nodes, K_FRAGMENTS);
        if let Some(averaged) = average_models_fragmentwise(&models, K_FRAGMENTS) {
            node.model_weights = averaged;
            println!(
                "[Node {}] Aggregated {} models (fragment-wise average).",
                node.id,
                models.len()
            );
        }

        let accuracy = evaluate_model(node.model_weights.clone(), node.id);
        println!(
            "[Node {}] Evaluation accuracy (subset): {:.4}",
            node.id, accuracy
        );

        println!(
            "[Node {}] End of round {}. Total verified fragments in local ledger: {}",
            node.id,
            round,
            node.received_fragments.len()
        );

        // Simulate round synchronization barrier
        thread::sleep(Duration::from_millis(1000));
    }
}

fn main() {
    Python::initialize();
    let num_nodes = 3;
    let num_rounds = 3;

    let initial_weights = vec![0.5f32; 100];

    let mut senders = Vec::new();
    let mut receivers = Vec::new();

    // Setup channels: one Rx per node, all nodes get a copy of every Tx
    for _ in 0..num_nodes {
        let (tx, rx) = std::sync::mpsc::channel();
        senders.push(tx);
        receivers.push(rx);
    }

    let mut thread_handles = Vec::new();

    // Spawn node threads
    for i in 0..num_nodes {
        // Extract the specific receiver for this node
        let rx = receivers.remove(0);
        // Clone all senders so this node can transmit to anyone
        let tx_peers = senders.clone();

        let ledger = MosaicLedger::new(1);
        let node = Node::new(i, initial_weights.clone(), ledger, rx, tx_peers);

        // Spawn OS-level thread for the node
        let handle = thread::spawn(move || {
            node_loop(node, num_nodes, num_rounds);
        });

        thread_handles.push(handle);
    }

    // Await thread completion (join the simulation)
    for handle in thread_handles {
        handle.join().unwrap();
    }

    println!("Simulation complete.");
}
