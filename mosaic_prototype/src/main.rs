use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender};
use std::thread;
use std::time::Duration;

use pyo3::prelude::*;

use rand::Rng;
use sha2::{Digest, Sha256};

/// A weight fragment exchanged between nodes.
#[derive(Debug, Clone)]
pub struct Fragment {
    pub node_id: usize,
    pub fragment_index: usize,
    pub data: Vec<u8>, // serialized weight chunk
    pub hash: String,  // SHA-256 hex digest
}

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
    pub rx: Receiver<NodeMessage>,
    pub tx_peers: Vec<Sender<NodeMessage>>,
}

impl Node {
    pub fn new(
        id: usize,
        model_weights: Vec<f32>,
        rx: Receiver<NodeMessage>,
        tx_peers: Vec<Sender<NodeMessage>>,
    ) -> Self {
        Self {
            id,
            model_weights,
            fragments: Vec::new(),
            received_fragments: HashMap::new(),
            rx,
            tx_peers,
        }
    }
}

pub fn weights_to_bytes(weights: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(weights).to_vec()
}

pub fn bytes_to_weights(bytes: &[u8]) -> Result<Vec<f32>, String> {
    bytemuck::try_cast_slice::<u8, f32>(bytes)
        .map(|s| s.to_vec())
        .map_err(|_| "Invalid byte length/alignment for f32 weights".to_string())
}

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

/// Helper function to compute the SHA-256 hash of a byte slice.
fn compute_hash(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    format!("{:x}", hasher.finalize())
}

//// The core lifecycle loop for each simulated node thread.
fn node_loop(mut node: Node, total_nodes: usize, rounds: usize) {
    let mut rng = rand::thread_rng();

    for round in 1..=rounds {
        println!("\n[Node {}] --- Starting Round {} ---", node.id, round);

        // 1. Train the model (Calling Python via PyO3)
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

        // 2. Fragment the updated weights
        let bytes = weights_to_bytes(&node.model_weights);
        // Split into K=2 chunks for simplicity
        let chunk_size = (bytes.len() + 1) / 2;

        // 3. Compute and store hash for each fragment
        node.fragments.clear(); // Clear outgoing cache from previous round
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

        // 4. Gossip: send each fragment to a random peer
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

        // Allow some time for messages to propagate through channels over the simulated network
        thread::sleep(Duration::from_millis(200));

        // 5 & 7. Listen for incoming fragments and verify hashes
        while let Ok(msg) = node.rx.try_recv() {
            match msg {
                NodeMessage::Fragment(f) => {
                    let computed = compute_hash(&f.data);
                    if computed == f.hash {
                        println!(
                            "[Node {}] Block Verification PASSED: Fragment {} from Node {}",
                            node.id, f.fragment_index, f.node_id
                        );
                        node.received_fragments
                            .insert((f.node_id, f.fragment_index), f);
                    } else {
                        println!(
                            "[Node {}] Block Verification FAILED (Hash mismatch): Fragment {} from Node {}",
                            node.id, f.fragment_index, f.node_id
                        );
                    }
                }
            }
        }

        // 8. Aggregate fragments (Stubbed until Step 8)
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
    // Start with a small dummy vector representing the flattened 784->128->10 network weights later
    let initial_weights = vec![0.5f32; 100];

    // Vectors to hold our channel halves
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

        let node = Node::new(i, initial_weights.clone(), rx, tx_peers);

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
