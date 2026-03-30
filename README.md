# Mosaic Learning Prototype (Rust + Python + PyO3)

This repository is a prototype of a mosaic learning system. The Rust side orchestrates multiple simulated nodes (threads), each training a local model in Python (PyTorch) and gossiping hashed model fragments to peers. Blockchain verification is stubbed as hash checks.

## Components
- `mosaic_prototype/` (Rust): multi-node simulation, fragmenting, hashing, gossip, verification.
- `python_training_module/` (Python): PyTorch training logic for a small MLP on MNIST.

## Requirements
- Rust toolchain (stable)
- Python 3.14
- PyTorch + Torchvision installed in the active Python environment

## Python setup
Activate your Python environment, then install dependencies:
- `torch`
- `torchvision`

## Run Python training standalone
From the Python module directory:
- `cd /path/to/python_training_module`
- `python trainer.py`

You should see a successful training run and a returned weight length of 101770.

## Run the Rust simulation
From the Rust project directory:
- `cd /path/to/mosaic_prototype`
- `cargo run`

Expected behavior:
- Each node starts a training round.
- Nodes call Python to train.
- Weights are fragmented, hashed, and gossiped to peers.
- Each node verifies fragments by hash and stores them.

## Architecture summary
Each node thread owns:
- Local model weights (`Vec<f32>`)
- A channel receiver for incoming fragments
- A set of senders to peers for gossip

Training is local to each node. Only fragments of model weights are exchanged. This simulates data locality and distributed learning behavior.

## Notes
- The first round prints a Python warning about weight size mismatch. This is expected because the Rust side begins with a dummy weight vector. After round 1, all nodes hold the correct weight size.
- Blockchain integration is stubbed; hash verification stands in for ledger validation.
