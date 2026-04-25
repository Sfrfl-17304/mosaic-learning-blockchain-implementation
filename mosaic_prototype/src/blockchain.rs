use sha2::{Digest, Sha256};
use std::time::{SystemTime, UNIX_EPOCH};

pub fn merkle_root(hashes: &[String]) -> Option<String> {
    if hashes.is_empty() {
        return None;
    }

    let mut level = hashes.to_vec();
    while level.len() > 1 {
        if level.len() % 2 != 0 {
            if let Some(last) = level.last().cloned() {
                level.push(last);
            }
        }

        let mut next = Vec::with_capacity((level.len() + 1) / 2);
        for pair in level.chunks(2) {
            let combined = format!("{}{}", pair[0], pair[1]);
            next.push(hash_str(&combined));
        }
        level = next;
    }

    level.first().cloned()
}

pub fn merkle_proof(hashes: &[String], index: usize) -> Option<Vec<String>> {
    if hashes.is_empty() || index >= hashes.len() {
        return None;
    }

    let mut proof = Vec::new();
    let mut idx = index;
    let mut level = hashes.to_vec();

    while level.len() > 1 {
        if level.len() % 2 != 0 {
            if let Some(last) = level.last().cloned() {
                level.push(last);
            }
        }

        let sibling = if idx % 2 == 0 { idx + 1 } else { idx - 1 };
        if sibling < level.len() {
            proof.push(level[sibling].clone());
        }

        let mut next = Vec::with_capacity((level.len() + 1) / 2);
        for pair in level.chunks(2) {
            let combined = format!("{}{}", pair[0], pair[1]);
            next.push(hash_str(&combined));
        }

        level = next;
        idx /= 2;
    }

    Some(proof)
}

pub fn verify_merkle_proof(leaf: &str, proof: &[String], mut index: usize, root: &str) -> bool {
    let mut hash = leaf.to_string();

    for sibling in proof {
        let combined = if index % 2 == 0 {
            format!("{}{}", hash, sibling)
        } else {
            format!("{}{}", sibling, hash)
        };
        hash = hash_str(&combined);
        index /= 2;
    }

    hash == root
}

#[derive(Clone, Debug)]
pub struct Block {
    pub index: u32,
    pub timestamp: u64,
    pub previous_hash: String,
    pub merkle_root: String,
    pub nonce: u64,
    pub hash: String,
}

impl Block {
    fn calculate_hash(&self) -> String {
        let input = format!(
            "{};{};{};{};{}",
            self.index, self.timestamp, self.previous_hash, self.merkle_root, self.nonce
        );
        hash_str(&input)
    }

    fn new(index: u32, timestamp: u64, previous_hash: String, merkle_root: String) -> Self {
        let mut block = Block {
            index,
            timestamp,
            previous_hash,
            merkle_root,
            nonce: 0,
            hash: String::new(),
        };
        block.hash = block.calculate_hash();
        block
    }

    fn mine(&mut self, difficulty: usize) {
        let target = "0".repeat(difficulty);
        loop {
            self.hash = self.calculate_hash();
            if self.hash.starts_with(&target) {
                break;
            }
            self.nonce += 1;
        }
    }
}

#[derive(Clone, Debug)]
pub struct Blockchain {
    pub blocks: Vec<Block>,
    pub difficulty: usize,
}

impl Blockchain {
    pub fn new(difficulty: usize) -> Self {
        let genesis = Block::new(0, 0, "0".to_string(), "genesis".to_string());
        Blockchain {
            blocks: vec![genesis],
            difficulty,
        }
    }

    pub fn try_add_block(&mut self, block: Block) -> bool {
        let last = self.blocks.last().unwrap();

        if block.index as usize != self.blocks.len() {
            return false;
        }
        if block.previous_hash != last.hash {
            return false;
        }
        if block.hash != block.calculate_hash() {
            return false;
        }
        if block.index > 0 && !block.hash.starts_with(&"0".repeat(self.difficulty)) {
            return false;
        }

        self.blocks.push(block);
        true
    }

    pub fn mine_block_with_root(&mut self, merkle_root: String) -> Option<Block> {
        let prev = self.blocks.last().unwrap().hash.clone();
        let index = self.blocks.len() as u32;
        let timestamp = now_ts();
        let mut block = Block::new(index, timestamp, prev, merkle_root);
        block.mine(self.difficulty);

        if self.try_add_block(block.clone()) {
            Some(block)
        } else {
            None
        }
    }

    pub fn latest_root(&self) -> Option<String> {
        self.blocks.last().map(|b| b.merkle_root.clone())
    }

    pub fn height(&self) -> usize {
        self.blocks.len()
    }
}

pub struct MosaicLedger {
    chain: Blockchain,
}

impl MosaicLedger {
    pub fn new(difficulty: usize) -> Self {
        Self {
            chain: Blockchain::new(difficulty),
        }
    }

    pub fn record_merkle_root(&mut self, root: String) -> Option<String> {
        self.chain
            .mine_block_with_root(root)
            .map(|b| b.hash.clone())
    }

    pub fn latest_root(&self) -> Option<String> {
        self.chain.latest_root()
    }

    pub fn height(&self) -> usize {
        self.chain.height()
    }
}

fn now_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("Time went backwards")
        .as_secs()
}

fn hash_str(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    format!("{:x}", hasher.finalize())
}
