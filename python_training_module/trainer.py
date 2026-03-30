import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


class SimpleMLP(nn.Module):
    """
    A foundational Multi-Layer Perceptron (784 -> 128 -> 10).
    Maps flattened 28x28 MNIST images to 10 probability logits.
    """

    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def get_model_weights(model: nn.Module) -> list[float]:
    """
    Projects the neural network's parameter graph into an N-dimensional Euclidean
    space (a flat list of floats). This is the exact format our Rust node requires
    for fragmentation and gossip over the network.
    """
    weights = []
    for param in model.parameters():
        weights.extend(param.data.view(-1).tolist())
    return weights


def set_model_weights(model: nn.Module, weights: list[float]):
    """
    The inverse mapping function. Reconstructs the structural weight tensors
    from a flattened R^N vector.
    """
    expected_size = sum(p.numel() for p in model.parameters())

    # If the incoming weights don't match the expected parameter count
    # (e.g., during the very first round where Rust might pass a dummy vector),
    # we gracefully fallback to the model's Xavier/Kaiming initialization.
    if len(weights) != expected_size:
        print(
            f"[Python] Network Topology Mismatch: Expected {expected_size} weights, but received {len(weights)}. Proceeding with PyTorch default initialization."
        )
        return

    current_idx = 0
    with torch.no_grad():
        for param in model.parameters():
            param_length = param.numel()
            # Slice the flattened list for this specific parameter tensor
            param_slice = weights[current_idx : current_idx + param_length]

            # Reshape the contiguous memory slice back into the tensor's native geometry
            param_tensor = torch.tensor(param_slice, dtype=torch.float32).view_as(
                param.data
            )
            param.data.copy_(param_tensor)

            current_idx += param_length


def train(weights: list[float], data_indices: list[int]) -> list[float]:
    """
    The mathematical engine of the local node.

    Operates as a stateless transformation: W_{t+1} = Train(W_t, D_local)
    Where D_local is the strict subset of data defined by `data_indices`.
    """
    print(
        f"[Python] Bootstrapping localized training round on {len(data_indices)} data partitions..."
    )

    # 1. Instantiate the compute graph and load state
    model = SimpleMLP()
    set_model_weights(model, weights)

    # 2. Data loading and canonical transformations
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    try:
        # download=True guarantees the dataset exists locally.
        # It caches in './data' so subsequent nodes/rounds skip the download.
        full_dataset = datasets.MNIST(
            root="./data", train=True, download=True, transform=transform
        )

        # Isolate this specific node's dataset partition
        subset = Subset(full_dataset, data_indices)
        dataloader = DataLoader(subset, batch_size=32, shuffle=True)

        # 3. Define the optimization topology
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.01)

        # 4. Execute one Epoch of Stochastic Gradient Descent
        model.train()
        for batch_idx, (data, target) in enumerate(dataloader):
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

        print(
            f"[Python] Local optimization complete. Terminal Batch Loss: {loss.item():.4f}"
        )

    except Exception as e:
        print(f"[Python] CRITICAL EXCEPTION during optimization: {e}")
        # In a real environment, we'd halt. Here we return existing weights to avoid crashing the simulation.

    # 5. Collapse the updated tensors back into a flat vector for the Rust layer
    return get_model_weights(model)


if __name__ == "__main__":
    print("--- Starting standalone test of trainer.py ---")

    # 1. Provide a dummy weight vector (wrong size) to test our fallback logic
    dummy_weights = [0.5] * 100

    # 2. Provide a small subset of indices (e.g., the first 64 images of MNIST)
    dummy_indices = list(range(64))

    # 3. Run the training function
    new_weights = train(dummy_weights, dummy_indices)

    print(f"--- Test complete ---")
    print(f"Returned weight vector length: {len(new_weights)} (Expected: 101770)")
