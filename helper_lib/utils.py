# helper_lib/utils.py
import torch

def save_model(model, path="model.pth"):
    """Save only the model weights to a file."""
    torch.save(model.state_dict(), path)
    print(f"✅ Model weights saved to {path}")

def load_model(model, path="model.pth", device="cpu"):
    """
    Load model weights from a checkpoint or plain .pth file.
    Automatically detects if checkpoint contains extra info.
    """
    checkpoint = torch.load(path, map_location=device)

    # Detect checkpoint structure
    if "model_state_dict" in checkpoint:
        print("🧩 Detected full checkpoint — loading model_state_dict")
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        print("🧠 Detected pure model weights — loading directly")
        model.load_state_dict(checkpoint)

    model.to(device)
    print(f"✅ Model loaded from {path}")
    return model

