import torch

def get_device(device_name: str = "auto") -> torch.device:
    """Returns the torch device based on choice and availability"""
    if device_name == "auto" or not device_name:
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(device_name)
