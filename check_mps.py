import torch

print("torch:", torch.__version__)
print("mps built:", torch.backends.mps.is_built())
print("mps available:", torch.backends.mps.is_available())
if torch.backends.mps.is_available():
    x = torch.randn(2, 3, device="mps")
    print("mps tensor ok:", x.device)
