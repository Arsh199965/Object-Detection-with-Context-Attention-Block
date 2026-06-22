import torch
ckpt = torch.load("checkpoints/best.pt", map_location="cpu")
print(ckpt.get("metrics", "No metrics found"))
print("Epoch:", ckpt.get("epoch"))
