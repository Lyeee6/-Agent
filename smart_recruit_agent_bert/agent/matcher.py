import torch

def cosine_similarity(a, b):
    return torch.nn.functional.cosine_similarity(a, b).item()
