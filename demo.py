# Testing KV cache with demo inputs
from load_weights import load_qwen3
import torch
import torch.nn as nn
from pathlib import Path
from utils import build_buffer, tokenizer, Cache
from qwen3 import Qwen3Config, rope_cos_sin

#DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DEVICE = "cpu"
PRECISION = torch.float16
WEIGHTS_DIR = Path(__file__).parent / "weights" / "qwen3-0.6b"  # lowercase b: Linux filesystems are case-sensitive
PROMPTS = ["Explain the difference between United Kingdom and England", "Write a python function to multiply 2 floats", "What is the difference between Metal and Cuda"]


if __name__ == "__main__":

    # Loading Qwen Model with weights straight onto the device (no CPU copy + .to() copy) -- returns in eval mode
    model = load_qwen3(weights_dir = WEIGHTS_DIR, device = DEVICE, dtype = PRECISION)  # Loading qwen_safe

    cfg =  Qwen3Config.from_json(WEIGHTS_DIR / "config.json")

    # Load Cache Object
    orch = Cache(input = PROMPTS[0], context_len = 512, dtype = PRECISION, device = next(model.parameters()).device, qwen_config = cfg)
    orch.window_size = 128 - orch.sink   # demo: shorter sliding window than Cache.WINDOW_SIZE

    
    current = orch.prompt_len

    #print(f"Shape of KV Cache [2, Hidden Layers, Num Heads, Seq Len, Head Dim]: {orch.KV.shape}")

    # Run forward pass
    for idx in range(current, 512):

        #print(f"Generating Token {idx}")
        
        x, k, v, cos, sin, mask = orch.get()
        #print(f"Input shapes: {x.shape}, {k.shape}, {v.shape}")
        
        # Forward Pass
        x, k, v = model(x, k, v, cos, sin, mask)
        #print(f"Output shapes: {x.shape}, {k.shape}, {v.shape}")

        # Update cache
        tok = x.argmax(dim = -1)
        orch.update(tok, k, v) # Context Len + 1 token also gets added

    tokens = orch.tokens[:, orch.prompt_len:]
    #print(tokens.shape)
    tokens = tokens[0].tolist()

    # Print
    print(f"{DEVICE}, {PRECISION}")
    print(f"PROMPT: {PROMPTS[0]}\n")
    print(f"QWEN: {tokenizer.decode(tokens)}\n")



        
    
    