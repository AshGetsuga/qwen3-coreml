import torch
import torch.nn as nn

from qwen3 import MLP, Qwen3Config, RMSNorm, apply_rope, rope_cos_sin

class Attention(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.n_heads, self.n_kv, self.head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps) 

    def forward(self, x, k_cache, v_cache, cos, sin, mask):
        '''
        Forward Pass Causal Masked Attention with KV cache
        '''
        #B, T = int(x.shape[0]), int(x.shape[1])  # int(): static under trace (see Qwen3.forward)
        #assert B == 1, "Batching not supported!"

        # Projection of Q, K and V
        q = self.q_proj(x).view(1, -1, self.n_heads, self.head_dim) # [B, T, H, Dim]
        k, v = self.k_proj(x), self.v_proj(x) # [B, T, Dim]

        # Reshape KV for Multi-Head Attention
        k = k.view(1, -1, self.n_kv, self.head_dim) # [B, T, Head, 64] - Using arbitrary nos for n_kv and dim
        v = v.view(1, -1,self.n_kv, self.head_dim) # [B, T, Head, 64]
        
        # QK-norm per head, then [B, H, T, head_dim], then RoPE on q and k only 
        q = self.q_norm(q).transpose(1, 2) # [B, Head, T, Dim]
        k = self.k_norm(k).transpose(1, 2) # [B, Head, T, 64]
        v = v.transpose(1, 2) # [B, Head, T, 64]
        
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        
        # Conditional for Prefill vs Decode
        is_single_token = x.shape[-2] == 1

        # Based on Prefill or Decode: Attach k_cache if required + Add Broadcast dim to replace interleave
        if is_single_token:

            k_cache = k_cache.unsqueeze(0) # [B, Head, T-1, Dim]
            v_cache = v_cache.unsqueeze(0) # [B, Head, T-1, Dim]
            q = q.view(1, self.n_kv, self.n_rep, self.head_dim) # [B, Head, 2, Dim]

            # Cache Calculations
            # Q @ K.T / sqrt(dim) + Mask
            scores_cache = (q @ k_cache.transpose(-2, -1)) / (self.head_dim ** 0.5) + mask[:, :-1] # [1, Head, 2, T - 1] for Decode

            # Cur Tok Calculations
            # Q @ K.T / sqrt(dim) + Mask
            scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5) + mask[:, -1] # [B, Head, 2, 1]

            # Softmax over all position -- Made this mistake before
            # Cast to float32 before calculation to prevent overflow errors
            scores = torch.softmax(torch.cat((scores_cache, scores), dim = -1).float(), dim = -1).to(q.dtype)
            
            # Score @ V -- separate for v_cache and v
            out = scores[:, :, :, :-1] @ v_cache + scores[:, :, :, -1:] @ v
            out = self.o_proj(out.reshape(1, -1, self.n_heads * self.head_dim))

        else:
            q = q.view(1, self.n_kv, self.n_rep, -1, self.head_dim) # [B, Head, 2, T, Dim]
            k_cache, v_cache = k.unsqueeze(2), v.unsqueeze(2) #[B, Head, 1, T, Dim]
            # Q @ K.T / sqrt(dim) + Mask
            scores = (q @ k_cache.transpose(-2, -1)) / (self.head_dim ** 0.5) + mask #[1, Head, 2, T, T] for prefill
            # Softmax(scores) @ v
            out = torch.softmax(scores.float(), dim=-1).to(q.dtype) @ v_cache  # softmax in fp32, as the reference does [1, Head, 2, T, Dim] for prefill
            out = self.o_proj(out.permute(0, 3, 1, 2, 4).reshape(1, -1, self.n_heads * self.head_dim)) # [1, T, Dim]

        # Return k, v and output
        return out, k, v



class DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)


    def forward(self, x, k_cache, v_cache, cos, sin, mask):
        attn_out, k, v =  self.self_attn(self.input_layernorm(x), k_cache, v_cache, cos, sin, mask)
        x = x + attn_out
        return x + self.mlp(self.post_attention_layernorm(x)), k, v


class Backbone(nn.Module):
    """Named to match the checkpoint's "model." prefix."""
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class Qwen3(nn.Module):
    def __init__(self, cfg: Qwen3Config, precision: torch.dtype):
        super().__init__()
        self.cfg = cfg
        self.model = Backbone(cfg).to(precision)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False).to(precision)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight  # same tensor, not a copy
        self.precision = precision
        
    def forward(self, tokens, k_cache, v_cache, cos, sin, mask):
        """tokens: [B, T] int64 -> logits [B, T, vocab] (all positions: parity / teacher forcing),
        or [B, 1, vocab] for position `last` only (generation). Full-sequence forward, no KV cache yet.
        `last` may be an int (PyTorch generation) or a 1-element int tensor (traced/CoreML export input)."""
        # int(): under torch.jit.trace this freezes T as a constant (fine: the CoreML export is fixed-shape),
        # instead of a traced size -> aten::Int node that coremltools 9.0 can't convert with NumPy >= 2.4
        
        #B, T = tokens.shape
        x = self.model.embed_tokens(tokens)

        ks, vs = [], []
        for n, layer in enumerate(self.model.layers):
            x, k, v = layer(x, k_cache[n], v_cache[n], cos, sin, mask)   # k, v: (1, H, T, D)
            ks.append(k)
            vs.append(v)

        return self.lm_head(self.model.norm(x[:, -1, :])), torch.cat(ks, dim=0), torch.cat(vs, dim=0)   # (L, H, T, D)
                