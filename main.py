"""
SpikingBrain-7B Implementation from Scratch
Based on the paper: SpikingBrain Technical Report (arXiv:2509.05276)

Architecture: Hybrid Linear + Sliding Window Attention with Adaptive Spiking Neurons
Base Model: Qwen2.5-7B converted architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


# ============================================================================
# 1. ADAPTIVE SPIKING NEURON MODULE
# ============================================================================

class AdaptiveSpikingNeuron(nn.Module):
    """
    Adaptive-threshold spiking neuron that avoids over-silencing or over-activation.
    Unlike standard LIF neurons, the threshold adapts dynamically.
    
    Key properties:
    - Charge accumulation (membrane potential)
    - Adaptive threshold mechanism
    - Spike generation when potential exceeds threshold
    - Potential reset after firing
    """
    def __init__(self, channels: int, tau: float = 0.5, v_th_init: float = 1.0):
        super().__init__()
        self.tau = tau  # Leak/decay constant
        self.v_th = nn.Parameter(torch.ones(channels) * v_th_init)  # Adaptive threshold
        self.v_reset = 0.0
        
    def forward(self, x: torch.Tensor, v_mem: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input current [batch, seq_len, channels]
            v_mem: Previous membrane potential (None for first step)
        
        Returns:
            spikes: Binary spike train [batch, seq_len, channels]
            v_mem: Updated membrane potential
        """
        if v_mem is None:
            v_mem = torch.zeros_like(x)
        
        # Leaky integration: V(t) = tau * V(t-1) + I(t)
        v_mem = self.tau * v_mem + x
        
        # Adaptive threshold comparison
        spikes = (v_mem >= self.v_th.view(1, 1, -1)).float()
        
        # Reset membrane potential where spikes occurred
        v_mem = v_mem * (1 - spikes) + self.v_reset * spikes
        
        return spikes, v_mem


# ============================================================================
# 2. SPIKE ENCODING/DECODING
# ============================================================================

class SpikeEncoder(nn.Module):
    """
    Converts continuous activations to spike trains for energy-efficient computation.
    Achieves ~69% sparsity through quantization and thresholding.
    """
    def __init__(self, n_steps: int = 4, v_th: float = 1.0):
        super().__init__()
        self.n_steps = n_steps  # Number of temporal steps for spike encoding
        self.v_th = v_th
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """
        Encode continuous values to spike counts (pseudo-spiking for GPU).
        
        For true neuromorphic hardware, this would generate temporal spike trains.
        For GPU execution, we use integer spike counts.
        """
        # Normalize to positive range
        x_norm = F.relu(x)
        
        # Convert to spike counts (quantization)
        spike_counts = torch.round(x_norm / self.v_th * self.n_steps).int()
        spike_counts = torch.clamp(spike_counts, 0, self.n_steps)
        
        # Calculate sparsity
        sparsity = (spike_counts == 0).float().mean()
        
        return spike_counts.float(), sparsity


class SpikeDecoder(nn.Module):
    """Reconstruct continuous values from spike counts."""
    def __init__(self, n_steps: int = 4, v_th: float = 1.0):
        super().__init__()
        self.n_steps = n_steps
        self.v_th = v_th
        
    def forward(self, spike_counts: torch.Tensor) -> torch.Tensor:
        """Convert spike counts back to continuous activations."""
        return spike_counts * self.v_th / self.n_steps


# ============================================================================
# 3. LINEAR ATTENTION MECHANISM
# ============================================================================

class LinearAttention(nn.Module):
    """
    Linear attention with O(N) complexity instead of O(N^2).
    Uses feature maps to linearize the attention computation.
    
    Standard attention: softmax(QK^T/sqrt(d))V
    Linear attention: φ(Q)(φ(K)^T V) where φ is a feature map
    """
    def __init__(self, dim: int, num_heads: int = 32, qkv_bias: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Apply ELU+1 as feature map for positivity (required for linear attention)
        q = F.elu(q) + 1
        k = F.elu(k) + 1
        
        # Linear attention: O(N*d^2) instead of O(N^2*d)
        # Compute K^T V first: [B, H, D, N] @ [B, H, N, D] = [B, H, D, D]
        kv = torch.einsum('bhnd,bhnc->bhdc', k, v)
        
        # Normalize by sum of keys
        k_sum = k.sum(dim=2, keepdim=True)  # [B, H, 1, D]
        
        # Q @ (K^T V): [B, H, N, D] @ [B, H, D, D] = [B, H, N, D]
        out = torch.einsum('bhnd,bhdc->bhnc', q, kv)
        out = out / (torch.einsum('bhnd,bhd->bhn', q, k_sum.squeeze(2)) + 1e-6).unsqueeze(-1)
        
        # Reshape and project
        out = out.transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        
        return out


# ============================================================================
# 4. SLIDING WINDOW ATTENTION
# ============================================================================

class SlidingWindowAttention(nn.Module):
    """
    Local attention with fixed window size for computational efficiency.
    Each token only attends to nearby tokens within the window.
    """
    def __init__(self, dim: int, num_heads: int = 32, window_size: int = 512, qkv_bias: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.window_size = window_size
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # For simplicity, implement causal sliding window
        # In production, use optimized CUDA kernels (e.g., flash-attention with window)
        attn_scores = torch.einsum('bhqd,bhkd->bhqk', q, k) * self.scale
        
        # Create sliding window mask
        mask = self._create_sliding_window_mask(N, self.window_size, device=x.device)
        attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        
        attn = F.softmax(attn_scores, dim=-1)
        out = torch.einsum('bhqk,bhkd->bhqd', attn, v)
        
        out = out.transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        
        return out
    
    @staticmethod
    def _create_sliding_window_mask(seq_len: int, window_size: int, device: torch.device) -> torch.Tensor:
        """Create causal sliding window mask."""
        mask = torch.zeros(seq_len, seq_len, device=device)
        for i in range(seq_len):
            start = max(0, i - window_size + 1)
            mask[i, start:i+1] = 1
        return mask


# ============================================================================
# 5. HYBRID ATTENTION BLOCK
# ============================================================================

class HybridAttentionBlock(nn.Module):
    """
    Combines linear attention with sliding window attention.
    SpikingBrain-7B uses 1:1 inter-layer mixing (alternating layers).
    """
    def __init__(self, dim: int, num_heads: int = 32, window_size: int = 512, 
                 mlp_ratio: float = 4.0, use_linear: bool = True):
        super().__init__()
        self.use_linear = use_linear
        
        # Attention layer (either linear or sliding window)
        if use_linear:
            self.attn = LinearAttention(dim, num_heads)
        else:
            self.attn = SlidingWindowAttention(dim, num_heads, window_size)
        
        # MLP (FFN)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, dim),
        )
        
        # Layer norms
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        # Optional: Spiking neurons for activation sparsity
        self.spike_encoder = SpikeEncoder()
        self.spike_decoder = SpikeDecoder()
        
    def forward(self, x: torch.Tensor, use_spiking: bool = False) -> torch.Tensor:
        # Attention block with residual
        h = self.norm1(x)
        h = self.attn(h)
        x = x + h
        
        # MLP block with residual
        h = self.norm2(x)
        h = self.mlp(h)
        
        # Optional: Apply spike encoding for energy efficiency
        if use_spiking:
            h, sparsity = self.spike_encoder(h)
            h = self.spike_decoder(h)
        
        x = x + h
        
        return x


# ============================================================================
# 6. FULL SPIKINGBRAIN-7B MODEL
# ============================================================================

class SpikingBrain7B(nn.Module):
    """
    Full SpikingBrain-7B architecture.
    
    Architecture:
    - 32 transformer blocks with alternating linear/sliding-window attention
    - Hidden dim: 3584
    - Intermediate dim: 18944
    - 32 attention heads
    - Vocab size: 152064 (Qwen tokenizer)
    """
    def __init__(
        self,
        vocab_size: int = 152064,
        hidden_size: int = 3584,
        num_layers: int = 32,
        num_heads: int = 32,
        window_size: int = 512,
        max_seq_len: int = 32768,
        mlp_ratio: float = 5.29,  # 18944 / 3584 ≈ 5.29
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Token embeddings
        self.tok_embeddings = nn.Embedding(vocab_size, hidden_size)
        
        # Rotary positional embeddings (RoPE) - used in Qwen
        self.rope = RotaryPositionalEmbedding(hidden_size // num_heads, max_seq_len)
        
        # Transformer blocks with alternating attention types
        self.layers = nn.ModuleList([
            HybridAttentionBlock(
                dim=hidden_size,
                num_heads=num_heads,
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                use_linear=(i % 2 == 0)  # Alternate: linear (even), sliding-window (odd)
            )
            for i in range(num_layers)
        ])
        
        # Output layers
        self.norm = nn.LayerNorm(hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size, bias=False)
        
        # Tie weights between input and output embeddings
        self.output.weight = self.tok_embeddings.weight
        
    def forward(self, input_ids: torch.Tensor, use_spiking: bool = False) -> torch.Tensor:
        """
        Args:
            input_ids: [batch_size, seq_len]
            use_spiking: Whether to use spike encoding for energy efficiency
        
        Returns:
            logits: [batch_size, seq_len, vocab_size]
        """
        # Token embeddings
        x = self.tok_embeddings(input_ids)
        
        # Apply transformer blocks
        for layer in self.layers:
            x = layer(x, use_spiking=use_spiking)
        
        # Final layer norm and output projection
        x = self.norm(x)
        logits = self.output(x)
        
        return logits
    
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Simple greedy/sampling generation."""
        for _ in range(max_new_tokens):
            # Forward pass
            logits = self.forward(input_ids)
            logits = logits[:, -1, :] / temperature
            
            # Top-k sampling
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float('-inf')
            
            # Sample next token
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)
        
        return input_ids


# ============================================================================
# 7. ROTARY POSITIONAL EMBEDDINGS (RoPE)
# ============================================================================

class RotaryPositionalEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) as used in Qwen."""
    def __init__(self, dim: int, max_seq_len: int = 32768, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        # Precompute frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        
    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate cos and sin for RoPE."""
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()


# ============================================================================
# 8. CONVERSION FROM QWEN2.5-7B (Training Pipeline)
# ============================================================================

class SpikingBrainConverter:
    """
    Converts a pre-trained Qwen2.5-7B model to SpikingBrain-7B.
    Uses continual pre-training with ~150B tokens (~2% of normal training data).
    """
    @staticmethod
    def convert_attention_layer(qwen_layer, target_type: str = 'linear'):
        """
        Convert standard attention to linear or sliding window attention.
        This requires continual pre-training to adapt the weights.
        """
        # 1. Initialize target attention module
        if target_type == 'linear':
            new_attn = LinearAttention(
                dim=qwen_layer.hidden_size,
                num_heads=qwen_layer.num_heads
            )
        else:
            new_attn = SlidingWindowAttention(
                dim=qwen_layer.hidden_size,
                num_heads=qwen_layer.num_heads,
                window_size=512
            )
        
        # 2. Copy QKV weights (requires adaptation through training)
        # Note: Direct weight copying works as initialization, but needs fine-tuning
        with torch.no_grad():
            new_attn.qkv.weight.copy_(qwen_layer.qkv.weight)
            if qwen_layer.qkv.bias is not None:
                new_attn.qkv.bias.copy_(qwen_layer.qkv.bias)
            new_attn.proj.weight.copy_(qwen_layer.proj.weight)
        
        return new_attn
    
    @staticmethod
    def continual_pretrain(model, dataloader, num_steps: int = 150_000_000_000):
        """
        Continual pre-training phase.
        Uses ~150B tokens to adapt Qwen2.5-7B → SpikingBrain-7B.
        """
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        
        for step, batch in enumerate(dataloader):
            if step >= num_steps:
                break
            
            # Standard language modeling loss
            logits = model(batch['input_ids'])
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                batch['labels'].view(-1)
            )
            
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            if step % 1000 == 0:
                print(f"Step {step}, Loss: {loss.item():.4f}")


if __name__ == "__main__":
    # Initialize model
    model = SpikingBrain7B(
        vocab_size=152064,
        hidden_size=3584,
        num_layers=32,
        num_heads=32,
        window_size=512,
        max_seq_len=131072,  # Supports up to 128K context
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    
    # Example input
    batch_size = 2
    seq_len = 2048
    input_ids = torch.randint(0, 152064, (batch_size, seq_len))
    
    # Forward pass (standard mode)
    logits = model(input_ids, use_spiking=False)
    print(f"Output shape: {logits.shape}")  # [2, 2048, 152064]
    
    # Forward pass (with spiking for energy efficiency)
    logits_spiking = model(input_ids, use_spiking=True)
    print(f"Spiking output shape: {logits_spiking.shape}")
    
    # Generation example
    prompt_ids = torch.randint(0, 152064, (1, 10))
    generated = model.generate(prompt_ids, max_new_tokens=50, temperature=0.8, top_k=50)
    print(f"Generated sequence shape: {generated.shape}")


"""
TRAINING PIPELINE:

1. Start with Qwen2.5-7B-base checkpoint
2. Convert attention layers (odd→linear, even→sliding window)
3. Continual pre-training with ~150B tokens:
   - Sequence length expansion: 8K → 16K → 32K → 64K → 128K
   - Data: Mix of general text, code, long documents
4. Supervised fine-tuning (optional)
5. Add spike encoding for inference

KEY BENEFITS:
- 100x faster TTFT for 4M token sequences
- 69% activation sparsity with spiking
- 97.7% energy reduction vs FP16
- Constant memory inference with linear attention
- 90% of Qwen2.5-7B performance with 2% training data
"""