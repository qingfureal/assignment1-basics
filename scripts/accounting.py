"""transformer_accounting + adamw_accounting: parameter, FLOP and memory counts for our architecture."""

CONFIGS = {
    "GPT-2 small": dict(L=12, d=768, h=12),
    "GPT-2 medium": dict(L=24, d=1024, h=16),
    "GPT-2 large": dict(L=36, d=1280, h=20),
    "GPT-2 XL": dict(L=48, d=1600, h=25),
}
V = 50257


def d_ff_for(d):
    return int(round(8 * d / 3 / 64)) * 64


def params(L, d, h, d_ff=None):
    d_ff = d_ff or d_ff_for(d)
    per_layer = 4 * d * d + 3 * d * d_ff + 2 * d  # attn qkvo, swiglu w1 w2 w3, two RMSNorm gains
    return 2 * V * d + L * per_layer + d  # embedding + lm_head (untied) + final norm


def flops(L, d, h, T, d_ff=None):
    d_ff = d_ff or d_ff_for(d)
    f = {
        "attn QKV proj": L * 2 * T * d * 3 * d,
        "attn QK^T": L * 2 * T * T * d,
        "attn scores@V": L * 2 * T * T * d,
        "attn out proj": L * 2 * T * d * d,
        "FFN (W1,W2,W3)": L * 3 * 2 * T * d * d_ff,
        "LM head": 2 * T * d * V,
    }
    return f


if __name__ == "__main__":
    for name, c in CONFIGS.items():
        for T in ([1024, 16384] if name == "GPT-2 XL" else [1024]):
            f = flops(**c, T=T)
            tot = sum(f.values())
            print(f"\n{name} (T={T}): params={params(**c):,} ({params(**c) * 4 / 1e9:.2f} GB fp32), d_ff={d_ff_for(c['d'])}")
            print(f"  forward FLOPs total = {tot:.4e}")
            for k, v in f.items():
                print(f"    {k:16s} {v:.3e}  {100 * v / tot:5.1f}%")

    # ---- AdamW memory, GPT-2 XL, T=1024, fp32 -----------------------------------
    L, d, h, T = 48, 1600, 25, 1024
    d_ff = 8 * d / 3  # handout: assume d_ff = 8/3 d
    P = 2 * V * d + L * (4 * d * d + 3 * d * d_ff + 2 * d) + d
    # activations per batch element (number of floats), per handout's component list
    per_layer_act = (
        2 * T * d  # two RMSNorm outputs
        + 3 * T * d  # Q, K, V
        + 2 * h * T * T  # QK^T scores and softmax probabilities
        + T * d  # weighted sum of values
        + T * d  # output projection
        + 2 * T * d_ff  # W1 out, W3 out
        + T * d_ff  # SiLU(W1 x)
        + T * d_ff  # elementwise product
        + T * d  # W2 out
    )
    act_per_b = L * per_layer_act + T * d + 2 * T * V  # final norm, logits, softmax in CE
    a = 4 * act_per_b
    b = 4 * 4 * P  # params + grads + m + v
    print(f"\nAdamW GPT-2 XL: P={P:,.0f}; memory = {a / 1e9:.3f} GB * batch + {b / 1e9:.3f} GB")
    print(f"  max batch in 80 GB: {int((80e9 - b) // a)}")
    # ---- training time ---------------------------------------------------------
    fwd = sum(flops(L, d, h, T, d_ff=4288).values())
    step = 3 * 1024 * fwd  # fwd + 2x bwd, batch 1024
    hours = 400_000 * step / (0.5 * 495e12) / 3600
    print(f"  forward FLOPs/seq = {fwd:.3e}; step FLOPs = {step:.3e}; 400K steps @50% MFU of 495 TF/s: {hours:,.0f} h = {hours / 24:.0f} days")
