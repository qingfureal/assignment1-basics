"""learning_rate_tuning: run the handout's toy SGD problem for several learning rates."""
import torch

from cs336_basics.optimizer import SGD

for lr in [1e1, 1e2, 1e3]:
    torch.manual_seed(0)
    weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
    opt = SGD([weights], lr=lr)
    losses = []
    for _ in range(10):
        opt.zero_grad()
        loss = (weights**2).mean()
        losses.append(loss.item())
        loss.backward()
        opt.step()
    print(f"lr={lr:g}: " + ", ".join(f"{x:.3g}" for x in losses))
