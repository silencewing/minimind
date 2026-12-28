import torch
import torch.nn.functional as F
from torch import nn


class LogLinearLoss(nn.Module):
    """
    A piecewise loss that is *linear* for small errors and *logarithmic* for
    large errors:

        L(e) = log(1 + |e|)

    where e = pred - target is the (per-element) error.

    Mathematical justification
    --------------------------
    1. Small-error regime (|e| -> 0). Using the Taylor expansion
       log(1 + x) = x - x^2/2 + O(x^3) as x -> 0:

           L(e) = log(1 + |e|) = |e| - |e|^2/2 + O(|e|^3) ~= |e|.

       So the loss is linear in the error near zero, giving a constant
       (unit-magnitude) gradient and smooth, well-defined behaviour for
       easy / correct predictions.

    2. Large-error regime (|e| -> infinity). Factoring out |e|:

           L(e) = log(1 + |e|) = log|e| + log(1 + 1/|e|) = log|e| + O(1/|e|)
                 ~= log|e|.

       So the loss grows only logarithmically for large errors. Large
       outliers therefore contribute sub-linearly to the total loss and
       cannot dominate the gradient.

    3. Gradient and boundedness. For e != 0:

           L'(e) = sign(e) / (1 + |e|),   so   |L'(e)| = 1 / (1 + |e|) <= 1.

       The gradient is uniformly bounded by 1, which is the key robustness
       property: no matter how large the error is, its contribution to the
       gradient is at most 1. At e = 0 the function has a kink (a subgradient
       of [-1, 1]), exactly like the L1 loss; this is harmless for
       optimization (PyTorch returns 0 there).

    4. Convexity note. On each side of zero the second derivative is
       L''(e) = -1 / (1 + |e|)^2 < 0, i.e. the function is concave on each
       side. This is an unavoidable consequence of the requirement "log for
       large, linear for small": a convex function has a non-decreasing
       derivative, whereas a logarithmic tail has a decreasing derivative.
       The bounded gradient (property 3) is what guarantees stable training
       despite the non-convexity.

    Usage
    -----
    As a general regression loss:
        loss = LogLinearLoss()(pred, target)

    As a robust cross-entropy for a language model (hard tokens, i.e. tokens
    with large per-token cross-entropy, are down-weighted logarithmically):
        ce = F.cross_entropy(logits, labels, reduction="none")
        loss = LogLinearLoss()(ce, torch.zeros_like(ce))
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        e = pred - target
        return torch.log1p(torch.abs(e) + self.eps).mean()
