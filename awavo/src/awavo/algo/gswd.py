"""Adaptive Generalized Sliced Wasserstein Distance (A-GSWD), Definition 4.1, k=1."""
import torch
from torch.nn import functional as F


def sliced_w1(actions, q, posterior, directions):
    """Exact 1D transport on shared finite support, averaged over slices.

    actions [B,K,D], masses [B,K], directions [B,L,D]. Each direction is
    shared by *all* K atoms of both measures at a state. (v.x)^3 expands
    to a homogeneous cubic. A common offset cancels from differences.
    """
    if q.shape != posterior.shape or actions.shape[:2] != q.shape:
        raise ValueError("Expected the same action support on both sides")
    unit = F.normalize(directions, dim=-1)
    z = torch.bmm(unit, actions.transpose(1, 2)).pow(3)
    points, order = z.sort(dim=-1)
    mass = (q - posterior)[:, None, :].expand_as(points).gather(-1, order)
    # Integral of |CDF_q - CDF_p|. No singular derivative at zero distance.
    return (mass.cumsum(-1)[..., :-1].abs() * points.diff(dim=-1)).sum(-1).mean()
