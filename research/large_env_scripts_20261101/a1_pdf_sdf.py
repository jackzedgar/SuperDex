"""Document SDF rule for W1: the stored gradient channels are interpolated and used as the derivative of sdf.

Inside the box: trilinear sdf and trilinear stored gradient. Outside: sdf(project(p)) + |p - project(p)| with
gradient (p - project(p)) / |p - project(p)|. The registered scripts/a1_geometry.py uses the exact derivative of the
trilinear scalar instead, so W1 entry points install this forward first.
"""
import os

import torch


def document_sdf_forward(self, points, object_id):
    lo = self.lo[object_id, None]
    hi = self.hi[object_id, None]
    spacing = self.spacing[object_id, None]
    sizes = self.sizes[object_id, None]
    offset = self.offsets[object_id, None]
    projected = torch.maximum(lo, torch.minimum(hi, points))
    x = (projected - lo) / spacing
    i = torch.minimum(x.floor().long().clamp_min(0), sizes - 2)
    t = x - i
    value = torch.zeros_like(x[..., 0])
    grad = torch.zeros_like(x)
    for a in [0, 1]:
        for b in [0, 1]:
            for c in [0, 1]:
                index = offset + ((i[..., 0] + a) * sizes[..., 1] + i[..., 1] + b) * sizes[..., 2] + i[..., 2] + c
                row = self.table[index].to(points.dtype)
                w = (t[..., 0] if a else 1 - t[..., 0]) * (t[..., 1] if b else 1 - t[..., 1]) * (t[..., 2] if c else 1 - t[..., 2])
                value = value + row[..., 0] * w
                grad = grad + row[..., 1:] * w[..., None]
    off = points - projected
    outside = torch.linalg.vector_norm(off, dim=-1)
    is_outside = (outside > 0)[..., None]
    grad = torch.where(is_outside, off / outside[..., None].clamp_min(1e-12), grad)
    value = (value + outside).detach()
    # Backpropagation through sdf always uses the interpolated gradient, per the document.
    value = value + (grad.detach() * (points - points.detach())).sum(-1)
    if os.environ.get("A1_SDF_DETACH_GRAD_CHANNELS") == "1":
        # Development-only comparison: the document does not specify backpropagation through the gradient feature.
        grad = grad.detach()
    return value, grad


def install():
    import a1_geometry
    a1_geometry.PackedSDF.forward = document_sdf_forward
