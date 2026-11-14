import math

import torch


class _RegularizedAtan2(torch.autograd.Function):
    """Exact atan2 value with regularized sensitivities (x^2 + y^2 + epsilon in the denominator)."""

    @staticmethod
    def forward(ctx, y, x, epsilon):
        epsilon = float(epsilon)
        if((not math.isfinite(epsilon)) or epsilon <= 0.0):
            raise ValueError('regularized atan2 epsilon must be positive and finite.')
        ctx.save_for_backward(y, x)
        ctx.epsilon = epsilon
        return torch.atan2(y, x)

    @staticmethod
    def backward(ctx, gradOutput):
        y, x = ctx.saved_tensors
        denominator = x*x + y*y + ctx.epsilon
        gradY = None
        gradX = None
        if(ctx.needs_input_grad[0]):
            gradY = gradOutput*x/denominator
        if(ctx.needs_input_grad[1]):
            gradX = -gradOutput*y/denominator
        return gradY, gradX, None


def regularized_atan2(y, x, epsilon = 1.0e-8):
    return _RegularizedAtan2.apply(y, x, epsilon)
