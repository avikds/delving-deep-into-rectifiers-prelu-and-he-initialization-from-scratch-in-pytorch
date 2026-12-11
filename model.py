"""
Delving Deep into Rectifiers: PReLU and He Initialization from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - PReLUFunction
import torch

class PReLUFunction(torch.autograd.Function):
    """
    Custom autograd implementation of Parametric ReLU (PReLU).

    Supports:
        - Channel-wise coefficients: one coefficient per channel.
        - Channel-shared coefficient: one coefficient shared across channels.

    Input:
        y: Input tensor of shape (B, C) or (B, C, H, W).
        a: 1-D tensor containing either C coefficients or one shared coefficient.
    """

    @staticmethod
    def forward(ctx, y, a):
        """
        Forward pass:
            f(y) = max(0, y) + a_c * min(0, y)

        The coefficient is broadcast across the batch and spatial dimensions.
        """

        if y.ndim not in (2, 4):
            raise ValueError(
                "Input y must have shape (B, C) or (B, C, H, W)."
            )

        if a.ndim != 1:
            raise ValueError("Coefficient tensor a must be 1-dimensional.")

        if a.numel() not in (1, y.shape[1]):
            raise ValueError(
                "a must contain either one coefficient or one coefficient per channel."
            )

        # Save tensors required for the backward pass.
        ctx.save_for_backward(y, a)

        # Determine whether the coefficient is channel-shared.
        ctx.channel_shared = (a.numel() == 1)

        # Reshape coefficients for broadcasting.
        if ctx.channel_shared:
            a_view = a.reshape(*([1] * y.ndim))
        else:
            a_view = a.reshape(
                1, y.shape[1], *([1] * (y.ndim - 2))
            )

        # Compute the PReLU activation.
        output = torch.clamp_min(y, 0) + a_view * torch.clamp_max(y, 0)

        return output

    @staticmethod
    def backward(ctx, grad_out):
        """
        Backward pass:

        grad_y = grad_out              if y > 0
        grad_y = a_c * grad_out        if y <= 0

        grad_a = sum(grad_out * y) over y <= 0.

        For channel-wise coefficients, sum over batch and spatial dimensions.
        For a channel-shared coefficient, sum over all dimensions.
        """

        # Retrieve saved tensors.
        y, a = ctx.saved_tensors

        # Reconstruct the broadcastable coefficient shape.
        if ctx.channel_shared:
            a_view = a.reshape(*([1] * y.ndim))
        else:
            a_view = a.reshape(
                1, y.shape[1], *([1] * (y.ndim - 2))
            )

        # Gradient with respect to the input.
        grad_y = torch.where(
            y > 0,
            grad_out,
            a_view * grad_out
        )

        # Calculate contributions to the coefficient gradient
        # only for non-positive input elements.
        negative_grad = (
            grad_out * y * (y <= 0).to(dtype=grad_out.dtype)
        )

        if ctx.channel_shared:
            # Sum over batch, channels, and spatial dimensions.
            # Preserve the original shape (1,).
            grad_a = negative_grad.sum().reshape_as(a)

        else:
            # Sum over batch and spatial dimensions,
            # retaining the channel dimension.
            reduce_dims = (0,) + tuple(range(2, y.ndim))

            grad_a = negative_grad.sum(dim=reduce_dims)

        return grad_y, grad_a

