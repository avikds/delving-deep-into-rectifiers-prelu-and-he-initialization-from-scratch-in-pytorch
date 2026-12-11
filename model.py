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

# Step 2 - PReLU
import torch.nn as nn


class PReLU(nn.Module):
    """
    Parametric ReLU (PReLU) activation module.

    Supports:
        - Channel-wise PReLU: one learnable coefficient per channel.
        - Channel-shared PReLU: one learnable coefficient shared
          across all channels.

    Args:
        num_parameters (int): Number of learnable coefficients.
                              Use 1 for channel-shared PReLU,
                              or C for channel-wise PReLU.
        init (float): Initial value of every coefficient (default: 0.25).
    """

    def __init__(self, num_parameters=1, init=0.25):
        super().__init__()

        if num_parameters < 1:
            raise ValueError("num_parameters must be at least 1.")

        # Initialize learnable PReLU coefficients.
        # nn.Parameter ensures that these coefficients are
        # registered as trainable model parameters.
        self.weight = nn.Parameter(
            torch.full((num_parameters,), float(init))
        )

    def forward(self, x):
        """
        Apply the custom PReLU activation function.

        Args:
            x (torch.Tensor): Input tensor of shape (B, C)
                              or (B, C, H, W).

        Returns:
            torch.Tensor: PReLU-activated output.
        """

        # Use the custom autograd function implemented in Step 1.
        return PReLUFunction.apply(x, self.weight)


def extra_parameters(model):
    """
    Calculate the total number of learnable PReLU coefficients
    across all PReLU modules in a model.

    Args:
        model (nn.Module): PyTorch model.

    Returns:
        int: Total number of PReLU coefficients.
    """

    return sum(
        module.weight.numel()
        for module in model.modules()
        if isinstance(module, PReLU)
    )

# Step 3 - prelu_optimizer
def prelu_optimizer(model, lr=0.01, momentum=0.9, weight_decay=5e-4):
    """
    Create an SGD optimizer with momentum while excluding PReLU
    coefficients from weight decay.

    Parameters:
        model (nn.Module): PyTorch model to optimize.
        lr (float): Learning rate (default: 0.01).
        momentum (float): SGD momentum factor (default: 0.9).
        weight_decay (float): Weight decay for non-PReLU parameters
                              (default: 5e-4).

    Returns:
        torch.optim.SGD: Optimizer containing separate parameter groups
                         for regular parameters and PReLU coefficients.
    """

    # Collect learnable coefficients from every PReLU module.
    prelu_params = []
    prelu_param_ids = set()

    for module in model.modules():
        if isinstance(module, PReLU):
            param = module.weight

            # Avoid adding the same parameter more than once.
            if id(param) not in prelu_param_ids:
                prelu_params.append(param)
                prelu_param_ids.add(id(param))

    # Collect all remaining model parameters.
    # These parameters will receive weight decay.
    other_params = [
        param
        for param in model.parameters()
        if id(param) not in prelu_param_ids
    ]

    # Build parameter groups, excluding empty groups.
    param_groups = []

    if other_params:
        param_groups.append({
            "params": other_params,
            "weight_decay": weight_decay
        })

    if prelu_params:
        param_groups.append({
            "params": prelu_params,
            "weight_decay": 0.0
        })

    # Create SGD optimizer with shared learning rate and momentum.
    optimizer = torch.optim.SGD(
        param_groups,
        lr=lr,
        momentum=momentum
    )

    return optimizer

# Step 4 - he_std
import math


def fans(weight):
    """
    Calculate fan-in and fan-out for a layer's weight tensor.

    Supported weight shapes:
        - Fully connected: (d, c)
        - Convolutional: (d, c, k, k)

    Here:
        d: Number of output channels or units.
        c: Number of input channels or units.
        k: Kernel size.

    Returns:
        tuple: (n, n_hat)
            n: Number of connections into one response (fan-in).
            n_hat: Number of connections out of one input (fan-out).
    """

    shape = tuple(weight.shape)

    if len(shape) == 2:
        # Fully connected layer.
        d, c = shape

        n = c
        n_hat = d

    elif len(shape) == 4:
        # Convolutional layer.
        d, c, k_h, k_w = shape

        n = c * k_h * k_w
        n_hat = d * k_h * k_w

    else:
        raise ValueError(
            "Weight must have shape (d, c) or (d, c, k, k)."
        )

    if any(dim <= 0 for dim in shape):
        raise ValueError("Weight dimensions must be positive.")

    return int(n), int(n_hat)


def xavier_std(n):
    """
    Calculate the standard deviation for Xavier initialization.

    Formula:
        std = sqrt(1 / n)

    Args:
        n (int): Number of input connections (fan-in).

    Returns:
        float: Xavier initialization standard deviation.
    """

    if n <= 0:
        raise ValueError("n must be positive.")

    return math.sqrt(1.0 / n)


def he_std(n, a=0.0):
    """
    Calculate the standard deviation for He initialization,
    generalized for Parametric ReLU (PReLU).

    Formula:
        std = sqrt(2 / ((1 + a^2) * n))

    Args:
        n (int): Number of input connections (fan-in).
        a (float): Initial negative slope of PReLU.
                   Defaults to 0.0 (standard ReLU).

    Returns:
        float: He initialization standard deviation.
    """

    if n <= 0:
        raise ValueError("n must be positive.")

    return math.sqrt(2.0 / ((1.0 + a**2) * n))

# Step 5 - init_weights_
def init_weights_(model, method="he", a=0.0, mode="fan_in"):
    """
    Reinitialize all Linear and Conv2d layers in a model.

    Supported initialization methods:
        - "he": He initialization, generalized for PReLU.
        - "xavier": Xavier initialization.
        - Numeric value: Uses the value as a fixed standard deviation.

    Parameters:
        model (nn.Module): PyTorch model to initialize.
        method (str or float): Initialization method or fixed standard deviation.
        a (float): Initial negative slope for PReLU (default: 0.0).
        mode (str): Determines which fan value to use:
                    "fan_in"  - Number of connections into one response.
                    "fan_out" - Number of connections out of one input.

    Returns:
        nn.Module: The reinitialized model.
    """

    # Validate the initialization mode.
    if mode not in ("fan_in", "fan_out"):
        raise ValueError("mode must be either 'fan_in' or 'fan_out'.")

    # Reinitialize weights without tracking gradients.
    with torch.no_grad():

        # Iterate through every module in the model.
        for layer in model.modules():

            # Initialize only Linear and Conv2d layers.
            if isinstance(layer, (nn.Linear, nn.Conv2d)):

                # Calculate fan-in and fan-out.
                n, n_hat = fans(layer.weight)

                # Select the appropriate fan value.
                fan = n if mode == "fan_in" else n_hat

                # Determine the weight standard deviation.
                if method == "he":
                    std = he_std(fan, a)

                elif method == "xavier":
                    std = xavier_std(fan)

                elif isinstance(method, (int, float)) and not isinstance(method, bool):
                    std = float(method)

                    if not math.isfinite(std) or std < 0:
                        raise ValueError(
                            "The constant standard deviation must be finite and non-negative."
                        )

                else:
                    raise ValueError(
                        "method must be 'he', 'xavier', or a numeric standard deviation."
                    )

                # Initialize weights from a zero-mean Gaussian distribution.
                layer.weight.normal_(mean=0.0, std=std)

                # Initialize biases to zero, if present.
                if layer.bias is not None:
                    layer.bias.zero_()

    return model

