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

# Step 6 - PlainNet
class PlainNet(nn.Module):
    """
    Deep fully connected neural network with rectifier activations.

    The network contains:
        - depth - 1 hidden Linear layers.
        - One activation after each hidden Linear layer.
        - One final Linear output layer (head).

    Supported activations:
        - "relu": Standard ReLU.
        - "prelu": Channel-wise PReLU.
        - "prelu_shared": Channel-shared PReLU.

    No normalization, dropout, or skip connections are used.

    Args:
        depth (int): Total number of weight layers, including the output layer.
        width (int): Number of neurons in each hidden layer.
        act (str): Activation function to use.
        n_in (int): Number of input features.
        n_classes (int): Number of output classes.
    """

    def __init__(
        self,
        depth=30,
        width=128,
        act="relu",
        n_in=784,
        n_classes=10
    ):
        super().__init__()

        # Validate the network configuration.
        if depth < 2:
            raise ValueError("depth must be at least 2.")

        if width < 1 or n_in < 1 or n_classes < 1:
            raise ValueError(
                "width, n_in, and n_classes must be positive."
            )

        if act not in ("relu", "prelu", "prelu_shared"):
            raise ValueError(
                "act must be 'relu', 'prelu', or 'prelu_shared'."
            )

        # Store the network configuration.
        self.depth = depth
        self.width = width
        self.act_type = act
        self.n_in = n_in
        self.n_classes = n_classes

        # Create depth - 1 hidden Linear layers.
        # The first layer maps n_in features to width.
        # All subsequent hidden layers map width to width.
        self.layers = nn.ModuleList([
            nn.Linear(
                n_in if i == 0 else width,
                width
            )
            for i in range(depth - 1)
        ])

        # Create one activation module for every hidden layer.
        self.acts = nn.ModuleList()

        for _ in range(depth - 1):

            if act == "relu":
                activation = nn.ReLU()

            elif act == "prelu":
                # One learnable coefficient per hidden feature.
                activation = PReLU(width)

            else:
                # One learnable coefficient shared across features.
                activation = PReLU()

            self.acts.append(activation)

        # Final output layer (classifier head).
        self.head = nn.Linear(width, n_classes)

    def responses(self, x):
        """
        Return the pre-activation responses of every weight layer.

        The input is flattened into shape (B, n_in).

        Returns:
            list[torch.Tensor]:
                A list containing depth tensors:
                - One pre-activation response per hidden layer.
                - The final output layer's response as the last element.
        """

        # Flatten the input while preserving the batch dimension.
        x = x.reshape(x.shape[0], -1)

        if x.shape[1] != self.n_in:
            raise ValueError(
                f"Expected {self.n_in} input features, "
                f"but received {x.shape[1]}."
            )

        # Store the pre-activation responses of all layers.
        outputs = []

        # Process the hidden layers.
        for layer, activation in zip(self.layers, self.acts):

            # Compute the linear response before activation.
            x = layer(x)

            # Save the pre-activation response.
            outputs.append(x)

            # Apply the corresponding rectifier activation.
            x = activation(x)

        # Compute the final output layer's response.
        x = self.head(x)

        # The head output is the final response.
        outputs.append(x)

        return outputs

    def forward(self, x):
        """
        Forward pass returning the network's final logits.

        Args:
            x (torch.Tensor): Input batch.

        Returns:
            torch.Tensor: Output logits of shape (B, n_classes).
        """

        # The final element of responses is the head's output.
        return self.responses(x)[-1]

# Step 7 - layer_stds
import torch.nn.functional as F


def layer_stds(model, x, labels):
    """
    Measure the standard deviation of forward responses and their
    backward gradients at every layer of a PlainNet.

    Parameters:
        model (PlainNet): Deep neural network.
        x (torch.Tensor): Input batch.
        labels (torch.Tensor): Ground-truth class labels.

    Returns:
        tuple:
            forward (list[float]): Standard deviation of each layer's
                                   pre-activation response.
            backward (list[float]): Standard deviation of each layer's
                                    gradient after backpropagation.

        Both lists contain one entry per weight layer, with the
        output head's measurements appearing last.
    """

    # Obtain the pre-activation responses from every layer.
    ys = model.responses(x)

    # Retain gradients for all intermediate response tensors.
    # This allows us to inspect their gradients after backward().
    for y in ys:
        y.retain_grad()

    # Compute the cross-entropy loss using the final layer's logits.
    loss = F.cross_entropy(ys[-1], labels)

    # Backpropagate the loss through the entire network.
    loss.backward()

    # Measure the standard deviation of forward responses.
    forward = [
        y.std().item()
        for y in ys
    ]

    # Measure the standard deviation of backward gradients.
    backward = [
        y.grad.std().item()
        for y in ys
    ]

    # Clear parameter gradients so the measurement does not
    # leave accumulated gradients in the model.
    model.zero_grad()

    return forward, backward

# Step 8 - variance_product
def variance_product(model, a=0.0, direction="forward"):
    """
    Calculate the theoretical variance change across a network.

    The calculation follows the product formula:

        Product = Π [0.5 * (1 + a²) * n_l * Var(W_l)]

    The first weight layer is skipped.

    Parameters:
        model (nn.Module): Neural network model.
        a (float): Negative slope of the rectifier (default: 0.0).
        direction (str): Determines the connection count:
                         "forward"  -> fan-in.
                         "backward" -> fan-out.

    Returns:
        float: Product of the theoretical variance factors.
    """

    if direction not in ("forward", "backward"):
        raise ValueError(
            "direction must be either 'forward' or 'backward'."
        )

    # Collect all Linear and Conv2d weight layers
    # in their model.modules() traversal order.
    weight_layers = [
        module
        for module in model.modules()
        if isinstance(module, (nn.Linear, nn.Conv2d))
    ]

    # Start with the multiplicative identity.
    product = 1.0

    # Skip the first weight layer, as required by the paper's comparison.
    for layer in weight_layers[1:]:

        # Calculate fan-in and fan-out.
        n, n_hat = fans(layer.weight)

        # Select the appropriate connection count.
        if direction == "forward":
            connections = n
        else:
            connections = n_hat

        # Calculate the variance of the layer's actual weights.
        weight_variance = layer.weight.var().item()

        # Calculate the theoretical variance propagation factor.
        factor = (
            0.5
            * (1.0 + a**2)
            * connections
            * weight_variance
        )

        # Accumulate the product across layers.
        product *= factor

    return float(product)


def per_layer_factor(stds):
    """
    Calculate the average standard-deviation scaling factor per layer.

    Formula:
        (stds[-1] / stds[0]) ** (1 / (len(stds) - 1))

    Parameters:
        stds (list): Standard deviations measured across layers.

    Returns:
        float: Average multiplicative change in standard deviation
               from one layer to the next.
    """

    if len(stds) < 2:
        raise ValueError(
            "At least two standard deviations are required."
        )

    if stds[0] <= 0:
        raise ValueError(
            "The first standard deviation must be positive."
        )

    # Calculate the average multiplicative change per layer.
    factor = (stds[-1] / stds[0]) ** (1.0 / (len(stds) - 1))

    return float(factor)

# Step 9 - train
import os
import gzip
import tempfile
import urllib.request
import numpy as np


def load_fashion(n_train=8000, n_test=2000):
    """
    Load Fashion-MNIST data from the compressed IDX files.

    The downloaded files are cached in the temporary directory.

    Returns:
        tuple:
            X_train: Standardized training images of shape (n_train, 784).
            Y_train: Training labels.
            X_test: Standardized test images of shape (n_test, 784).
            Y_test: Test labels.
    """

    base = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"

    def fetch(name, offset):
        path = os.path.join(tempfile.gettempdir(), "fashion_" + name)

        if not os.path.exists(path):
            urllib.request.urlretrieve(base + name, path)

        with gzip.open(path, "rb") as f:
            return np.frombuffer(f.read(), dtype=np.uint8, offset=offset)

    x = fetch("t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784)[: n_train + n_test]
    y = fetch("t10k-labels-idx1-ubyte.gz", 8)[: n_train + n_test]

    X = (torch.tensor(x, dtype=torch.float32) / 255.0 - 0.2860) / 0.3530
    Y = torch.tensor(y.astype(np.int64))

    return X[:n_train], Y[:n_train], X[n_train:], Y[n_train:]


def accuracy(model, X, Y):
    """
    Calculate classification accuracy without computing gradients.

    Parameters:
        model (nn.Module): Trained neural network.
        X (torch.Tensor): Input images.
        Y (torch.Tensor): Ground-truth labels.

    Returns:
        float: Fraction of correctly classified samples.
    """

    # Disable gradient computation during evaluation.
    with torch.no_grad():

        # Obtain predictions from the model.
        logits = model(X)

        # Select the class with the highest predicted logit.
        predictions = logits.argmax(dim=1)

        # Calculate the fraction of correctly classified samples.
        acc = (predictions == Y).float().mean()

    return float(acc.item())


def train(model, X, Y, steps, lr=0.003, batch_size=128, seed=0):
    """
    Train a neural network using seeded minibatch SGD.

    Uses the custom PReLU optimizer with:
        - Momentum: 0.9
        - Weight decay: 0.0005 for regular parameters.
        - No weight decay for PReLU coefficients.

    Parameters:
        model (nn.Module): Neural network to train.
        X (torch.Tensor): Training input images.
        Y (torch.Tensor): Training labels.
        steps (int): Number of optimization steps.
        lr (float): Learning rate (default: 0.003).
        batch_size (int): Minibatch size (default: 128).
        seed (int): Random seed for minibatch sampling.

    Returns:
        list[float]: Training loss recorded after every optimization step.
    """

    if steps < 0:
        raise ValueError("steps must be non-negative.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if len(X) == 0 or len(X) != len(Y):
        raise ValueError("X and Y must have the same non-zero length.")

    # Create the optimizer using the PReLU-specific parameter groups.
    optimizer = prelu_optimizer(model, lr=lr)

    # Create a seeded random number generator for reproducible batches.
    g = torch.Generator().manual_seed(seed)

    # Store the loss from every optimization step.
    losses = []

    # Set the model to training mode.
    model.train()

    for step in range(steps):

        # Randomly sample a minibatch using the seeded generator.
        ix = torch.randint(
            0,
            len(X),
            (batch_size,),
            generator=g
        )

        # Compute the cross-entropy loss for the sampled minibatch.
        loss = F.cross_entropy(
            model(X[ix]),
            Y[ix]
        )

        # Clear gradients from the previous optimization step.
        optimizer.zero_grad()

        # Compute gradients using backpropagation.
        loss.backward()

        # Update model parameters using SGD with momentum.
        optimizer.step()

        # Record the loss as a Python float.
        losses.append(loss.item())

    return losses

# Step 10 - compare_inits
def steps_to_reach(losses, target, window=20):
    """
    Find the first training step at which the moving-average loss
    falls below the specified target.

    The average is calculated over the previous `window` losses.

    Parameters:
        losses (list[float]): Training losses.
        target (float): Target loss threshold.
        window (int): Number of consecutive losses to average.

    Returns:
        int or None:
            First qualifying step count, or None if the target
            is never reached.
    """

    if window <= 0:
        raise ValueError("window must be a positive integer.")

    if window > len(losses):
        return None

    # Check every complete rolling window.
    for t in range(window, len(losses) + 1):

        # Calculate the mean of the previous window losses.
        mean_loss = sum(losses[t - window:t]) / window

        # Return the first step count below the target.
        if mean_loss < target:
            return t

    # The target was not reached.
    return None


def compare_inits(
    data,
    depth,
    methods=("xavier", "he"),
    steps=300,
    lr=0.003,
    seed=0
):
    """
    Compare different weight initialization methods on a PlainNet.

    For each initialization method:
        1. Set the random seed.
        2. Create and initialize a PlainNet.
        3. Measure the initial forward and backward standard deviations.
        4. Train the network.
        5. Record training losses, first-layer gradient standard
           deviation, convergence steps, and test accuracy.

    Parameters:
        data (tuple): (X_train, Y_train, X_test, Y_test).
        depth (int): Number of weight layers in the network.
        methods (tuple): Initialization methods to compare.
        steps (int): Number of training steps.
        lr (float): Learning rate.
        seed (int): Random seed for reproducibility.

    Returns:
        dict: Results indexed by initialization method.
              Each entry contains:
                  - losses: Training losses.
                  - first_grad: Initial first-layer gradient std.
                  - reach: Steps required to reach loss below 1.0.
                  - acc: Final test accuracy.
    """

    # Unpack the training and testing datasets.
    X_train, Y_train, X_test, Y_test = data

    # Store results for each initialization method.
    results = {}

    # Run the experiment separately for each method.
    for method in methods:

        # Reset the random seed for a fair comparison.
        torch.manual_seed(seed)

        # Create and initialize the plain neural network.
        model = init_weights_(
            PlainNet(depth),
            method=method
        )

        # Measure forward and backward standard deviations
        # before training, using the first 256 training samples.
        fwd, bwd = layer_stds(
            model,
            X_train[:256],
            Y_train[:256]
        )

        # Train the model using the specified learning rate
        # and the same random seed for minibatch sampling.
        losses = train(
            model,
            X_train,
            Y_train,
            steps=steps,
            lr=lr,
            seed=seed
        )

        # Record all relevant experimental results.
        results[method] = {
            "losses": losses,
            "first_grad": bwd[0],
            "reach": steps_to_reach(losses, target=1.0),
            "acc": accuracy(model, X_test, Y_test)
        }

    return results

# Step 11 - compare_activations
def compare_activations(data, depth=30, steps=300, lr=0.003, seed=0):
    """
    Compare ReLU, channel-wise PReLU, and channel-shared PReLU
    on a deep PlainNet.

    All three configurations use:
        - The same random seed.
        - The same network depth.
        - He initialization.
        - The same training dataset and minibatch settings.
        - The same learning rate and number of training steps.

    Initialization settings:
        - ReLU: a = 0.0
        - PReLU: a = 0.25
        - PReLU Shared: a = 0.25

    Parameters:
        data (tuple): (X_train, Y_train, X_test, Y_test).
        depth (int): Number of weight layers (default: 30).
        steps (int): Number of training steps (default: 300).
        lr (float): Learning rate (default: 0.003).
        seed (int): Random seed (default: 0).

    Returns:
        dict: Results for each activation configuration, containing:
            - losses: Training losses as Python floats.
            - acc: Final test accuracy.
            - extra: Total number of PReLU coefficients.
            - coeffs: Mean learned coefficient of each PReLU layer.
    """

    # Unpack the training and testing datasets.
    X_train, Y_train, X_test, Y_test = data

    # Define the activation configurations and their
    # corresponding initial negative slopes.
    activations = {
        "relu": 0.0,
        "prelu": 0.25,
        "prelu_shared": 0.25
    }

    # Store the results of all three experiments.
    results = {}

    # Run the experiment in the specified activation order.
    for act, a in activations.items():

        # Reset the random seed for a reproducible comparison.
        torch.manual_seed(seed)

        # Create a PlainNet with the selected activation.
        model = PlainNet(
            depth=depth,
            act=act
        )

        # Apply He initialization using the appropriate
        # starting negative slope for the activation.
        init_weights_(
            model,
            method="he",
            a=a
        )

        # Train the model using the same training configuration.
        losses = train(
            model,
            X_train,
            Y_train,
            steps=steps,
            lr=lr,
            seed=seed
        )

        # Evaluate the trained model on the test dataset.
        acc = accuracy(
            model,
            X_test,
            Y_test
        )

        # Count the total number of PReLU coefficients.
        extra = extra_parameters(model)

        # Collect the mean learned coefficient from every
        # PReLU module, preserving their model order.
        coeffs = [
            float(module.weight.mean().item())
            for module in model.modules()
            if isinstance(module, PReLU)
        ]

        # Store the experimental results.
        results[act] = {
            "losses": losses,
            "acc": acc,
            "extra": extra,
            "coeffs": coeffs
        }

    return results

