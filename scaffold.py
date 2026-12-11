"""
Delving Deep into Rectifiers: PReLU and He Initialization from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Delving Deep into Rectifiers from scratch in PyTorch (He, Zhang, Ren and Sun, 2015).

Story: check the hand-written PReLU gradients; measure the forward and backward signal
layer by layer in a 30-layer plain ReLU network under three initializations and compare
with the paper's product formula; then train plain networks of growing depth on
Fashion-MNIST with the paper's initialization and with Xavier's, and compare ReLU with
channel-wise and channel-shared PReLU at 30 layers. Takes about a minute on a CPU.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def main():
    # ---- 1. PReLU ----
    torch.manual_seed(0)
    y = torch.randn(4, 3, 5, 5, dtype=torch.double, requires_grad=True)
    a = torch.tensor([0.25, -0.1, 0.7], dtype=torch.double, requires_grad=True)
    ok = torch.autograd.gradcheck(PReLUFunction.apply, (y, a))
    layer = PReLU(3)
    x = torch.randn(4, 3, 5, 5)
    same = torch.allclose(layer(x), F.prelu(x, layer.weight.detach()), atol=1e-6)
    print(f"[1] PReLU: hand-written gradients pass gradcheck: {ok}; matches F.prelu: {same}")
    net = PlainNet(30, act="prelu")
    print(f"    a 30-layer PReLU network adds {extra_parameters(net)} coefficients to "
          f"{sum(p.numel() for p in net.parameters()) - extra_parameters(net)} weights and biases "
          f"(channel-shared: {extra_parameters(PlainNet(30, act='prelu_shared'))})")

    # ---- 2. The signal through 30 layers at initialization ----
    data = load_fashion()
    X_train, Y_train = data[0], data[1]
    xb, yb = X_train[:512], Y_train[:512]
    print("\n[2] standard deviation of the responses (forward) and their gradients (backward), 30-layer ReLU network")
    print(f"    {'init':<20}{'layer 1':>10}{'layer 10':>10}{'layer 20':>10}{'layer 29':>10}   per-layer factor   predicted Var ratio / measured")
    for name, method in (("He (paper)", "he"), ("Xavier", "xavier"), ("fixed std 0.01", 0.01)):
        torch.manual_seed(0)
        model = init_weights_(PlainNet(30), method)
        fwd, bwd = layer_stds(model, xb, yb)
        measured = (fwd[-1] / fwd[0]) ** 2
        predicted = variance_product(model)
        # forward: factor per layer from layer 1 up to 29; backward: from layer 29 down to 1
        for label, s, factor, tail in (("fwd", fwd, per_layer_factor(fwd[:-1]), f"   {predicted:.1e} / {measured:.1e}"),
                                       ("bwd", bwd, per_layer_factor(bwd[:-1][::-1]), "")):
            cells = "".join(f"{s[i]:>10.2e}" for i in (0, 9, 19, 28))
            print(f"    {name + ' ' + label:<20}{cells}   {factor:>16.3f}{tail}")
    print("    Xavier loses a factor of about 2^(-1/2) per layer on both passes; the paper's rule keeps both level")

    # ---- 3. Depth: the paper's initialization against Xavier's ----
    print("\n[3] plain ReLU networks on Fashion-MNIST, 300 steps, same seed and batches for both initializations")
    print(f"    {'depth':<7}{'init':<8}{'final loss':>11}{'test acc':>10}{'steps to loss < 1':>19}{'first-layer grad':>18}")
    for depth in (10, 20, 30):
        r = compare_inits(data, depth)
        for method in ("xavier", "he"):
            v = r[method]
            reach = "never" if v["reach"] is None else str(v["reach"])
            print(f"    {depth:<7}{method:<8}{sum(v['losses'][-50:]) / 50:>11.3f}{v['acc']:>10.3f}{reach:>19}{v['first_grad']:>18.1e}")
    print("    (ln 10 = 2.303 is the loss of a uniform guess: a network at that loss has learned nothing)")

    # ---- 4. ReLU against PReLU at 30 layers ----
    print("\n[4] 30 layers, the paper's initialization for each activation, 300 steps")
    r = compare_activations(data)
    for act, v in r.items():
        coeffs = v["coeffs"]
        spread = f"   mean coefficient first/last layer {coeffs[0]:.3f} / {coeffs[-1]:.3f}" if coeffs else ""
        print(f"    {act:<14} final loss {sum(v['losses'][-50:]) / 50:.3f}   test acc {v['acc']:.3f}   extra parameters {v['extra']:>5}{spread}")


if __name__ == "__main__":
    main()

