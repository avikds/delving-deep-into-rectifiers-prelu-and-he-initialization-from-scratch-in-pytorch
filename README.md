# Delving Deep into Rectifiers: PReLU and He Initialization from Scratch in PyTorch

Delving Deep into Rectifiers (He, Zhang, Ren and Sun, 2015), rebuilt in PyTorch. The paper makes two contributions for networks built on rectified linear units. The first is PReLU, a rectifier whose slope on negative inputs is a learned parameter, one per channel or one per layer. The second is an initialization derived from the variance of each layer's responses, which accounts for the rectifier halving the signal and gives weights a standard deviation of the square root of 2 over n. You write PReLU as an autograd function with the paper's hand-derived gradients and train its coefficients with momentum and no weight decay. Then you derive the initialization, implement it next to the Xavier rule it replaces, and measure the forward and backward variance layer by layer in a 30-layer plain ReLU network, checking each measurement against the paper's product formula. Last, you reproduce the paper's depth experiment on Fashion-MNIST on a CPU: a 30-layer network with no normalization and no shortcuts trains with the paper's initialization and stalls with Xavier's, and PReLU fits it better than ReLU.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** PReLUFunction
- [x] **2.** PReLU
- [x] **3.** prelu_optimizer
- [x] **4.** he_std
- [x] **5.** init_weights_
- [x] **6.** PlainNet
- [x] **7.** layer_stds
- [x] **8.** variance_product
- [x] **9.** train
- [x] **10.** compare_inits
- [x] **11.** compare_activations

## Results

```
[1] PReLU: hand-written gradients pass gradcheck: True; matches F.prelu: True
    a 30-layer PReLU network adds 3712 coefficients to 564106 weights and biases (channel-shared: 29)

[2] standard deviation of the responses (forward) and their gradients (backward), 30-layer ReLU network
    init                   layer 1  layer 10  layer 20  layer 29   per-layer factor   predicted Var ratio / measured
    He (paper) fwd        1.44e+00  6.36e-01  5.49e-01  7.04e-01              0.975   9.0e-01 / 1.2e-01
    He (paper) bwd        1.28e-04  1.56e-04  1.79e-04  1.64e-04              0.991
    Xavier fwd            1.02e+00  1.99e-02  5.36e-04  3.04e-05              0.689   1.7e-09 / 2.2e-10
    Xavier bwd            5.40e-09  1.50e-07  5.47e-06  1.14e-04              0.701
    fixed std 0.01 fwd    2.85e-01  1.69e-11  1.57e-22  2.69e-32              0.078   2.2e-64 / 2.8e-65
    fixed std 0.01 bwd    1.94e-36  1.77e-26  1.88e-15  1.29e-05              0.079
    Xavier loses a factor of about 2^(-1/2) per layer on both passes; the paper's rule keeps both level

[3] plain ReLU networks on Fashion-MNIST, 300 steps, same seed and batches for both initializations
    depth  init     final loss  test acc  steps to loss < 1  first-layer grad
    10     xavier        0.699     0.717                169           1.4e-05
    10     he            0.436     0.808                 45           3.4e-04
    20     xavier        2.295     0.188              never           5.5e-07
    20     he            0.481     0.793                 67           4.6e-04
    30     xavier        2.302     0.086              never           1.1e-08
    30     he            0.568     0.775                 71           2.6e-04
    (ln 10 = 2.303 is the loss of a uniform guess: a network at that loss has learned nothing)

[4] 30 layers, the paper's initialization for each activation, 300 steps
    relu           final loss 0.568   test acc 0.775   extra parameters     0
    prelu          final loss 0.493   test acc 0.771   extra parameters  3712   mean coefficient first/last layer 0.250 / 0.250
    prelu_shared   final loss 0.519   test acc 0.786   extra parameters    29   mean coefficient first/last layer 0.201 / 0.274
```
