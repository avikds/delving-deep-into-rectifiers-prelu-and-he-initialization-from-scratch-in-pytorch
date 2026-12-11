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

---

Built on Deep-ML.
