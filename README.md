# MobileNetV2 Compression Experiments on CIFAR-10

## Overview

This repository contains experiments for evaluating **model compression techniques** on a **MobileNetV2** model trained on the **CIFAR-10 dataset**.

The study investigates the impact of:

- Weight Quantisation
- Activation Quantisation
- Weight Pruning
- Iterative Pruning
- Combined Pruning + Quantisation

on:

- Classification Accuracy
- Model Size
- Compression Ratio
- Sparsity Levels

---

## Setup

### Requirements

- Python 3.8+
- PyTorch
- torchvision
- NumPy
- pandas

Install dependencies:

```bash
pip install torch torchvision numpy pandas
```

### Seed Configuration

A fixed seed of 42 was used for Python, NumPy, and PyTorch, with deterministic CUDA and DataLoader worker initialization enabled to ensure reproducible experimental results.

---

## Running Experiments

### Baseline (No Compression)

```bash
python main.py --name="CS25M501_No_Compression"
```

### Quantisation

```bash
python main.py --name="CS25M501_Quantise_W8_A8" --quantise --weight_quant_bits=8 --activation_quant_bits=8

python main.py --name="CS25M501_Quantise_W4_A4" --quantise --weight_quant_bits=4 --activation_quant_bits=4

python main.py --name="CS25M501_Quantise_W2_A2" --quantise --weight_quant_bits=2 --activation_quant_bits=2
```

### Pruning

```bash
python main.py --name="CS25M501_pruning_P0.9" --pruning --prune_ratio=0.9

python main.py --name="CS25M501_pruning_iter_P0.9" --pruning --pruneIterative --prune_ratio=0.9
```

### Pruning + Quantisation

```bash
python main.py --name="CS25M501_PruneQuant_P0.9_W8_A8" --pruneQuant --prune_ratio=0.9 --weight_quant_bits=8 --activation_quant_bits=8

python main.py --name="CS25M501_PruneQuant_iter_P0.9_W8_A8" --pruneQuant --pruneIterative --prune_ratio=0.9 --weight_quant_bits=8 --activation_quant_bits=8

python main.py --name="CS25M501_PruneQuant_iter_P0.9_W4_A4" --pruneQuant --pruneIterative --prune_ratio=0.9 --weight_quant_bits=4 --activation_quant_bits=4

python main.py --name="CS25M501_PruneQuant_iter_P0.9_W2_A2" --pruneQuant --pruneIterative --prune_ratio=0.9 --weight_quant_bits=2 --activation_quant_bits=2
```

### Load from Trained Model

```bash
python main.py --name="CS25M501_PruneQuant_P0.9_W8_A8" ---load_trained_model
'''