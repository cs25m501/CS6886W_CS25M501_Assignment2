"""
===========================================================
 File:        pruneQuant.py

 Description: Performs pruning and quantisation to MobileNetV2 model 
              with knob for iterative pruning
===========================================================
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from quantize import qparams_from_minmax,quantize,dequantize,ActFakeQuant, model_size_bytes_fp32

# ============================================================
# Prune + Quant Conv
# ============================================================

class PruneQuantConv2d(nn.Conv2d):
    """
    Conv2D equivalent model with pruning and quantisation induced. This inherits from nn.conv2d

    Args:
        weight_bits : weight bits for quantisation
        pruning_ratio : pruning ratio for pruning

    Returns:
        None
    """
    def __init__(self,
                 *args,
                 weight_bits=8,
                 prune_ratio=0.5,
                 **kwargs):

        super().__init__(*args, **kwargs)

        self.weight_bits = weight_bits
        self.prune_ratio = prune_ratio

        self.register_buffer("mask",torch.ones_like(self.weight))
        self.register_buffer("w_scale",torch.tensor(1.0))
        self.register_buffer("w_zp",torch.tensor(0.0))

        self.qmin = None
        self.qmax = None

        self.frozen = False

    @torch.no_grad()
    def freeze(self):
        """
        This function freezes the pruning of weight parameters and no more pruning is done further.
        This function finalises the qmin and qmax for quantisation and decides scale and wp value.

        Args:
            None
        Returns:
            None
        """
        w_abs = self.weight.abs().flatten()

        k = int(self.prune_ratio *w_abs.numel())

        if k > 0:
            threshold = torch.kthvalue(w_abs,k).values
            self.mask.copy_((self.weight.abs() > threshold).float())

        pruned_w = self.weight * self.mask

        scale, zp, qmin, qmax = qparams_from_minmax(
            pruned_w.min(),
            pruned_w.max(),
            n_bits=self.weight_bits,
            unsigned=False
        )

        self.w_scale.copy_(scale)
        self.w_zp.copy_(zp)

        self.qmin = qmin
        self.qmax = qmax

        self.frozen = True

    @torch.no_grad()
    def prune(self, target_ratio):
        """
        This function performs targetted pruning and freezes mask to the target provided.

        Args:
            target_ratio : target ratio to be pruned now
        Returns:
            None
        """
        w_abs = (self.weight * self.mask).abs().flatten()
        alive = int(self.mask.sum().item())
        target_alive = int(self.weight.numel() * (1 - target_ratio))

        if target_alive <= 0:
            target_alive = 1

        remove_now = alive - target_alive

        if remove_now <= 0:
            return

        alive_weights = w_abs[w_abs > 0]
        threshold = torch.kthvalue(alive_weights,remove_now).values
        self.mask *= ((self.weight.abs() > threshold).float())

    def forward(self, x):
        w = self.weight * self.mask

        if not self.frozen:
            return F.conv2d(
                x,
                w,
                self.bias,
                self.stride,
                self.padding,
                self.dilation,
                self.groups
            )

        q = quantize(
            w,
            self.w_scale,
            self.w_zp,
            self.qmin,
            self.qmax
        )

        w_dq = dequantize(
            q,
            self.w_scale,
            self.w_zp
        )

        return F.conv2d(
            x,
            w_dq,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups
        )


# ============================================================
# Prune + Quant Linear
# ============================================================

class PruneQuantLinear(nn.Linear):
    """
    Linear equivalent model with pruning and quantisation induced. This inherits from nn.Linear

    Args:
        weight_bits : weight bits for quantisation
        pruning_ratio : pruning ratio for pruning
        
    Returns:
        None
    """
    def __init__(self,
                 *args,
                 weight_bits=8,
                 prune_ratio=0.5,
                 **kwargs):

        super().__init__(*args, **kwargs)

        self.weight_bits = weight_bits
        self.prune_ratio = prune_ratio

        self.register_buffer("mask",torch.ones_like(self.weight))

        self.register_buffer("w_scale",torch.tensor(1.0))

        self.register_buffer("w_zp",torch.tensor(0.0))

        self.qmin = None
        self.qmax = None

        self.frozen = False

    @torch.no_grad()
    def freeze(self):
        """
        This function freezes the pruning of weight parameters and no more pruning is done further.
        This function finalises the qmin and qmax for quantisation and decides scale and wp value.

        Args:
            None
        Returns:
            None
        """
        w_abs = self.weight.abs().flatten()

        k = int(self.prune_ratio * w_abs.numel())

        if k > 0:
            threshold = torch.kthvalue(w_abs,k).values
            self.mask.copy_((self.weight.abs() > threshold).float())

        pruned_w = self.weight * self.mask

        scale, zp, qmin, qmax = qparams_from_minmax(
            pruned_w.min(),
            pruned_w.max(),
            n_bits=self.weight_bits,
            unsigned=False
        )

        self.w_scale.copy_(scale)
        self.w_zp.copy_(zp)

        self.qmin = qmin
        self.qmax = qmax

        self.frozen = True

    @torch.no_grad()
    def prune(self, target_ratio):
        """
        This function performs targetted pruning and freezes mask to the target provided.

        Args:
            target_ratio : target ratio to be pruned now
        Returns:
            None
        """
        w_abs = (self.weight * self.mask).abs().flatten()
        alive = int(self.mask.sum().item())
        target_alive = int(self.weight.numel() * (1 - target_ratio))

        if target_alive <= 0:
            target_alive = 1

        remove_now = alive - target_alive

        if remove_now <= 0:
            return

        alive_weights = w_abs[w_abs > 0]
        threshold = torch.kthvalue(alive_weights,remove_now).values
        self.mask *= ((self.weight.abs() > threshold).float())

    def forward(self, x):
        w = self.weight * self.mask

        if not self.frozen:
            return F.linear(x,w,self.bias)

        q = quantize(w,self.w_scale,self.w_zp,self.qmin,self.qmax)
        w_dq = dequantize(q,self.w_scale,self.w_zp)

        return F.linear(x,w_dq,self.bias)


# ============================================================
# Replace Model Layers
# ============================================================

def swap_to_prune_quant_modules(
        model,
        weight_bits=8,
        act_bits=8,
        prune_ratio=0.5,
        activations_unsigned=True):

    """
    This function swaps conv2d, linear layer and activation layer to its corresponding 
    modified pruneQuant version to induce compression. 

    Args:
        model                    original model which needs modification
        weight_bits              weight bits to quantise to
        act_bits                 activation bits to quantise to
        prune_ratio              pruning ratio to be used to mask off weight parameters
        activation_unsigned      

    Returns:
        None
    """
    for name, m in list(model.named_children()):
        swap_to_prune_quant_modules(
            m,
            weight_bits,
            act_bits,
            prune_ratio,
            activations_unsigned
        )

        if isinstance(m, nn.Conv2d):

            q = PruneQuantConv2d(
                m.in_channels,
                m.out_channels,
                m.kernel_size,
                stride=m.stride,
                padding=m.padding,
                dilation=m.dilation,
                groups=m.groups,
                bias=(m.bias is not None),
                weight_bits=weight_bits,
                prune_ratio=prune_ratio
            )

            q.weight.data.copy_(m.weight.data)

            if m.bias is not None:
                q.bias.data.copy_(m.bias.data)

            setattr(model, name, q)

        elif isinstance(m, nn.Linear):
            q = PruneQuantLinear(
                m.in_features,
                m.out_features,
                bias=(m.bias is not None),
                weight_bits=weight_bits,
                prune_ratio=prune_ratio
            )

            q.weight.data.copy_(m.weight.data)

            if m.bias is not None:
                q.bias.data.copy_(m.bias.data)

            setattr(model, name, q)

        elif isinstance(m, nn.ReLU):
            setattr(
                model,
                name,
                nn.Sequential(
                    OrderedDict([
                        ("relu", nn.ReLU()),
                        ("aq", ActFakeQuant(
                            n_bits=act_bits,
                            unsigned=activations_unsigned
                        ))
                    ])
                )
            )


# ============================================================
# Freeze Pruning and Quantization
# ============================================================

def prune_model_prune_quant(model, target_ratio):
    """
    do targeted pruning on weights

    Args:
        model
        target ratio

    Returns:
        None
    """
    for mod in model.modules():
        if isinstance(mod,(PruneQuantConv2d,PruneQuantLinear)):
            mod.prune(target_ratio)

def freeze_all_prune_quant(model):
    """
    Freezes all pruned parameters. no further pruning or quantisation is done post this step

    Args:
        model

    Returns:
        None
    """
    for mod in model.modules():
        if isinstance(mod,(PruneQuantConv2d,PruneQuantLinear)):
            mod.freeze()
        if isinstance(mod, ActFakeQuant):
            mod.freeze()

# ============================================================
# Compression Statistics
# ============================================================

def model_size_bytes_pruned_quant(model,sample_input,weight_bits=8,activation_bits=8):
    """
    Computes compressed size including:
    1. Pruned + quantized weights
    2. Quantized activations

    Args:
        model
        sample_input : example input tensor
                       e.g. torch.randn(1,3,32,32)
        weight_bits
        activation_bits

    Returns:
        weight size and activation size 
    """

    weight_bytes = 0
    activation_bytes = 0
    mask_bytes = 0
    quant_overhead_bytes = 0

    # ----------------------------
    # Weight storage
    # ----------------------------
    for mod in model.modules():
        if isinstance(mod, (PruneQuantConv2d, PruneQuantLinear)):
            remaining = int(mod.mask.sum().item())
            weight_bytes += (remaining * weight_bits/8)

            # 1 bit per mask entry
            mask_bytes += mod.mask.numel() / 8

            # quantization metadata
            quant_overhead_bytes += 8   # scale + zero point

            if mod.bias is not None:
                weight_bytes += mod.bias.numel() * 4

    # ----------------------------
    # Activation storage
    # ----------------------------

    #Run the trained model forward pass with one sample input to figure out how many 
    #activation parameters are present in the model.
    hooks = []
    def activation_hook(module, inp, out):
        nonlocal activation_bytes
        nonlocal quant_overhead_bytes

        if torch.is_tensor(out):
            activation_bytes += (out.numel() * activation_bits/8)

            # quantization metadata
            quant_overhead_bytes += 8   # scale + zero point

    for mod in model.modules():
        if isinstance(mod,(torch.nn.ReLU,torch.nn.ReLU6)):
            hooks.append(mod.register_forward_hook(activation_hook))

    model.eval()

    with torch.no_grad():
        _ = model(sample_input)

    for h in hooks:
        h.remove()

    return weight_bytes, activation_bytes, mask_bytes, quant_overhead_bytes

def print_compression_prune_quant(model,sample_input,weight_bits=8, activation_bits=8):
    """
    Collects original model size and its corresponding compressed model size 
    when both pruning and quantisation is applied and computes compression ratio

    Args:
        model
        sample_input : example input tensor
                       e.g. torch.randn(1,3,32,32)
        weight_bits
        activation_bits

    Returns:
        compression ratio and compressed weights
    """

    fp32_weights, fp32_activation = model_size_bytes_fp32(model, sample_input)
    compressed_weights, compressed_activation, mask_bytes, quant_overhead_bytes = model_size_bytes_pruned_quant(model, sample_input, weight_bits, activation_bits)

    document_overhead_size = mask_bytes + quant_overhead_bytes
    total_compressed_weights = compressed_weights + document_overhead_size

    ratio_weights = fp32_weights / compressed_weights
    ratio_activations = fp32_activation / compressed_activation
    ratio = (fp32_weights + fp32_activation)/(total_compressed_weights + compressed_activation)

    print("\n=== Prune + Quant Summary ===")
    print(f"FP32 weight Size: {fp32_weights/1024/1024:.2f} MB")
    print(f"Compressed weight Size: {compressed_weights/1024/1024:.2f} MB")
    print(f"FP32 activation Size: {fp32_activation/1024/1024:.2f} MB")
    print(f"Compressed activation Size: {compressed_activation/1024/1024:.2f} MB")
    print(f"Document Overhead Size: {document_overhead_size} Bytes")
    print(f"Compression Ratio Weights: {ratio_weights:.2f}x")
    print(f"Compression Ratio activations: {ratio_activations:.2f}x")
    print(f"Compression Ratio total: {ratio:.2f}x")
    print("============================")

    return ratio, total_compressed_weights