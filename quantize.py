"""
===========================================================
 File:        Quantize.py

 Description: Performs quantisation to MobileNetV2 model 
===========================================================
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

# ============================================================
# Quantisation algorithm
# ============================================================
def qparams_from_minmax(xmin, xmax, n_bits=8, unsigned=False, eps=1e-12):
    """
    Returns (scale, zero_point, qmin, qmax) for uniform quant.
    - unsigned=True  -> [0, 2^b - 1]
    - unsigned=False -> symmetric int range [-2^(b-1)+1, 2^(b-1)-1]
    """
    if unsigned:
        qmin, qmax = 0, (1 << n_bits) - 1
        # (common for post-ReLU) ensure non-negative min for tighter range
        xmin = torch.zeros_like(xmin)
        scale = (xmax - xmin).clamp_min(eps) / float(qmax - qmin)
        zp = torch.round(-xmin / scale).clamp(qmin, qmax)
    else:
        qmax = (1 << (n_bits - 1)) - 1
        qmin = -qmax
        max_abs = torch.max(xmin.abs(), xmax.abs()).clamp_min(eps)
        scale = max_abs / float(qmax)
        zp = torch.zeros_like(scale)
    return scale, zp, int(qmin), int(qmax)

def quantize(x, scale, zp, qmin, qmax):
    q = torch.round(x / scale + zp)
    return q.clamp(qmin, qmax)

def dequantize(q, scale, zp):
    return (q - zp) * scale

# ============================================================
# Quantised Activations
# ============================================================
class ActFakeQuant(nn.Module):
    """
    Per-tensor activation fake-quant with configurable bits.
    Intended to be placed AFTER ReLU -> use unsigned=True.
    """
    def __init__(self, n_bits=8, unsigned=True):
        super().__init__()
        self.n_bits = n_bits
        self.unsigned = unsigned
        self.register_buffer("min_val", torch.tensor(float("inf")))
        self.register_buffer("max_val", torch.tensor(float("-inf")))
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("zp", torch.tensor(0.0))
        self.frozen = False
        self.qmin, self.qmax = None, None

    @torch.no_grad()
    def observe(self, x):
        self.min_val = torch.minimum(self.min_val, x.min())
        self.max_val = torch.maximum(self.max_val, x.max())

    @torch.no_grad()
    def freeze(self):
        """
        This function finalises the qmin and qmax for quantisation and decides scale and wp value.

        Args:
            None
        Returns:
            None
        """
        scale, zp, qmin, qmax = qparams_from_minmax(
            self.min_val, self.max_val, n_bits=self.n_bits, unsigned=self.unsigned
        )
        self.scale.copy_(scale)
        self.zp.copy_(zp)
        self.qmin, self.qmax = qmin, qmax
        self.frozen = True

    def forward(self, x):
        if not self.frozen:
            self.observe(x)
            return x
        q = quantize(x, self.scale, self.zp, self.qmin, self.qmax)
        return dequantize(q, self.scale, self.zp)


# ============================================================
# Quantised Conv2D
# ============================================================
class QuantConv2d(nn.Conv2d):
    """
    Conv2D equivalent model with quantisation induced. This inherits from nn.conv2d

    Args:
        weight_bits : weight bits for quantisation
        
    Returns:
        None
    """
    def __init__(self, *args, weight_bits=8, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_bits = weight_bits
        self.register_buffer("w_scale", torch.tensor(1.0))
        self.register_buffer("w_zp", torch.tensor(0.0))
        self.frozen = False
        self.qmin = None
        self.qmax = None

    @torch.no_grad()
    def freeze(self):
        """
        This function finalises the qmin and qmax for quantisation and decides scale and wp value.

        Args:
            None
        Returns:
            None
        """
        w = self.weight.detach().cpu()
        w_min, w_max = w.min(), w.max()
        scale, zp, qmin, qmax = qparams_from_minmax(
            w_min, w_max, n_bits=self.weight_bits, unsigned=False
        )
        self.w_scale.copy_(scale)
        self.w_zp.copy_(zp)
        self.qmin, self.qmax = qmin, qmax
        self.frozen = True

    def forward(self, x):
        if not self.frozen:
            return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        q = quantize(self.weight, self.w_scale, self.w_zp, self.qmin, self.qmax)
        w_dq = dequantize(q, self.w_scale, self.w_zp)
        return F.conv2d(x, w_dq, self.bias, self.stride, self.padding, self.dilation, self.groups)


# ============================================================
# Quantised Linear
# ============================================================
class QuantLinear(nn.Linear):
    """
    Linear equivalent model with quantisation induced. This inherits from nn.Linear

    Args:
        weight_bits : weight bits for quantisation
        
    Returns:
        None
    """
    def __init__(self, *args, weight_bits=8, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_bits = weight_bits
        self.register_buffer("w_scale", torch.tensor(1.0))
        self.register_buffer("w_zp", torch.tensor(0.0))
        self.frozen = False
        self.qmin = None
        self.qmax = None

    @torch.no_grad()
    def freeze(self):
        """
        This function finalises the qmin and qmax for quantisation and decides scale and wp value.

        Args:
            None
        Returns:
            None
        """
        w = self.weight.detach().cpu()
        w_min, w_max = w.min(), w.max()
        scale, zp, qmin, qmax = qparams_from_minmax(
            w_min, w_max, n_bits=self.weight_bits, unsigned=False
        )
        self.w_scale.copy_(scale)
        self.w_zp.copy_(zp)
        self.qmin, self.qmax = qmin, qmax
        self.frozen = True

    def forward(self, x):
        if not self.frozen:
            return F.linear(x, self.weight, self.bias)
        q = quantize(self.weight, self.w_scale, self.w_zp, self.qmin, self.qmax)
        w_dq = dequantize(q, self.w_scale, self.w_zp)
        return F.linear(x, w_dq, self.bias)

# ============================================================
# Replace Model Layers
# ============================================================
def swap_to_quant_modules(model, weight_bits=8, act_bits=8, activations_unsigned=True):
    """
    This function swaps conv2d, linear layer and activation layer to its corresponding 
    modified Quant version to induce compression. 

    Args:
        model                    original model which needs modification
        weight_bits              weight bits to quantise to
        act_bits                 activation bits to quantise to
        activation_unsigned      

    Returns:
        None
    """
    for name, m in list(model.named_children()):
        swap_to_quant_modules(m, weight_bits, act_bits, activations_unsigned)

        if isinstance(m, nn.Conv2d):
            q = QuantConv2d(
                m.in_channels, 
                m.out_channels, 
                m.kernel_size,
                stride=m.stride, 
                padding=m.padding, 
                dilation=m.dilation,
                groups=m.groups, 
                bias=(m.bias is not None),
                weight_bits=weight_bits
            )

            q.weight.data.copy_(m.weight.data)
            if m.bias is not None:
                q.bias.data.copy_(m.bias.data)
            setattr(model, name, q)

        elif isinstance(m, nn.Linear):
            q = QuantLinear(m.in_features, 
                            m.out_features, 
                            bias=(m.bias is not None), 
                            weight_bits=weight_bits)

            q.weight.data.copy_(m.weight.data)
            if m.bias is not None:
                q.bias.data.copy_(m.bias.data)
            setattr(model, name, q)

        elif isinstance(m, nn.ReLU):
            seq = nn.Sequential(OrderedDict([
                ("relu", nn.ReLU(inplace=getattr(m, "inplace", False))),
                ("aq", ActFakeQuant(n_bits=act_bits, unsigned=activations_unsigned)),
            ]))
            setattr(model, name, seq)

# ============================================================
# Freeze Quantisation
# ============================================================

def freeze_all_quant(model):
    """
    Freezes all pruned parameters. no further pruning or quantisation is done post this step

    Args:
        model

    Returns:
        None
    """
    for mod in model.modules():
        if isinstance(mod, (QuantConv2d, QuantLinear)):
            mod.freeze()
        if isinstance(mod, nn.Sequential):
            for sub in mod.modules():
                if isinstance(sub, ActFakeQuant):
                    sub.freeze()

# ============================================================
# Compression Statistics
# ============================================================

def model_size_bytes_fp32(model, sample_input):
    """
    Computes original FP32 size of the model and activations

    Args:
        model
        sample_input : example input tensor
                       e.g. torch.randn(1,3,32,32)

    Returns:
        weight size and activation size 
    """        
    weight_bytes = 0
    activation_bytes = 0

    # ----------------------------
    # weight storage
    # ----------------------------
    for p in model.parameters():
        weight_bytes += p.numel() * 4

    # ----------------------------
    # Activation storage
    # ----------------------------
    #Run the trained model forward pass with one sample input to figure out how many 
    #activation parameters are present in the model.
    hooks = []
    def activation_hook(module, inp, out):
        nonlocal activation_bytes

        if torch.is_tensor(out):
            activation_bytes += (out.numel() * 4)

    for mod in model.modules():
        if isinstance(mod,(torch.nn.ReLU,torch.nn.ReLU6)):
            hooks.append(mod.register_forward_hook(activation_hook))

    model.eval()

    with torch.no_grad():
        _ = model(sample_input)

    for h in hooks:
        h.remove()

    return weight_bytes, activation_bytes

def model_size_bytes_quant(model, sample_input, weight_bits=8, activation_bits=8):
    """
    Computes compressed size including:
    1. Quantized weights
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
    quant_overhead_bytes = 0

    for name, p in model.named_parameters():
        if "weight" in name:
            weight_bytes += p.numel() * weight_bits // 8  # intN

            # quantization metadata
            quant_overhead_bytes += 8   # scale + zero point

        elif "bias" in name:
            weight_bytes += p.numel() * 4                 # keep biases FP32

    # ----------------------------
    # Activation storage
    # ----------------------------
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

    return weight_bytes, activation_bytes, quant_overhead_bytes

def print_compression_quant(model,sample_input,weight_bits=8, activation_bits=8):
    """
    Collects original model size and its corresponding compressed model size 
    when quantisation is applied and computes compression ratio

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
    compressed_weights, compressed_activation, quant_overhead_bytes = model_size_bytes_quant(model, sample_input, weight_bits, activation_bits)

    total_compressed_weights = compressed_weights + quant_overhead_bytes
    ratio_weights = fp32_weights / compressed_weights
    ratio_activations = fp32_activation / compressed_activation
    ratio = (fp32_weights + fp32_activation)/(total_compressed_weights + compressed_activation)

    print("\n=== Quantisation Summary ===")
    print(f"FP32 weight Size: {fp32_weights/1024/1024:.2f} MB")
    print(f"Compressed weight Size: {compressed_weights/1024/1024:.2f} MB")
    print(f"FP32 activation Size: {fp32_activation/1024/1024:.2f} MB")
    print(f"Compressed activation Size: {compressed_activation/1024/1024:.2f} MB")
    print(f"Document Overhead Size: {quant_overhead_bytes} Bytes")
    print(f"Compression Ratio Weights: {ratio_weights:.2f}x")
    print(f"Compression Ratio activations: {ratio_activations:.2f}x")
    print(f"Compression Ratio total: {ratio:.2f}x")
    print("============================")

    return ratio, total_compressed_weights