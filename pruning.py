"""
===========================================================
 File:        pruning.py

 Description: Performs pruning to MobileNetV2 model 
              with knob for iterative pruning
===========================================================
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# Prunable Conv2D
# ============================================================

class PrunedConv2d(nn.Conv2d):
    """
    Conv2D equivalent model with pruning induced. This inherits from nn.conv2d

    Args:
        pruning_ratio : pruning ratio for pruning
        
    Returns:
        None
    """
    def __init__(self, *args, prune_ratio=0.5, **kwargs):
        super().__init__(*args, **kwargs)

        self.prune_ratio = prune_ratio
        self.register_buffer("mask", torch.ones_like(self.weight))
        self.frozen = False

    @torch.no_grad()
    def freeze(self):
        """
        This function freezes the pruning of weight parameters and no more pruning is done further.

        Args:
            None
        Returns:
            None
        """
        w_abs = self.weight.abs().flatten()

        k = int(self.prune_ratio * w_abs.numel())

        if k == 0:
            self.mask.fill_(1)
        else:
            threshold = torch.kthvalue(w_abs, k).values
            self.mask.copy_((self.weight.abs() > threshold).float())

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
        w_pruned = self.weight * self.mask

        return F.conv2d(
            x,
            w_pruned,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


# ============================================================
# Prunable Linear
# ============================================================

class PrunedLinear(nn.Linear):
    """
    Linear equivalent model with pruning induced. This inherits from nn.Linear

    Args:
        pruning_ratio : pruning ratio for pruning
        
    Returns:
        None
    """
    def __init__(self, *args, prune_ratio=0.5, **kwargs):
        super().__init__(*args, **kwargs)

        self.prune_ratio = prune_ratio
        self.register_buffer("mask", torch.ones_like(self.weight))
        self.frozen = False

    @torch.no_grad()
    def freeze(self):
        """
        This function freezes the pruning of weight parameters and no more pruning is done further.

        Args:
            None
        Returns:
            None
        """
        w_abs = self.weight.abs().flatten()
        k = int(self.prune_ratio * w_abs.numel())

        if k == 0:
            self.mask.fill_(1)
        else:
            threshold = torch.kthvalue(w_abs, k).values
            self.mask.copy_((self.weight.abs() > threshold).float())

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
        w_pruned = self.weight * self.mask

        return F.linear(x, w_pruned, self.bias)


# ============================================================
# Replace Model Layers
# ============================================================

def swap_to_pruned_modules(model, prune_ratio=0.5):

    for name, m in list(model.named_children()):

        swap_to_pruned_modules(m, prune_ratio)

        if isinstance(m, nn.Conv2d):

            p = PrunedConv2d(
                m.in_channels,
                m.out_channels,
                m.kernel_size,
                stride=m.stride,
                padding=m.padding,
                dilation=m.dilation,
                groups=m.groups,
                bias=(m.bias is not None),
                prune_ratio=prune_ratio,
            )

            p.weight.data.copy_(m.weight.data)

            if m.bias is not None:
                p.bias.data.copy_(m.bias.data)

            setattr(model, name, p)

        elif isinstance(m, nn.Linear):

            p = PrunedLinear(
                m.in_features,
                m.out_features,
                bias=(m.bias is not None),
                prune_ratio=prune_ratio,
            )

            p.weight.data.copy_(m.weight.data)

            if m.bias is not None:
                p.bias.data.copy_(m.bias.data)

            setattr(model, name, p)


# ============================================================
# Freeze Pruning masks
# ============================================================

def prune_model_prune(model, target_ratio):
    """
    do targeted pruning on weights

    Args:
        model
        target ratio

    Returns:
        None
    """
    for mod in model.modules():
        if isinstance(mod,(PrunedConv2d,PrunedLinear)):
            mod.prune(target_ratio)

def freeze_all_pruning(model):
    """
    Freezes all pruned parameters. no further pruning is done post this step

    Args:
        model

    Returns:
        None
    """
    for mod in model.modules():
        if isinstance(mod, (PrunedConv2d, PrunedLinear)):
            mod.freeze()


# ============================================================
# Compression Statistics
# ============================================================

def count_weights(model):
    total_size = 0
    for name, p in model.named_parameters():
        if "weight" in name:
            total_size += p.numel() * 4

    return total_size 


def count_remaining_weights(model):
    total_size = 0
    mask_bytes = 0

    for mod in model.modules():
        if isinstance(mod, (PrunedConv2d, PrunedLinear)):
            total_size += int(mod.mask.sum().item()) * 4
    
            # 1 bit per mask entry
            mask_bytes += mod.mask.numel() / 8

    return total_size, mask_bytes


def print_compression_prune(model):
    total_size = count_weights(model)
    compressed_size, mask_bytes = count_remaining_weights(model)

    total_compressed_size = compressed_size + mask_bytes
    ratio = total_size/total_compressed_size

    print("\n=== Pruning Summary ===")
    print(f"FP32 Size: {total_size/1024/1024:.2f} MB")
    print(f"Compressed Size: {compressed_size/1024/1024:.2f} MB")
    print(f"Document Overhead Size: {mask_bytes} Bytes")
    print(f"Compression Ratio total: {ratio:.2f}x")
    print("============================")

    return ratio, total_compressed_size