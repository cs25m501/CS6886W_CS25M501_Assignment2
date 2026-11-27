"""
===========================================================
 File:        main.py

 Description: Performs training and validation of VGG6 net using 
              CIFAR10 dataset
===========================================================
"""
from augment import GetCifar10
from model import MobileNetV2
import torch
import torch.nn as nn
import math
import torch.optim as optim
import wandb
import argparse
from trainEval import train_model, val_model
from quantize import *
from pruning import *
from pruneQuant import *

if __name__ == "__main__":
    #Read input from User
    parser = argparse.ArgumentParser(description="MOBILENET-V2 CIFAR 10 Experiment")
    parser.add_argument("--name", type=str, default="default", help="Name of the testcase")
    parser.add_argument("--load_trained_model", action="store_true", help="load trained model")
    parser.add_argument("--quantise", action="store_true", help="use quantisation")
    parser.add_argument("--pruning", action="store_true", help="use pruning")
    parser.add_argument("--pruneQuant", action="store_true", help="use pruning and quantisation")
    parser.add_argument("--pruneIterative", action="store_true", help="use Iterative pruning")
    parser.add_argument("--weight_quant_bits", type=int, default=0, help="weight quantisation bits")
    parser.add_argument("--activation_quant_bits", type=int, default=0, help="activation quantisation bits")
    parser.add_argument("--prune_ratio", type=float, default=0, help="pruning ratio")
    parser.add_argument("--epochs", type=int, default=50, help="epochs to run")

    arg = parser.parse_args()

    #Use batch size of 64 for better balance
    batchSize = 64

    #Select GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #Load the CIFAR10 training and test dataset
    train_loader,test_loader = GetCifar10(batchSize)

    #Load the loss function as CrossEntropyLoss
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    if arg.load_trained_model:
        #Compute validation accuracy and loss from pretrained model as provided by user
        print("Loading pretrained model: " + arg.name)
        model = torch.load("trained_model/" + arg.name + ".pth", weights_only=False)
        test_acc, test_loss = val_model(model, device, test_loader, criterion)
        print("Validation Accuracy: " + str(test_acc) + " Validation Loss: " + str(test_loss))
    else:    
        # Initialize W&B project
        wandb.init(project="MobileNetV2_cifar10_experiment", name=arg.name)
    
        # MobileNet-V2 configuration
        model = MobileNetV2(num_classes=10)

        mode = 0

        # Based on the configurations added, mode is selected 
        # mode 0 - No compression applied
        # mode 1 - Only quantisation applied
        # mode 2 - Only pruning is applied
        # mode 3 - Both pruning and Quantisation is applied
        # mode 4 - Pruning with Iterative pruning is applied
        # mode 5 - Both pruning and Quantisation with Iterative pruning applied.

        #Based on the mode, swap the modules to its corresponding compressed modules.
        if arg.quantise:
            print("Quantisation used : weight quant bits : " + str(arg.weight_quant_bits) + " activation quant bits : " + str(arg.activation_quant_bits))
            mode = 1
            swap_to_quant_modules(model,weight_bits=arg.weight_quant_bits,act_bits=arg.activation_quant_bits,activations_unsigned=True)

        elif arg.pruning:
            mode = 2
            if (arg.pruneIterative):
                mode = 4
            print("Pruning used : Prune Ratio : " + str(arg.prune_ratio))
            swap_to_pruned_modules(model,prune_ratio=arg.prune_ratio)
        
        elif arg.pruneQuant:
            mode = 3
            if (arg.pruneIterative):
                mode = 5
            print("Pruning and Quantisation used : Prune Ratio : " + str(arg.prune_ratio) + " weight quant bits : " + str(arg.weight_quant_bits) + " activation quant bits : " + str(arg.activation_quant_bits))
            swap_to_prune_quant_modules(model,weight_bits=arg.weight_quant_bits,act_bits=arg.activation_quant_bits,prune_ratio=arg.prune_ratio,activations_unsigned=True)

        # Move the model to CPU/GPU as per availability
        model = model.to(device)

        # Use SGD optimiser with 0.9 momentum, 0.1 learning rate and weight decay of 5x10-4
        optimiser_func = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)

        #Initiate training of the model.
        quantised_accuracy = train_model(model, arg.epochs, optimiser_func, train_loader, test_loader, criterion, arg.name, device, mode, arg.prune_ratio)

        #Save the trained model
        torch.save(model, "trained_model/" + arg.name + ".pth")
    
        #Collect sample input to pass it to model once to compute activation size.
        sample_input, _ = next(iter(test_loader))
        sample_input = sample_input.to(device)
        compression_ratio = 0
        compressed_weights = 0

        #Compute the Key performance metrics like model size compression ration for both weights and activations
        if arg.quantise:
            compression_ratio, compressed_weights = print_compression_quant(model, sample_input, arg.weight_quant_bits, arg.activation_quant_bits)
        elif arg.pruning:
            compression_ratio, compressed_weights = print_compression_prune(model)     
        elif arg.pruneQuant:
            compression_ratio, compressed_weights = print_compression_prune_quant(model, sample_input, arg.weight_quant_bits, arg.activation_quant_bits)

        # ---- Log to W&B ----
        wandb.log({
            "activation_quant_bits": arg.activation_quant_bits,
            "weight_quant_bits": arg.weight_quant_bits,
            "pruning_ratio": arg.prune_ratio,
            "compression_ratio": compression_ratio,
            "model_size_mb": compressed_weights,
            "quantised_accuracy":quantised_accuracy,
        })