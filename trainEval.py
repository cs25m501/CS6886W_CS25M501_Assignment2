"""
===========================================================
 File:        trainEval.py

 Description: Provides API for training and validating the model
===========================================================
"""
import wandb
import pandas as pd
import torch
from pruning import *
from quantize import *
from pruneQuant import *

def val_model(model, device, test_loader, criterion):
    """
    This function validates the model

    Args:
        model : stacked model
        device: cpu or gpu to train the model
        test_loader : test dataset
        criterion : Loss function to be used

    Returns: None
    """
    model.eval()

    test_loss = 0.0
    total = 0
    correct = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)

            #Pass input to model and get the input
            outputs = model(data)

            # compute the loss for generated output and expected target
            loss = criterion(outputs, target)

            # accumulate the test loss
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

    #Compute test accuracy, test loss
    test_acc = 100. * correct / total
    test_loss = test_loss/len(data)

    return test_acc, test_loss

def train_model(model, epochs, optimizer, train_loader, test_loader, criterion, file_name, device, mode, prune_ratio):
    """
    This function trains the model

    Args:
        model : stacked model
        epochs : number of epochs to train
        optimizer : optimiser function to be used
        train_loader : train dataset
        test_loader : test dataset
        criterion : Loss function to be used
        file_name : file name of CSV to load data
        device: cpu or gpu to train the model

    Returns: None
    """
    train_accs = []
    test_accs = []
    train_losses = []
    test_losses = []
    epochs_list = []

    for epoch in range(epochs):
        model.train()

        train_loss = 0.0
        total = 0
        correct = 0

        # This loop performs certain actions such as freezing all compression post 80% epochs,
        # And based on mode, performs iterative pruning of eliminating weights (25% of target pruning done after every 20% epochs)
        if (mode == 1):
            if epoch == 9*(epochs/10):
                print("Freezed all quantization")
                freeze_all_quant(model)

        elif (mode == 2):
            if epoch == 9*(epochs/10):
                print("Freezed all pruning")
                freeze_all_pruning(model)

        elif (mode == 3):
            if epoch == 9*(epochs/10):
                print("Freezed all pruning quantization")
                freeze_all_prune_quant(model)

        elif (mode == 4):
            if epoch == epochs/5:
                print("Pruned 25% weights of prune ratio")
                prune_model_prune(model, prune_ratio * 0.25)

            elif epoch == 2*(epochs/5):
                print("Pruned 50% weights of prune ratio")
                prune_model_prune(model, prune_ratio * 0.5)

            elif epoch == 3*(epochs/5):
                print("Pruned 75% weights of prune ratio")
                prune_model_prune(model, prune_ratio * 0.75)

            elif epoch == 4*(epochs/5):
                print("Pruned 100% weights of prune ratio")
                prune_model_prune(model, prune_ratio)

            elif epoch == 9*(epochs/10):
                print("Freezed all pruning")
                freeze_all_pruning(model)

        elif (mode == 5):
            if epoch == epochs/5:
                print("Pruned 25% weights of prune ratio")
                prune_model_prune_quant(model, prune_ratio * 0.25)

            elif epoch == 2*(epochs/5):
                print("Pruned 50% weights of prune ratio")
                prune_model_prune_quant(model, prune_ratio * 0.5)

            elif epoch == 3*(epochs/5):
                print("Pruned 75% weights of prune ratio")
                prune_model_prune_quant(model, prune_ratio * 0.75)

            elif epoch == 4*(epochs/5):
                print("Pruned 100% weights of prune ratio")
                prune_model_prune_quant(model, prune_ratio)

            elif epoch == 9*(epochs/10):
                print("Freezed all pruning quantization")
                freeze_all_prune_quant(model)

        for data, target in train_loader:
            data, target = data.to(device), target.to(device)

            # Initialise all the gradients to 0 before this iteration
            optimizer.zero_grad()

            #Pass input to model and get the input
            outputs = model(data)

            # compute the loss for generated output and expected target
            loss = criterion(outputs, target)

            # generate gradients for all weights in the model
            loss.backward()

            # update the weight using chosen optimiser
            optimizer.step()

            # accumulate the training loss
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

        #Compute training accuracy, train loss
        train_acc = 100. * correct / total
        train_loss = train_loss/len(train_loader)

        #Compute test accuracy, test loss
        test_acc, test_loss = val_model(model, device, test_loader, criterion)

        # Store all the accuraries and loss in list for storing in CSV
        test_accs.append(test_acc)
        train_accs.append(train_acc)
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        epochs_list.append(epoch)

        # ---- Log to W&B ----
        wandb.log({
            "epoch": epoch+1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "test_loss": test_loss,
            "test_accuracy": test_acc,
            "learning_rate": optimizer.param_groups[0]['lr'],
            "batch_size": train_loader.batch_size
        })

        # Print the results
        print(f"Epoch {epoch} - Train_Loss: {train_loss:.4f} , Train_acc: {train_acc}, Test_acc : {test_acc}")

    # Load into CSV
    df = pd.DataFrame({
        "epoch": epochs_list,
        "train_accuracy": train_accs,
        "test_accuracy": test_accs,
        "train_loss": train_losses,
        "test_loss": test_losses
    })

    df.to_csv("training_data/" + file_name, index=False)

    return test_accs[-1]