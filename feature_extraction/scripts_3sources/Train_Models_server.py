# from torchvision.datasets import ImageFolder
# from torch.utils.data import DataLoader
# import torch
# import torch.nn as nn  # BUG FIX: el Train_Models.py original del repo nunca importa esto,
#                         # pero usa nn.CrossEntropyLoss/nn.Sequential/nn.Linear/... dentro de
#                         # kfold_training -> NameError si se ejecuta tal cual.
# import time
# import copy
# import os
# import pickle
# import numpy as np
# import torch.optim as optim
# from torch.utils.data import Subset
# from sklearn.model_selection import KFold
# from torchvision import models

# from Architectures import transform_on_load, SimpleCNN, initialize_model_transfer_learning, initialize_model_finetune_complete, initialize_model_finetune_partial
import copy
import os
import pickle

# pero usa nn.CrossEntropyLoss/nn.Sequential/nn.Linear/... dentro de
# kfold_training -> NameError si se ejecuta tal cual.
import time

import numpy as np
import torch
from Architectures import (
    SimpleCNN,
    initialize_model_finetune_complete,
    initialize_model_finetune_partial,
    initialize_model_transfer_learning,
    transform_on_load,
)
from sklearn.model_selection import KFold
from torch import (
    nn,  # BUG FIX: el Train_Models.py original del repo nunca importa esto,
    optim,
)
from torch.utils.data import DataLoader, Subset
from torchvision import models
from torchvision.datasets import ImageFolder

# Configuración del dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

DATA_ROOT = os.path.expanduser("~/casa-tfm-training/data/datasets_final/train")
RESULTS_DIR = os.path.expanduser("~/casa-tfm-training/results")

train_dataset = ImageFolder(root=DATA_ROOT, transform=transform_on_load)
print(f"Train dataset: {len(train_dataset)} imagenes, clases: {train_dataset.classes}")


# Función para entrenar el modelo
def train_model(model, dataloaders, criterion, optimizer, patience, num_epochs=25):
    start_time = time.time()

    train_acc_history, val_acc_history = [], []
    train_loss_history, val_loss_history = [], []
    best_val_loss = float("inf")
    epochs_no_improve = 0
    min_epochs = max(1, num_epochs // 4)
    best_model_wts = copy.deepcopy(model.state_dict())

    for epoch in range(num_epochs):
        print(f"Epoch {epoch}/{num_epochs - 1}\n" + "-" * 10)

        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device).long()
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    preds = outputs.argmax(1)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                running_loss += loss.item() * inputs.size(0)
                running_corrects += (preds == labels).sum().item()

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects / len(dataloaders[phase].dataset)
            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            if phase == "train":
                train_acc_history.append(epoch_acc)
                train_loss_history.append(epoch_loss)
            else:
                val_acc_history.append(epoch_acc)
                val_loss_history.append(epoch_loss)
                if epoch_loss < best_val_loss:
                    best_val_loss = epoch_loss
                    epochs_no_improve = 0
                    best_model_wts = copy.deepcopy(model.state_dict())
                else:
                    epochs_no_improve += 1
        print()

        if epoch >= min_epochs and epochs_no_improve >= patience:
            print(f"Early stopping triggered after {epoch + 1} epochs.")
            break

    elapsed_time = time.time() - start_time
    print(f"Tiempo total de entrenamiento: {elapsed_time:.2f} segundos")

    model.load_state_dict(best_model_wts)
    return (
        model,
        train_acc_history,
        val_acc_history,
        train_loss_history,
        val_loss_history,
        elapsed_time,
    )


def kfold_training(
    models_dict,
    train_dataset,
    num_epochs=25,
    k=5,
    results_dir="Resultados/Modelos",
    filename_output="overall_results_train.pkl",
    patience=25,
):
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    kfold = KFold(n_splits=k, shuffle=True, random_state=42)

    criterion = nn.CrossEntropyLoss()

    # results = {name: {'histories': [], 'mean_accuracies': [], 'times': []} for name in models_dict.keys()}
    results = {
        name: {"histories": [], "mean_accuracies": [], "times": []}
        for name in models_dict
    }

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_dataset)):
        print(f"Fold {fold+1}/{k}")

        fold_dir = os.path.join(results_dir, f"Fold_{fold+1}")
        if not os.path.exists(fold_dir):
            os.makedirs(fold_dir)

        # train_subset = Subset(train_dataset, train_idx)
        # val_subset = Subset(train_dataset, val_idx)
        train_subset = Subset(train_dataset, train_idx.tolist())
        val_subset = Subset(train_dataset, val_idx.tolist())

        dataloaders = {
            "train": DataLoader(
                train_subset,
                batch_size=32,
                shuffle=True,
                num_workers=4,
                pin_memory=True,
                drop_last=True,
            ),
            "val": DataLoader(
                val_subset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True
            ),
        }

        for name, model_info in models_dict.items():
            print(f"Training model: {name} on Fold {fold+1}")
            try:
                model = model_info["model_fn"]()

                if isinstance(model, models.ResNet):
                    model.fc = nn.Sequential(  # type: ignore[index, assignment]
                        nn.Linear(model.fc.in_features, 512),
                        nn.ReLU(),
                        nn.Dropout(0.4),
                        nn.Linear(512, 2),
                    )
                elif isinstance(model, models.VGG):
                    model.classifier[-1] = nn.Linear(
                        model.classifier[-1].in_features, 2  # type: ignore[index, assignment]
                    )
                elif isinstance(model, SimpleCNN):
                    pass
                else:
                    # raise ValueError(f"Model type {type(model)} not supported.")
                    raise TypeError(f"Model type {type(model)} not supported.")

                model = model.to(device)
                lr = model_info.get("lr", 1e-3)
                optimizer = optim.Adam(
                    filter(lambda p: p.requires_grad, model.parameters()), lr=lr
                )

                (
                    trained_model,
                    train_acc,
                    val_acc,
                    train_loss,
                    val_loss,
                    elapsed_time,
                ) = train_model(
                    model,
                    dataloaders,
                    criterion,
                    optimizer,
                    patience,
                    num_epochs=num_epochs,
                )

                results[name]["histories"].append(
                    {
                        "train_acc": train_acc,
                        "val_acc": val_acc,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                    }
                )
                mean_val_acc = float(np.mean(val_acc))
                results[name]["mean_accuracies"].append(mean_val_acc)
                results[name]["times"].append(elapsed_time)

                model_dir = os.path.join(fold_dir, name)
                if not os.path.exists(model_dir):
                    os.makedirs(model_dir)

                model_path = os.path.join(model_dir, f"{name}_fold{fold+1}.pth")
                torch.save(trained_model.state_dict(), model_path)

                history_path = os.path.join(
                    model_dir, f"{name}_fold{fold+1}_history.pkl"
                )
                with open(history_path, "wb") as f:
                    pickle.dump(results[name]["histories"][-1], f)

                print(f"Model {name} trained and saved successfully for Fold {fold+1}")

            # except Exception as e:
            except (ValueError, RuntimeError, OSError, KeyError) as e:
                print(f"Error al entrenar el modelo {name}: {e}")
                continue

    for name, data in results.items():
        if data["mean_accuracies"]:
            avg_accuracy = np.mean(data["mean_accuracies"])
            avg_time = np.mean(data["times"])
            print(f"\nModel: {name}")
            print(
                f"Average of Mean Validation Accuracy over {k} folds: {avg_accuracy:.4f}"
            )
            print(f"Average Training Time over {k} folds: {avg_time/60:.2f} minutes")
        else:
            print(
                f"Model: {name} no pudo ser entrenado correctamente en ninguno de los folds."
            )

    overall_results_path = os.path.join(results_dir, filename_output)
    with open(overall_results_path, "wb") as f:
        pickle.dump(results, f)

    print(f"\nOverall results saved at {overall_results_path}")
    return results


models_dict = {
    "SimpleCNN": {"model_fn": lambda: SimpleCNN()},
    "ResNet34_transfer_learning": {
        "model_fn": lambda: initialize_model_transfer_learning(
            models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        ),
        "lr": 1e-3,
    },
    "ResNet34_finetune_complete": {
        "model_fn": lambda: initialize_model_finetune_complete(
            models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        ),
        "lr": 1e-5,
    },
    "ResNet34_finetune_partial": {
        "model_fn": lambda: initialize_model_finetune_partial(
            models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        ),
        "lr": 1e-4,
    },
    "VGG19_transfer_learning": {
        "model_fn": lambda: initialize_model_transfer_learning(
            models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        ),
        "lr": 1e-5,
    },
    "VGG19_finetune_complete": {
        "model_fn": lambda: initialize_model_finetune_complete(
            models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        ),
        "lr": 1e-6,
    },
    "VGG19_finetune_partial": {
        "model_fn": lambda: initialize_model_finetune_partial(
            models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        ),
        "lr": 1e-5,
    },
    "VGG16_transfer_learning": {
        "model_fn": lambda: initialize_model_transfer_learning(
            models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        ),
        "lr": 1e-5,
    },
    "VGG16_finetune_complete": {
        "model_fn": lambda: initialize_model_finetune_complete(
            models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        ),
        "lr": 1e-6,
    },
    "VGG16_finetune_partial": {
        "model_fn": lambda: initialize_model_finetune_partial(
            models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        ),
        "lr": 1e-5,
    },
}

if __name__ == "__main__":
    kfold_training(
        models_dict,
        train_dataset,
        num_epochs=100,
        k=3,
        patience=15,
        results_dir=RESULTS_DIR,
        filename_output="train_results.pkl",
    )
