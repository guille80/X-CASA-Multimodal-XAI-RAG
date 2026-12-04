# import os, pickle, argparse, csv
# import numpy as np
# import torch
# import torch.nn as nn
# from torchvision.datasets import ImageFolder
# from torch.utils.data import DataLoader
# from sklearn.metrics import (f1_score, precision_score, recall_score,
#                              confusion_matrix, roc_auc_score)

# from Architectures import transform_on_load, SimpleCNN, set_binary_head
# from Train_Models_server import models_dict

import argparse
import csv
import os
import pickle
from typing import Literal

import numpy as np
import torch
from Architectures import set_binary_head, transform_on_load
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from Train_Models_server import models_dict

# Configuración del dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pick_best_fold_by_val_acc(model_name, results_dir, k):
    best_mean, best_fold = -1.0, None
    for fold in range(1, k + 1):
        hist = os.path.join(
            results_dir,
            f"Fold_{fold}",
            model_name,
            f"{model_name}_fold{fold}_history.pkl",
        )
        if not os.path.exists(hist):
            continue
        with open(hist, "rb") as f:
            history = pickle.load(f)
        val_acc = history.get("val_acc", [])
        if len(val_acc) == 0:
            continue
        mean_val = float(np.mean(val_acc))
        if mean_val > best_mean:
            best_mean, best_fold = mean_val, fold
    return best_fold, best_mean


@torch.no_grad()  # Evaluación sin cálculo de gradientes
def evaluate_on_test(
    model,
    loader,
    average: Literal["binary", "micro", "macro", "weighted", "samples"] = "weighted",
    pos_label=1,
    return_raw=False,
):
    """Si return_raw=True, además de las métricas agregadas se devuelven las
    predicciones por muestra (ys, yhat, yprob) en el mismo orden para todos los
    modelos (el DataLoader usa shuffle=False), lo que permite después aplicar
    tests estadísticos pareados entre modelos (McNemar, DeLong) en vez de
    comparar accuracies como si fuesen muestras independientes. Ver
    Statistical_Analysis.py."""
    model.eval().to(device)
    total, correct, loss_sum = 0, 0, 0.0
    crit = nn.CrossEntropyLoss()
    ys, yhat, yprob = [], [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device).long()
        logits = model(x)
        loss = crit(logits, y)
        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(1)

        loss_sum += loss.item() * x.size(0)
        correct += (pred == y).sum().item()
        total += x.size(0)

        # Cambiar a CPU y convertir a listas para métricas
        ys.extend(y.cpu().numpy().tolist())  # True labels
        yhat.extend(pred.cpu().numpy().tolist())  # Predicted labels
        yprob.extend(probs.cpu().numpy().tolist())  # Predicted probabilities

    acc = correct / total
    f1 = f1_score(ys, yhat, average=average, zero_division=0)
    prec = precision_score(ys, yhat, average=average, zero_division=0)
    rec = recall_score(ys, yhat, average=average, zero_division=0)
    cm = confusion_matrix(ys, yhat).tolist()

    auc = None
    arr = np.array(yprob)
    if len(set(ys)) == 2 and arr.ndim == 2 and arr.shape[1] == 2:
        try:
            auc = roc_auc_score(ys, arr[:, pos_label])
        # except Exception:
        except (ValueError, TypeError):
            auc = None

    metrics = {
        "loss": float(loss_sum / total),
        "accuracy": float(acc),
        "f1_score": float(f1),
        "precision": float(prec),
        "recall": float(rec),
        "roc_auc": None if auc is None else float(auc),
        "confusion_matrix": cm,
    }
    if return_raw:
        metrics["raw"] = {"y_true": ys, "y_pred": yhat, "y_prob": yprob}
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_dir", type=str, required=True)
    ap.add_argument("--results_dir", type=str, required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument(
        "--average",
        type=str,
        default="weighted",
        choices=["weighted", "macro", "micro"],
    )
    ap.add_argument("--pos_label", type=int, default=1)
    ap.add_argument("--outfile", type=str, default="test_results.pkl")
    ap.add_argument("--outcsv", type=str, default="test_results.csv")
    ap.add_argument(
        "--save_raw_predictions",
        action="store_true",
        help="Guarda además y_true/y_pred/y_prob por muestra y modelo "
        "(mismo orden de test, shuffle=False) en <results_dir>/test_raw_predictions.pkl, "
        "necesario para tests estadísticos pareados entre modelos.",
    )
    args = ap.parse_args()

    ds_test = ImageFolder(root=args.test_dir, transform=transform_on_load)
    loader = DataLoader(
        ds_test,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    print(f"Clases test: {ds_test.classes}")

    out = {}
    raw_predictions = {}
    # for name in models_dict.keys():
    for name in models_dict:
        best_fold, best_mean = pick_best_fold_by_val_acc(name, args.results_dir, args.k)
        if best_fold is None:
            print(f"[{name}] sin folds válidos. Omito.")
            continue

        ckpt = os.path.join(
            args.results_dir, f"Fold_{best_fold}", name, f"{name}_fold{best_fold}.pth"
        )
        if not os.path.exists(ckpt):
            print(f"[{name}] checkpoint no encontrado: {ckpt}")
            continue

        print(f"\n>>> {name}: Fold {best_fold} (mean val acc = {best_mean:.4f})")
        model = set_binary_head(models_dict[name]["model_fn"]()).to(
            device
        )  # reconstruye arquitectura + cabeza binaria
        state = torch.load(ckpt, map_location="cpu")  # carga pesos del mejor fold
        model.load_state_dict(state)

        metrics = evaluate_on_test(
            model,
            loader,
            average=args.average,
            pos_label=args.pos_label,
            return_raw=args.save_raw_predictions,
        )
        print(
            f"[{name}] Test -> Acc={metrics['accuracy']:.4f}  F1={metrics['f1_score']:.4f}  "
            f"P={metrics['precision']:.4f}  R={metrics['recall']:.4f}  "
            f"AUC={metrics['roc_auc'] if metrics['roc_auc'] is not None else 'NA'}"
        )

        raw = metrics.pop("raw", None)
        if raw is not None:
            raw_predictions[name] = raw

        out[name] = {
            "best_fold": int(best_fold),
            "best_mean_val_acc": float(best_mean),
            "test_metrics": metrics,
        }

    # Guardar resultados
    pkl_path = os.path.join(args.results_dir, args.outfile)
    with open(pkl_path, "wb") as f:
        pickle.dump(out, f)
    print(f"\nPickle: {pkl_path}")

    csv_path = os.path.join(args.results_dir, args.outcsv)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "best_fold",
                "best_mean_val_acc",
                "loss",
                "accuracy",
                "f1_score",
                "precision",
                "recall",
                "roc_auc",
                "cm_00",
                "cm_01",
                "cm_10",
                "cm_11",
            ]
        )
        for name, obj in out.items():
            m = obj["test_metrics"]
            cm = m["confusion_matrix"]
            # Llenar valores de la matriz de confusión según disponibilidad
            # Puede petar si no hay exactamente dos clases en test
            c00 = cm[0][0] if cm else ""
            c01 = cm[0][1] if cm else ""
            c10 = cm[1][0] if len(cm) > 1 else ""
            c11 = cm[1][1] if len(cm) > 1 else ""
            w.writerow(
                [
                    name,
                    obj["best_fold"],
                    obj["best_mean_val_acc"],
                    m["loss"],
                    m["accuracy"],
                    m["f1_score"],
                    m["precision"],
                    m["recall"],
                    "" if m["roc_auc"] is None else m["roc_auc"],
                    c00,
                    c01,
                    c10,
                    c11,
                ]
            )
    print(f"CSV: {csv_path}")

    if args.save_raw_predictions and raw_predictions:
        raw_path = os.path.join(args.results_dir, "test_raw_predictions.pkl")
        # Sanity check: mismo y_true para todos los modelos (mismo test set, mismo orden)
        y_true_ref = next(iter(raw_predictions.values()))["y_true"]
        for name, r in raw_predictions.items():
            assert r["y_true"] == y_true_ref, (
                f"[{name}] y_true no coincide con el resto de modelos: "
                "¿se ha usado un test_dir o loader distinto? Los tests pareados "
                "(McNemar/DeLong) requieren que todas las predicciones se hayan "
                "hecho sobre las mismas muestras en el mismo orden."
            )
        with open(raw_path, "wb") as f:
            pickle.dump(raw_predictions, f)
        print(f"Raw predictions (para tests estadísticos pareados): {raw_path}")


if __name__ == "__main__":
    main()
