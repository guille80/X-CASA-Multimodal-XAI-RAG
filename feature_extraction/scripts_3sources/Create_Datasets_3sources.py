# Cargar librerías
# import numpy as np
# import pandas as pd
# import os
# from torch.utils.data import DataLoader, Dataset, Subset, ConcatDataset, random_split
# from torchvision import transforms, models
# from PIL import Image
# import re  # Regular expression
# from torchvision.utils import save_image
# from tqdm import tqdm
# import torch
import os

# import re  # Regular expression
import numpy as np

# import pandas as pd
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset, random_split
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm

# =============================================================================
# Adaptado de Create_Datasets.py (repo original del TFM) para ejecutarse en
# tfg-server sin el dataset SCIAN-MorphoSpermGS (requiere petición manual al
# laboratorio SCIAN, Universidad de Chile -- no descargable públicamente).
# Composición del dataset combinado: HuSHeM + SMIDS + MHSMA (3 de 4 fuentes
# originales). Ver docs/RESEARCH_PLAN.md del repo CASA-Multimodal-XAI-RAG.
# =============================================================================


# Datasets Classes
# MHSMA
class MHSMA_Dataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        image = Image.fromarray(image)  # Convertir array NumPy a imagen PIL
        if self.transform:
            image = self.transform(image)
        label = self.labels[idx]
        return image, label


# SMIDS, HUSHEM
class CustomDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx])
        if self.transform:
            image = self.transform(image)
        label = self.labels[idx]
        return image, label


# Funciones
def load_image_dataset(root_dir, class_map, transform):
    """Cargar un dataset de imágenes en una estructura de directorios específica.
    Funciona para datasets como HUSHEM y SMIDS que tienen una estructura de carpetas por clase.
    Devuelve un Dataset de PyTorch con las imágenes y etiquetas cargadas."""

    image_paths = []
    labels = []

    for class_name in os.listdir(root_dir):
        if class_name in class_map:  # Solo procesar clases que están en class_map
            class_dir = os.path.join(root_dir, class_name)
            if os.path.isdir(class_dir):
                for file_name in os.listdir(class_dir):
                    if file_name.endswith((".bmp", ".tif", ".BMP")):
                        image_paths.append(os.path.join(class_dir, file_name))
                        labels.append(class_map[class_name])

    dataset = CustomDataset(image_paths, labels, transform)
    return dataset


def count_files_by_class(dataset):
    """Contar el número de archivos en cada clase de un dataset de PyTorch."""
    class_counts = {}
    for _, label in dataset:
        label = int(label)
        if label in class_counts:
            class_counts[label] += 1
        else:
            class_counts[label] = 1
    return class_counts


# MSHMA files are in numpy format
def load_mhsma(data_dir, img_size):
    x_train = np.load(os.path.join(data_dir, f"x_{img_size}_train.npy"))
    x_val = np.load(os.path.join(data_dir, f"x_{img_size}_valid.npy"))
    x_test = np.load(os.path.join(data_dir, f"x_{img_size}_test.npy"))

    y_acrosome_train = np.load(os.path.join(data_dir, "y_acrosome_train.npy"))
    y_head_train = np.load(os.path.join(data_dir, "y_head_train.npy"))
    y_vacuole_train = np.load(os.path.join(data_dir, "y_vacuole_train.npy"))

    y_acrosome_val = np.load(os.path.join(data_dir, "y_acrosome_valid.npy"))
    y_head_val = np.load(os.path.join(data_dir, "y_head_valid.npy"))
    y_vacuole_val = np.load(os.path.join(data_dir, "y_vacuole_valid.npy"))

    y_acrosome_test = np.load(os.path.join(data_dir, "y_acrosome_test.npy"))
    y_head_test = np.load(os.path.join(data_dir, "y_head_test.npy"))
    y_vacuole_test = np.load(os.path.join(data_dir, "y_vacuole_test.npy"))

    # Reetiquetar los datos. Clase normal (0): todos sus partes tienen que ser normales (0)
    y_train = np.where(
        (y_acrosome_train == 0) & (y_head_train == 0) & (y_vacuole_train == 0), 0, 1
    )
    y_val = np.where(
        (y_acrosome_val == 0) & (y_head_val == 0) & (y_vacuole_val == 0), 0, 1
    )
    y_test = np.where(
        (y_acrosome_test == 0) & (y_head_test == 0) & (y_vacuole_test == 0), 0, 1
    )

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


# VARIABLES DE CONFIGURACIÓN
data_dir = os.path.expanduser("~/casa-tfm-training/data")
output_dir = os.path.expanduser("~/casa-tfm-training/data/datasets_final")

img_resize = 224

transform_to_rgb = transforms.Compose(
    [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_resize, img_resize)),
        transforms.ToTensor(),
    ]
)

transform_rgb = transforms.Compose(
    [transforms.Resize((img_resize, img_resize)), transforms.ToTensor()]
)

# HUSHEM
class_map_hushem = {
    "02_Tapered": 1,
    "04_Amorphous": 1,
    "01_Normal": 0,
    "03_Pyriform": 1,
}
dataset_hushem = load_image_dataset(
    os.path.join(data_dir, "HuSHem"), class_map_hushem, transform_rgb
)

# SMIDS dataset
class_map_smids = {"Abnormal_Sperm": 1, "Normal_Sperm": 0}
dataset_smids = load_image_dataset(
    os.path.join(data_dir, "SMIDS/SMIDS"), class_map_smids, transform_rgb
)

# MHSMA
(
    (x_train_mhsma, y_train_mhsma),
    (x_val_mhsma, y_val_mhsma),
    (x_test_mhsma, y_test_mhsma),
) = load_mhsma(os.path.join(data_dir, "mhsma-dataset/mhsma"), 128)

combined_mhsma_images = np.concatenate(
    [x_train_mhsma, x_val_mhsma, x_test_mhsma], axis=0
)
combined_mhsma_labels = np.concatenate(
    [y_train_mhsma, y_val_mhsma, y_test_mhsma], axis=0
)
combined_mhsma_dataset = MHSMA_Dataset(
    combined_mhsma_images, combined_mhsma_labels, transform=transform_to_rgb
)

# VALIDACIÓN DE LA CARGA
print("HUSHEM:", count_files_by_class(dataset_hushem))
print("SMIDS:", count_files_by_class(dataset_smids))
print("MHSMA Combined:", count_files_by_class(combined_mhsma_dataset))
print("(SCIAN omitido: no disponible sin petición manual al laboratorio SCIAN)")


def split_dataset(dataset, test_split=0.2, seed=42):
    """Dividir un dataset en conjuntos de entrenamiento y prueba, con semilla
    fija para reproducibilidad (el script original del TFM no fijaba semilla aquí)."""
    test_size = int(len(dataset) * test_split)
    train_size = len(dataset) - test_size
    generator = torch.Generator().manual_seed(seed)
    train_dataset, test_dataset = random_split(
        dataset, [train_size, test_size], generator=generator
    )
    return train_dataset, test_dataset


train_hushem, test_hushem = split_dataset(dataset_hushem, test_split=0.2)
train_smids, test_smids = split_dataset(dataset_smids, test_split=0.2)
train_mhsma, test_mhsma = split_dataset(combined_mhsma_dataset, test_split=0.2)

train_dataset = ConcatDataset([train_hushem, train_smids, train_mhsma])
test_dataset = ConcatDataset([test_hushem, test_smids, test_mhsma])

print(f"\nTrain total: {len(train_dataset)} | Test total: {len(test_dataset)}")


def save_dataset_to_disk(dataset, output_dir):
    """Guarda un dataset de PyTorch en carpetas separadas por clase."""
    os.makedirs(output_dir, exist_ok=True)
    for class_idx in range(2):
        os.makedirs(os.path.join(output_dir, str(class_idx)), exist_ok=True)

    for i in tqdm(range(len(dataset))):
        img, label = dataset[i]
        label = int(label)
        img_path = os.path.join(output_dir, str(label), f"img_{i:05d}.png")
        save_image(img, img_path)


save_dataset_to_disk(train_dataset, os.path.join(output_dir, "train"))
save_dataset_to_disk(test_dataset, os.path.join(output_dir, "test"))

print("\nOK: datasets combinados guardados en", output_dir)
