# # Cargar librerías
# import numpy as np
# import pandas as pd
# import os
# from torch.utils.data import DataLoader, Dataset, Subset, ConcatDataset, random_split
# from torchvision import transforms, models
# from PIL import Image
# import re # Regular expression
# from torchvision.utils import save_image
# from tqdm import tqdm

# Cargar librerías
import os
import re  # Regular expression

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset, random_split
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm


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


# SCIAN
class SCIAN_Dataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.data = pd.read_csv(csv_file, sep="\t", header=None)  # Leer el archivo CSV
        self.img_dir = img_dir
        self.transform = transform

        # Extraer los IDs de las imágenes y las etiquetas del consenso
        self.image_ids = self.data.iloc[:, 0].values
        self.labels = self.data.iloc[
            :, 4
        ].values  # Columna 5 es el consenso (0-indexed)

        # Convertir etiquetas en clasificación binaria (Normal/Anormal)
        self.labels = np.where(
            self.labels == 0, 0, 1
        )  # Etiqueta 0 = Normal (0), resto Anormal (1)

        # Ajustar los nombres de los archivos para que coincidan con los archivos en la carpeta
        self.adjusted_image_ids = [
            self.adjust_image_name(img_id) for img_id in self.image_ids
        ]

    def adjust_image_name(self, img_id):
        # Los nombres de archivo en la carpeta tienen un formato específico

        # Reemplazar "/" por "-"
        adjusted_name = img_id.replace("/", "-")

        # Convertir "sample01" a "sample1" (remover ceros iniciales)
        adjusted_name = re.sub(r"sample0(\d)", r"sample\1", adjusted_name)

        # Convertir "Sperm_01" a "sperm1" de forma directa
        if "Sperm_" in adjusted_name:
            # Primero quitar el subrayado y luego eliminar los ceros iniciales
            adjusted_name = adjusted_name.replace("Sperm_", "sperm").replace(
                "sperm0", "sperm"
            )

        # Añadir el prefijo "ch00_" y la extensión ".tif"
        return f"ch00_{adjusted_name}.tif"

    def __len__(self):
        return len(self.adjusted_image_ids)

    def __getitem__(self, idx):
        original_name = self.image_ids[idx]
        adjusted_name = self.adjust_image_name(original_name)
        img_name = os.path.join(self.img_dir, adjusted_name)

        # Comprobar si el archivo existe
        if not os.path.exists(img_name):
            print(f"Archivo no encontrado: {img_name}")
            raise FileNotFoundError(f"Archivo no encontrado: {img_name}")

        image = Image.open(img_name)  # Cargar la imagen
        label = self.labels[idx]  # Obtener la etiqueta

        if self.transform:
            image = self.transform(image)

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
# data_dir = "/mnt/homeGPU/javgomez/data"  # Directorio de datos
data_dir = "./data/datasets"  # Directorio de datos
# data_dir = "/Users/javgo/Documents/Uni/MasterDatacom/TFM/Repo/data"

# Tamaño de las imágenes para los modelos
# ResNet: 224x224
# VGG: 224x224
img_resize = 224

# ## FUNCIONES DE TRANSFORMACIÓN
# De escala de grises a RGB
transform_to_rgb = transforms.Compose(
    [
        transforms.Grayscale(
            num_output_channels=3
        ),  # Convertir imágenes en escala de grises a RGB (3 canales)
        transforms.Resize((img_resize, img_resize)),
        transforms.ToTensor(),
    ]
)

# En caso de querer usar técnicas de aumento de datos. Añadir:
#   transforms.RandomHorizontalFlip(),
#   transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)

# Para usar imágenes originales en RGB. Resize
transform_rgb = transforms.Compose(
    [transforms.Resize((img_resize, img_resize)), transforms.ToTensor()]
)

# # CARGA DE DATOS
# Todos los datasets se han reetiquetado. Se mantiene la etiqueta de la clase "Normal" y todas las demás etiquetas se engloban en una clase común "Anormal". En este punto, el problema pasa a ser de clasificación binaria.
# - El valor 0 se asocia a la clase Normal
# - El valor 1 se asocia a la clase Anormal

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
    os.path.join(data_dir, "SMIDS"),
    class_map_smids,
    transform_rgb,
    # os.path.join(data_dir, "SMIDS/SMIDS"), class_map_smids, transform_rgb
)

# MHSMA
# Cargar datos numpy de MHSMA
(
    (x_train_mhsma, y_train_mhsma),
    (x_val_mhsma, y_val_mhsma),
    (x_test_mhsma, y_test_mhsma),
) = load_mhsma(os.path.join(data_dir, "mhsma-dataset/mhsma"), 128)

# Concatenar los conjuntos de train, val, y test de MHSMA
combined_mhsma_images = np.concatenate(
    [x_train_mhsma, x_val_mhsma, x_test_mhsma], axis=0
)
combined_mhsma_labels = np.concatenate(
    [y_train_mhsma, y_val_mhsma, y_test_mhsma], axis=0
)

# Crear el Dataset MHSMA combinado
combined_mhsma_dataset = MHSMA_Dataset(
    combined_mhsma_images, combined_mhsma_labels, transform=transform_to_rgb
)

# SCIAN No disponible por el momento. Se comenta la carga del dataset SCIAN para evitar errores de ejecución.

# ## SCIAN
# Se cargan las imágenes de partial agreement dataset y de complete agreement dataset
# csv_file_scian = os.path.join(
#     data_dir, "SCIAN-MorphoSpermGS/SCIAN-MorphoSpermGS/PA-expert-annotations.txt"
# )
# img_dir_scian = os.path.join(
#     data_dir, "SCIAN-MorphoSpermGS/SCIAN-MorphoSpermGS/Partial-Agreement-Images/"
# )

# SCIAN No disponible por el momento. Se comenta la carga del dataset SCIAN para evitar errores de ejecución.
# Crear el Dataset SCIAN
# dataset_scian = SCIAN_Dataset(
#     csv_file=csv_file_scian, img_dir=img_dir_scian, transform=transform_to_rgb
# )

# SCIAN No disponible por el momento. Se comenta la carga del dataset SCIAN para evitar errores de ejecución.
# Iterar sobre algunos elementos para verificar los nombres de archivo
# for i in range(5):  # Muestra los primeros 5 elementos
#     try:
#         dataset_scian[i]
#     except FileNotFoundError as e:
#         print(e)

# ## VALIDACIÓN DE LA CARGA
# ### Distribución de las etiquetas
# Contar archivos en cada etiqueta
print("HUSHEM:", count_files_by_class(dataset_hushem))
print("SMIDS:", count_files_by_class(dataset_smids))
print("MHSMA Combined:", count_files_by_class(combined_mhsma_dataset))
# print("SCIAN:", count_files_by_class(dataset_scian))


def split_dataset(dataset, test_split=0.2):
    """Dividir un dataset en conjuntos de entrenamiento, validación y prueba.
    Devuelve dos datasets: train_cv_dataset y test_dataset."""

    # Calcular el tamaño del conjunto de prueba
    test_size = int(len(dataset) * test_split)
    # Calcular el tamaño del conjunto de entrenamiento y validación
    train_size = len(dataset) - test_size
    # Dividir el dataset en train y test
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
    return train_dataset, test_dataset


# Dividir cada dataset en train/test
train_hushem, test_hushem = split_dataset(dataset_hushem, test_split=0.2)
train_smids, test_smids = split_dataset(dataset_smids, test_split=0.2)
train_mhsma, test_mhsma = split_dataset(combined_mhsma_dataset, test_split=0.2)
# train_scian, test_scian = split_dataset(dataset_scian, test_split=0.2)


# Concatenar los datasets de entrenamiento y prueba
# train_dataset = ConcatDataset([train_hushem, train_smids, train_mhsma, train_scian])
# test_dataset = ConcatDataset([test_hushem, test_smids, test_mhsma, test_scian])

# Concatenar los datasets de entrenamiento y prueba sin SCIAN
# Concatenar los datasets de entrenamiento y prueba
train_dataset = ConcatDataset([train_hushem, train_smids, train_mhsma])
test_dataset = ConcatDataset([test_hushem, test_smids, test_mhsma])


def save_dataset_to_disk(dataset, output_dir):
    """
    Guarda un dataset de PyTorch en carpetas separadas por clase.
    dataset: instancia de torch.utils.data.Dataset (o Subset)
    output_dir: ruta donde guardar las imágenes
    """
    os.makedirs(output_dir, exist_ok=True)
    for class_idx in range(2):  # Asumimos clases 0 (normal) y 1 (anormal)
        os.makedirs(os.path.join(output_dir, str(class_idx)), exist_ok=True)

    for i in tqdm(range(len(dataset))):
        img, label = dataset[i]
        label = int(label)
        img_path = os.path.join(output_dir, str(label), f"img_{i:05d}.png")
        save_image(img, img_path)


# save_dataset_to_disk(train_dataset, "/mnt/homeGPU/javgomez/data/datasets_final/train")
# save_dataset_to_disk(test_dataset, "/mnt/homeGPU/javgomez/data/datasets_final/test")
# save_dataset_to_disk(train_dataset, "./data/datasets/datasets_final/train")
# save_dataset_to_disk(test_dataset, "./data/datasets/datasets_final/test")

save_dataset_to_disk(test_dataset, os.path.join(data_dir, "datasets_final/test"))
save_dataset_to_disk(train_dataset, os.path.join(data_dir, "datasets_final/train"))
