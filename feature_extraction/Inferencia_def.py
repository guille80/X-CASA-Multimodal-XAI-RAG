# %%
# import os
# import torch
# from PIL import Image
# from torchvision import transforms
# from torchvision import models
# from collections import defaultdict, Counter
# import torch
# import pandas as pd
# import pickle
# import torch.nn.functional as F
# import torch.nn as nn
import os
import pickle
from collections import defaultdict
from typing import cast

# import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision import models, transforms

# %%

# Usar GPU si está disponible, de lo contrario, usar CPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Definir transformaciones (las mismas que usaste durante el entrenamiento)
preprocess = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

# device


# %%
def yolo_to_bbox(yolo_box, image_width, image_height):
    """Convierte una caja en formato YOLO a formato de esquina superior izquierda y esquina inferior derecha"""
    x_center, y_center, width, height = yolo_box
    x_center *= image_width
    y_center *= image_height
    width *= image_width
    height *= image_height
    x_min = int(x_center - width / 2)
    y_min = int(y_center - height / 2)
    x_max = int(x_center + width / 2)
    y_max = int(y_center + height / 2)
    return [x_min, y_min, x_max, y_max]


def predict_with_bbox(model, image_path, bbox):
    """Realiza una predicción utilizando un modelo y una caja delimitadora.
    Recibe el modelo, la ruta de la imagen y la caja delimitadora.
    Devuelve la clase predicha y la confianza."""
    image = Image.open(image_path).convert(
        "RGB"
    )  # Convertir a RGB si la imagen está en escala de grises
    x_min, y_min, x_max, y_max = bbox  # Obtener las coordenadas de la caja delimitadora
    subimage = image.crop((x_min, y_min, x_max, y_max))  # Recortar la imagen
    # input_tensor = preprocess(subimage)  # Aplicar transformaciones
    input_tensor = cast(torch.Tensor, preprocess(subimage))
    input_batch = input_tensor.unsqueeze(0).to(device)
    with torch.no_grad():  # Deshabilitar el cálculo de gradientes (evaluación)
        output = model(input_batch)
    _, predicted_class = torch.max(output, 1)  # Obtener la clase predicha
    confidence = torch.softmax(output, dim=1)[
        0, predicted_class
    ].item()  # Obtener la confianza
    return predicted_class.item(), confidence


# %%
# Definir la arquitectura de la red SimpleCNN (Igual a la usada en el entrenamiento)
class SimpleCNN(nn.Module):
    def __init__(self):
        # super(SimpleCNN, self).__init__()
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=4, padding=1)
        self.conv2 = nn.Conv2d(
            in_channels=32, out_channels=64, kernel_size=2, padding=1
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 56 * 56, 576)  # Ajustado para imágenes 224x224
        self.fc2 = nn.Linear(576, 1024)
        self.fc3 = nn.Linear(1024, 256)
        self.fc4 = nn.Linear(256, 2)  # Output para clasificación binaria

        self.dropout = nn.Dropout(0.4)
        self.batch_norm1 = nn.BatchNorm2d(32)
        self.batch_norm2 = nn.BatchNorm2d(64)
        self.batch_norm3 = nn.BatchNorm1d(576)
        self.batch_norm4 = nn.BatchNorm1d(1024)
        self.batch_norm5 = nn.BatchNorm1d(256)

    def forward(self, x):
        x = self.pool(F.relu(self.batch_norm1(self.conv1(x))))
        x = self.pool(F.relu(self.batch_norm2(self.conv2(x))))
        x = self.flatten(x)
        x = F.relu(self.batch_norm3(self.fc1(x)))
        x = F.relu(self.batch_norm4(self.fc2(x)))
        x = self.dropout(x)  # Aplicar Dropout después de fc2
        x = F.relu(self.batch_norm5(self.fc3(x)))
        x = self.dropout(x)  # Aplicar Dropout después de fc3
        x = self.fc4(x)
        return x


# %%
# Cargar la versión con mejores resultados de los modelos entrenados
tfm_dir = "/mnt/homeGPU/javgomez/TFM_Computer-assisted-sperm-analysis-CASA/"

# Cargar SimpleCNN
SimpleCNN_model = SimpleCNN()
state_dict_simplecnn = torch.load(
    os.path.join(tfm_dir, "Resultados7/Modelos/Fold_1/SimpleCNN/SimpleCNN_fold1.pth"),
    map_location=device,
)
SimpleCNN_model.load_state_dict(state_dict_simplecnn)
SimpleCNN_model.to(device)
SimpleCNN_model.eval()

# Modelo VGG19_finetune_partial
# ------------------------------
VGG19_finetune_partial = models.vgg19(weights=None)
VGG19_finetune_partial.classifier[-1] = torch.nn.Linear(
    VGG19_finetune_partial.classifier[-1].in_features, 2  # type: ignore[index, assignment]
)

# Resultados7/Fold1/VGG19_finetune_partial
state_dict_vgg19 = torch.load(
    os.path.join(
        tfm_dir,
        "Resultados7/Modelos/Fold_1/VGG19_finetune_partial/VGG19_finetune_partial_fold1.pth",
    ),
    weights_only=True,
    map_location=device,
)
VGG19_finetune_partial.load_state_dict(state_dict_vgg19)
VGG19_finetune_partial.to(device)
VGG19_finetune_partial.eval()

# Modelo VGG19_finetune_complete
# ------------------------------
VGG19_finetune_complete = models.vgg19(weights=None)
VGG19_finetune_complete.classifier[-1] = torch.nn.Linear(
    VGG19_finetune_complete.classifier[-1].in_features, 2  # type: ignore[index, assignment]
)
# Resultados7/Fold1/VGG19_finetune_partial
state_dict_vgg19_complete = torch.load(
    os.path.join(
        tfm_dir,
        "Resultados7/Modelos/Fold_1/VGG19_finetune_complete/VGG19_finetune_complete_fold1.pth",
    ),
    weights_only=True,
    map_location=device,
)
VGG19_finetune_complete.load_state_dict(state_dict_vgg19_complete)
VGG19_finetune_complete.to(device)
VGG19_finetune_complete.eval()

# Modelo VGG19_transfer_learning
# ------------------------------
VGG19_transfer_learning = models.vgg19(weights=None)
VGG19_transfer_learning.classifier[-1] = torch.nn.Linear(
    VGG19_transfer_learning.classifier[-1].in_features, 2  # type: ignore[index, assignment]
)
# Resultados7/Fold1/VGG19_finetune_partial
state_dict_vgg19_tl = torch.load(
    os.path.join(
        tfm_dir,
        "Resultados7/Modelos/Fold_1/VGG19_transfer_learning/VGG19_transfer_learning_fold1.pth",
    ),
    weights_only=True,
    map_location=device,
)
VGG19_transfer_learning.load_state_dict(state_dict_vgg19_tl)
VGG19_transfer_learning.to(device)
VGG19_transfer_learning.eval()


# Modelo VGG16_finetune_complete
# ------------------------------
VGG16_finetune_complete = models.vgg16(weights=None)
VGG16_finetune_complete.classifier[-1] = torch.nn.Linear(
    VGG16_finetune_complete.classifier[-1].in_features, 2  # type: ignore[index, assignment]
)
# Resultados7/Fold1/VGG16_finetune_complete
state_dict_vgg16 = torch.load(
    os.path.join(
        tfm_dir,
        "Resultados7/Modelos/Fold_1/VGG16_finetune_complete/VGG16_finetune_complete_fold1.pth",
    ),
    weights_only=True,
    map_location=device,
)
VGG16_finetune_complete.load_state_dict(state_dict_vgg16)
VGG16_finetune_complete.to(device)
VGG16_finetune_complete.eval()

# Modelo VGG16_finetune_partial
# ------------------------------
VGG16_finetune_partial = models.vgg16(weights=None)
VGG16_finetune_partial.classifier[-1] = torch.nn.Linear(
    VGG16_finetune_partial.classifier[-1].in_features, 2  # type: ignore[index, assignment]
)
state_dict_vgg16_ftp = torch.load(
    os.path.join(
        tfm_dir,
        "Resultados7/Modelos/Fold_1/VGG16_finetune_partial/VGG16_finetune_partial_fold1.pth",
    ),
    weights_only=True,
    map_location=device,
)
VGG16_finetune_partial.load_state_dict(state_dict_vgg16_ftp)
VGG16_finetune_partial.to(device)
VGG16_finetune_partial.eval()

# Modelo VGG16_transfer_learning
# ------------------------------
VGG16_transfer_learning = models.vgg16(weights=None)
VGG16_transfer_learning.classifier[-1] = torch.nn.Linear(
    VGG16_transfer_learning.classifier[-1].in_features, 2  # type: ignore[index, assignment]
)
state_dict_vgg16_tl = torch.load(
    os.path.join(
        tfm_dir,
        "Resultados7/Modelos/Fold_1/VGG16_transfer_learning/VGG16_transfer_learning_fold1.pth",
    ),
    weights_only=True,
    map_location=device,
)
VGG16_transfer_learning.load_state_dict(state_dict_vgg16_tl)
VGG16_transfer_learning.to(device)
VGG16_transfer_learning.eval()

# Modelo ResNet_finetune_partial
# ------------------------------
Resnet34_finetune_partial = models.resnet34(weights=None)
# Resnet34_finetune_partial.fc = torch.nn.Sequential(
#     torch.nn.Linear(Resnet34_finetune_partial.fc.in_features, 512),
#     torch.nn.ReLU(),
#     torch.nn.Dropout(0.4),  # Capa de Dropout añadida
#     torch.nn.Linear(512, 2),  # Capa final para clasificación binaria
# )
fc = cast(
    nn.Sequential,
    nn.Sequential(
        nn.Linear(Resnet34_finetune_partial.fc.in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(512, 2),
    ),
)
Resnet34_finetune_partial.fc = fc  # type: ignore[index, assignment]
state_dict_resnet = torch.load(
    os.path.join(
        tfm_dir,
        "Resultados7/Modelos/Fold_2/ResNet34_finetune_partial/ResNet34_finetune_partial_fold2.pth",
    ),
    map_location=device,
)
Resnet34_finetune_partial.load_state_dict(state_dict_resnet)
Resnet34_finetune_partial.to(device)
Resnet34_finetune_partial.eval()

# Modelo ResNet_finetune_complete
# ------------------------------
ResNet34_finetune_complete = models.resnet34(weights=None)
ResNet34_finetune_complete.fc = torch.nn.Sequential(  # type: ignore[index, assignment]
    torch.nn.Linear(ResNet34_finetune_complete.fc.in_features, 512),
    torch.nn.ReLU(),
    torch.nn.Dropout(0.4),  # Capa de Dropout añadida
    torch.nn.Linear(512, 2),  # Capa final para clasificación binaria
)
state_dict_resnet_ftc = torch.load(
    os.path.join(
        tfm_dir,
        "Resultados7/Modelos/Fold_1/ResNet34_finetune_complete/ResNet34_finetune_complete_fold1.pth",
    ),
    map_location=device,
)
ResNet34_finetune_complete.load_state_dict(state_dict_resnet_ftc)
ResNet34_finetune_complete.to(device)
ResNet34_finetune_complete.eval()

# Modelo ResNet34_transfer_learning
# ------------------------------
ResNet34_transfer_learning = models.resnet34(weights=None)
ResNet34_transfer_learning.fc = torch.nn.Sequential(  # type: ignore[index, assignment]
    torch.nn.Linear(ResNet34_transfer_learning.fc.in_features, 512),
    torch.nn.ReLU(),
    torch.nn.Dropout(0.4),  # Capa de Dropout añadida
    torch.nn.Linear(512, 2),  # Capa final para clasificación binaria
)
state_dict_resnet_tl = torch.load(
    os.path.join(
        tfm_dir,
        "Resultados7/Modelos/Fold_1/ResNet34_transfer_learning/ResNet34_transfer_learning_fold1.pth",
    ),
    map_location=device,
)
ResNet34_transfer_learning.load_state_dict(state_dict_resnet_tl)
ResNet34_transfer_learning.to(device)
ResNet34_transfer_learning.eval()


# %%
# Directorio de datos y creación de carpeta para las nuevas etiquetas
path_data_visem = "/mnt/homeGPU/javgomez/data/visem/VISEM_Tracking_Train_v4/Train"

# Crear el diccionario para almacenar los resultados
spermatozoid_dict = defaultdict(
    lambda: defaultdict(lambda: {"class": [], "confidence": [], "frames": []})
)

# Recorremos los directorios de los pacientes
for patient_folder in os.listdir(path_data_visem):
    print(f"Working on patient {patient_folder}")
    patient_path = os.path.join(path_data_visem, patient_folder)
    if not os.path.isdir(patient_path):
        continue

    images_folder = os.path.join(patient_path, "images")
    labels_ftid_folder = os.path.join(patient_path, "labels_ftid")

    # Cada frame tiene un archivo de etiquetas asociado
    for label_file in os.listdir(labels_ftid_folder):
        # Extraer el número de frame del nombre del archivo
        frame_number = int(
            label_file.split("_")[2]
        )  # El formato es "paciente_frame_#_with_ftid.txt"
        label_path = os.path.join(labels_ftid_folder, label_file)
        image_name = label_file.replace("_with_ftid.txt", ".jpg")
        image_path = os.path.join(images_folder, image_name)

        with open(label_path, "r") as lf:
            for line in lf:
                parts = line.strip().split()
                sperm_id = parts[0]  # Asignar el ID del espermatozoide como string
                yolo_box = list(map(float, parts[2:]))
                bbox = yolo_to_bbox(
                    yolo_box, image_width=640, image_height=480
                )  # Ajustar según el tamaño de la imagen

                # Predicción para cada modelo en el zip.
                for model_name, model in zip(
                    [
                        "SimpleCNN_model",
                        "VGG19_finetune_partial",
                        "VGG19_finetune_complete",
                        "VGG19_transfer_learning",
                        "VGG16_finetune_partial",
                        "VGG16_finetune_complete",
                        "VGG16_transfer_learning",
                        "Resnet34_finetune_partial",
                        "ResNet34_finetune_complete",
                        "ResNet34_transfer_learning",
                    ],
                    [
                        SimpleCNN_model,
                        VGG19_finetune_partial,
                        VGG19_finetune_complete,
                        VGG19_transfer_learning,
                        VGG16_finetune_partial,
                        VGG16_finetune_complete,
                        VGG16_transfer_learning,
                        Resnet34_finetune_partial,
                        ResNet34_finetune_complete,
                        ResNet34_transfer_learning,
                    ],
                ):
                    pred_class, confidence = predict_with_bbox(
                        model, image_path, bbox
                    )  # Realizar la predicción
                    spermatozoid_dict[sperm_id][model_name]["class"].append(pred_class)
                    spermatozoid_dict[sperm_id][model_name]["confidence"].append(
                        confidence
                    )
                    spermatozoid_dict[sperm_id][model_name]["frames"].append(
                        frame_number
                    )

# Guardar el diccionario de predicciones
spermatozoid_dict = {
    k: dict(v) for k, v in spermatozoid_dict.items()
}  # Convertir los valores predeterminados en diccionarios

output_file = "spermatozoid_predictions_r7_v2.pkl"
with open(output_file, "wb") as handle:
    pickle.dump(spermatozoid_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)

print(f"Predicciones guardadas en {output_file}")
