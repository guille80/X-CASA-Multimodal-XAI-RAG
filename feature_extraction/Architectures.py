# import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models, transforms

# Transformaciones para preprocesar las imágenes al cargarlas
transform_on_load = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


# Definición de la arquitectura del modelo CNN Simple
class SimpleCNN(nn.Module):
    def __init__(self):
        # super(SimpleCNN, self).__init__()
        super().__init__()
        # Definir las capas convolucionales
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=4, padding=1)
        self.conv2 = nn.Conv2d(
            in_channels=32, out_channels=64, kernel_size=2, padding=1
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)  # Pooling de 2x2
        self.flatten = nn.Flatten()
        # Definir las capas completamente conectadas
        self.fc1 = nn.Linear(64 * 56 * 56, 576)  # Ajustado para imágenes 224x224
        self.fc2 = nn.Linear(576, 1024)
        self.fc3 = nn.Linear(1024, 256)
        self.fc4 = nn.Linear(256, 2)  # Output para clasificación binaria

        # Añadir Dropout y Batch Normalization
        self.dropout = nn.Dropout(0.4)
        self.batch_norm1 = nn.BatchNorm2d(32)
        self.batch_norm2 = nn.BatchNorm2d(64)
        self.batch_norm3 = nn.BatchNorm1d(576)
        self.batch_norm4 = nn.BatchNorm1d(1024)
        self.batch_norm5 = nn.BatchNorm1d(256)

    def forward(self, x):
        # Aplicar convolución y pooling
        x = self.pool(F.relu(self.batch_norm1(self.conv1(x))))
        x = self.pool(F.relu(self.batch_norm2(self.conv2(x))))
        # Aplanar la salida de la última capa convolucional
        x = self.flatten(x)
        # Aplicar capas completamente conectadas
        x = F.relu(self.batch_norm3(self.fc1(x)))
        x = F.relu(self.batch_norm4(self.fc2(x)))
        x = self.dropout(x)  # Aplicar Dropout después de fc2
        x = F.relu(self.batch_norm5(self.fc3(x)))
        x = self.dropout(x)  # Aplicar Dropout después de fc3
        x = self.fc4(x)
        return x


# Modos de entrenamiento:
# 1. **Entrenamiento desde cero** -> "pretrained = False". En este caso, el modelo se inicia con pesos aleatorios. Se entrena un modelo completamente nuevo, sin ningún aprendizaje previo. Es muy útil en caso de que el dataset sea muy extenso.
# 2. **Fine-tuning**
#     - **Completo** -> "pretrained = True" y no congelación de capas (param.requires_grad = True): Reentrenas todos sus parámetros con un dataset nuevo. El modelo empieza con pesos que han sido preentrenados en un dataset más grande y luego se ajustan al dataset específico.
#     - **Parcial** -> "pretrained = True" y congelación de las capas inferiores: Se conservan características aprendidas más generales y se adaptan las últimas capas y la capa de clasificación.
# 3. **Transfer learning**-> "pretrained = True" y param.requires_grad = False -> Se conservan todas las características aprendidas y se reentrena la capa de clasificación.


# TRANSFER LEARNING. Congelar todas las capas excepto la capa de clasificación final.
def initialize_model_transfer_learning(model):
    # Congelar todos los parámetros
    for param in model.parameters():
        param.requires_grad = False

    # Descongelar solo la capa de clasificación final
    if isinstance(model, models.ResNet):
        for param in model.fc.parameters():  # fc for fully connected
            param.requires_grad = True
    elif isinstance(model, models.VGG):
        for param in model.classifier.parameters():
            param.requires_grad = True

    return model


#  FINE-TUNING COMPLETO. Descongelar todas las capas para reentrenar todo el modelo.
# ¿BORRAR?
# def initialize_model_finetune_complete(model):
#     for param in model.parameters():
#         param.requires_grad = False  # Congelar todos los parámetros primero

#     if isinstance(model, models.VGG):
#         for param in model.features.parameters():
#             param.requires_grad = True
#         for param in model.classifier.parameters():  # El clasificador final
#             param.requires_grad = True
#     else:
#         for param in model.parameters():
#             param.requires_grad = True  # Descongelar todos los parámetros para fine-tuning completo
#     return model


def initialize_model_finetune_complete(model):
    # Asegurar que todos los parámetros sean entrenables
    for param in model.parameters():
        param.requires_grad = True
    return model


# FINE-TUNING PARCIAL. Congelar las capas inferiores y descongelar las últimas capas para reentrenar solo una parte del modelo.
def initialize_model_finetune_partial(model):
    for param in model.parameters():
        param.requires_grad = False  # Congelar todos los parámetros primero

    # Descongelar solo últimas capas
    if isinstance(model, models.ResNet):
        for param in model.layer4.parameters():  # Último bloque residual
            # En ResNet34 el ultimo bloque residual incluye 6 capas convolucionales y una fc
            param.requires_grad = True
        for param in model.fc.parameters():  # La capa final conectada
            param.requires_grad = True

    elif isinstance(model, models.VGG):
        for param in model.features[  # type: ignore[attr-defined]
            -5:
        ].parameters():  # Últimas 5 capas convolucionales
            param.requires_grad = True
        for param in model.classifier.parameters():  # El clasificador final
            param.requires_grad = True
    return model


# Establecer la cabeza de clasificación binaria de los modelos preentrenados
def set_binary_head(model: nn.Module) -> nn.Module:
    if isinstance(model, models.ResNet):
        model.fc = nn.Sequential(  # type: ignore[assignment]
            nn.Linear(model.fc.in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 2),
        )
    elif isinstance(model, models.VGG):
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)  # type: ignore[index]
    # SimpleCNN ya es binaria
    return model
