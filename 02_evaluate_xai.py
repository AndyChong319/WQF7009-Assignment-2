
# ============================================================
# BRAIN MRI CLASSIFICATION WITH LRP AND GRAD-CAM
# Load existing trained VGG16 model
# No model retraining required
# ============================================================


# %% 1. IMPORT LIBRARIES

import os
import copy
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision
import torchvision.models as models
import torchvision.transforms as transforms

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# %% 2. CONFIGURATION

TRAIN_ROOT = "data/brain_mri/training"
TEST_ROOT = "data/brain_mri/testing"

MODEL_PATH = "models/brain_tumor_vgg16v2.pth"

# Select testing image for XAI
IMAGE_ID = 6

# Select device
device = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

print("CUDA available:", torch.cuda.is_available())
print("Using device:", device)


# Check paths
if not os.path.exists(TEST_ROOT):
    raise FileNotFoundError(
        f"Testing dataset not found: {TEST_ROOT}"
    )

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )


# %% 3. PREPARE DATASET

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load datasets
train_dataset = torchvision.datasets.ImageFolder(
    root=TRAIN_ROOT,
    transform=transform
)

test_dataset = torchvision.datasets.ImageFolder(
    root=TEST_ROOT,
    transform=transform
)

# Check class ordering
print("\nClasses:", train_dataset.classes)
print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))

if train_dataset.classes != test_dataset.classes:
    raise ValueError(
        "Training and testing class ordering do not match!"
    )

class_names = test_dataset.classes

print("CLASS INVENTORY")

for name, dataset in [
    ("Training", train_dataset),
    ("Testing", test_dataset)
]:
    counts = Counter(
        dataset.targets
    )

    print(f"\n{name}:")

    for class_index, class_name in enumerate(dataset.classes):
        print(
            f"{class_name}: "
            f"{counts[class_index]} images"
        )

    print("Total:", len(dataset))

print("\nClass mapping:")
print(train_dataset.class_to_idx)
print(test_dataset.class_to_idx)

# DataLoader
batch_size = 32

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False
)


# %% 4. REBUILD VGG16 MODEL ARCHITECTURE

class CNNModel(nn.Module):

    def __init__(self):
        super(CNNModel, self).__init__()

        # No pretrained weights need to be downloaded.
        # The saved checkpoint contains the trained weights.
        self.vgg16 = models.vgg16(weights=None)

        # Replace the final layer with 4 output classes
        in_feats = self.vgg16.classifier[6].in_features

        self.vgg16.classifier[6] = nn.Linear(
            in_feats,
            4
        )

    def forward(self, x):
        return self.vgg16(x)


# Create model
model = CNNModel().to(device)

# Load existing trained weights
state_dict = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(state_dict)

# Set evaluation mode
model.eval()

print("\nTrained model loaded successfully!")
print("Model path:", MODEL_PATH)


# %% 5. EVALUATE THE EXISTING MODEL

all_labels = []
all_predictions = []

model.eval()

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        all_labels.extend(labels.numpy())
        all_predictions.extend(
            predictions.cpu().numpy()
        )


# Calculate accuracy
accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print("\n==============================")
print("MODEL EVALUATION")
print("==============================")

print(f"Test Accuracy: {accuracy:.4f}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")


# Classification report
print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=class_names,
        zero_division=0
    )
)


# Confusion matrix
cm = confusion_matrix(
    all_labels,
    all_predictions
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(8, 6))

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("VGG16 Brain Tumor Classification")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()


# %% 6. HELPER FUNCTION: RESTORE ORIGINAL MRI IMAGE

def restore_image(image):

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    original = (
        image.detach()
        .cpu()
        .permute(1, 2, 0)
        .numpy()
    )

    original = original * std + mean

    return np.clip(original, 0, 1)


# %% 7. LRP HELPER FUNCTIONS

def new_layer(layer, g):

    """Clone a layer and transform its parameters."""

    layer = copy.deepcopy(layer)

    try:
        layer.weight = torch.nn.Parameter(
            g(layer.weight)
        )
    except AttributeError:
        pass

    try:
        layer.bias = torch.nn.Parameter(
            g(layer.bias)
        )
    except AttributeError:
        pass

    return layer


def dense_to_conv(layers):

    """Convert fully connected layers into convolutional layers."""

    newlayers = []

    for i, layer in enumerate(layers):

        if isinstance(layer, nn.Linear):

            if i == 0:

                m, n = 512, layer.weight.shape[0]

                newlayer = nn.Conv2d(
                    m,
                    n,
                    kernel_size=7
                )

                newlayer.weight = nn.Parameter(
                    layer.weight.reshape(n, m, 7, 7)
                )

            else:

                m = layer.weight.shape[1]
                n = layer.weight.shape[0]

                newlayer = nn.Conv2d(
                    m,
                    n,
                    kernel_size=1
                )

                newlayer.weight = nn.Parameter(
                    layer.weight.reshape(n, m, 1, 1)
                )

            newlayer.bias = nn.Parameter(layer.bias)

            newlayers.append(newlayer)

        else:

            newlayers.append(layer)

    return newlayers


def get_linear_layer_indices(model):

    offset = len(model.vgg16._modules["features"]) + 1

    indices = []

    for i, layer in enumerate(
        model.vgg16._modules["classifier"]
    ):

        if isinstance(layer, nn.Linear):
            indices.append(i)

    indices = [
        offset + val for val in indices
    ]

    return indices


# %% 8. LAYERWISE RELEVANCE PROPAGATION (LRP)

def apply_lrp_on_vgg16(model, image):

    model.eval()

    image = torch.unsqueeze(image, 0)

    # Step 1: Extract layers
    layers = (
        list(model.vgg16._modules["features"])
        + [model.vgg16._modules["avgpool"]]
        + dense_to_conv(
            list(model.vgg16._modules["classifier"])
        )
    )

    linear_layer_indices = get_linear_layer_indices(model)

    # Step 2: Forward pass and store activations
    n_layers = len(layers)

    activations = [image] + [None] * n_layers

    for layer in range(n_layers):

        if layer in linear_layer_indices:

            if layer == 32:

                activations[layer] = activations[layer].reshape(
                    (1, 512, 7, 7)
                )

        activation = layers[layer].forward(
            activations[layer]
        )

        if isinstance(
            layers[layer],
            nn.AdaptiveAvgPool2d
        ):

            activation = torch.flatten(
                activation,
                start_dim=1
            )

        activations[layer + 1] = activation


    # Step 3: Select predicted class
    output_activation = activations[-1].detach()

    predicted_class = output_activation.argmax(
        dim=1
    ).item()

    one_hot_output = torch.zeros_like(
        output_activation
    )

    one_hot_output[0, predicted_class] = (
        output_activation[0, predicted_class]
    )

    activations[-1] = one_hot_output


    # Step 4: Backward relevance propagation
    relevances = [None] * n_layers + [
        activations[-1]
    ]

    for layer in range(n_layers)[::-1]:

        current = layers[layer]

        # Replace MaxPool with AveragePool
        if isinstance(current, nn.MaxPool2d):

            layers[layer] = nn.AvgPool2d(
                kernel_size=2
            )

            current = layers[layer]


        if isinstance(
            current,
            (
                nn.Conv2d,
                nn.AvgPool2d,
                nn.Linear
            )
        ):

            activations[layer] = (
                activations[layer]
                .detach()
                .requires_grad_(True)
            )

            # LRP propagation rules
            if layer <= 16:

                rho = lambda p: (
                    p + 0.25 * p.clamp(min=0)
                )

                incr = lambda z: z + 1e-9

            elif 17 <= layer <= 30:

                rho = lambda p: p

                incr = lambda z: (
                    z + 1e-9
                    + 0.25 * (
                        (z ** 2).mean() ** 0.5
                    ).detach()
                )

            else:

                rho = lambda p: p

                incr = lambda z: z + 1e-9


            # Forward propagation with transformed weights
            z = incr(
                new_layer(
                    layers[layer],
                    rho
                ).forward(
                    activations[layer]
                )
            )

            # Relevance redistribution
            s = (
                relevances[layer + 1] / z
            ).detach()

            # Calculate gradients
            (z * s).sum().backward()

            c = activations[layer].grad

            # Calculate relevance
            relevances[layer] = (
                activations[layer] * c
            ).detach()

        else:

            relevances[layer] = relevances[layer + 1]


    # Return input relevance
    return relevances[0]


# %% 9. GRAD-CAM

def generate_gradcam(
    model,
    image,
    target_class=None
):

    model.eval()

    # Last convolutional layer of VGG16
    target_layer = model.vgg16.features[28]

    activations = []
    gradients = []

    # Forward hook
    def forward_hook(module, inputs, output):

        activations.append(output)

        output.register_hook(
            lambda grad: gradients.append(grad)
        )

    hook = target_layer.register_forward_hook(
        forward_hook
    )

    try:

        model.zero_grad()

        # Forward pass
        output = model(
            image.unsqueeze(0)
        )

        predicted_class = output.argmax(
            dim=1
        ).item()

        # Use predicted class if target not specified
        if target_class is None:

            target_class = predicted_class

        # Backpropagate target class score
        score = output[0, target_class]

        score.backward()

        # Calculate channel weights
        weights = gradients[0].mean(
            dim=(2, 3),
            keepdim=True
        )

        # Weighted combination of feature maps
        cam = (
            weights * activations[0]
        ).sum(dim=1, keepdim=True)

        # Keep positive relevance
        cam = F.relu(cam)

        # Resize heatmap
        cam = F.interpolate(
            cam,
            size=image.shape[1:],
            mode="bilinear",
            align_corners=False
        )

        cam = cam[0, 0].detach().cpu().numpy()

        # Normalize heatmap
        cam = cam - cam.min()

        cam = cam / (
            cam.max() + 1e-8
        )

        return cam, predicted_class, target_class

    finally:

        hook.remove()


# %% 10. SELECT MRI IMAGE

if IMAGE_ID < 0 or IMAGE_ID >= len(test_dataset):

    raise IndexError(
        f"IMAGE_ID must be between 0 and {len(test_dataset)-1}"
    )

image, true_label = test_dataset[IMAGE_ID]

image = image.to(device)

# Prediction
model.eval()

with torch.no_grad():

    prediction = model(
        image.unsqueeze(0)
    )

    predicted_label = prediction.argmax(
        dim=1
    ).item()

    probabilities = torch.softmax(
        prediction,
        dim=1
    )

    confidence = probabilities.max().item()

print("\n==============================")
print("SELECTED MRI PREDICTION")
print("==============================")

print("Image ID:", IMAGE_ID)
print("Actual class:", class_names[true_label])
print("Predicted class:", class_names[predicted_label])
print(f"Prediction confidence: {confidence:.2%}")

original_image = restore_image(image)


# %% 11. GENERATE LRP

print("\nGenerating LRP...")

image_relevances = apply_lrp_on_vgg16(
    model,
    image
)

image_relevances = (
    image_relevances
    .detach()
    .cpu()
    .numpy()[0]
)

# Signed relevance
signed_map = image_relevances.sum(axis=0)

# Absolute relevance
absolute_map = np.abs(
    image_relevances
).sum(axis=0)


# LRP diagnostic
print("\nLRP Diagnostic")

print("Shape:", image_relevances.shape)
print("Minimum:", image_relevances.min())
print("Maximum:", image_relevances.max())
print("Mean:", image_relevances.mean())

print(
    "Mean absolute relevance:",
    np.abs(image_relevances).mean()
)

print(
    "Relevance percentiles:",
    np.percentile(
        np.abs(image_relevances),
        [50, 90, 95, 99, 99.9]
    )
)


# %% 12. VISUALIZE LRP


# %% 12. VISUALIZE LRP

signed_limit = max(
    np.percentile(np.abs(signed_map), 99),
    1e-10
)

absolute_limit = max(
    np.percentile(absolute_map, 99),
    1e-10
)

fig, axes = plt.subplots(
    1, 4,
    figsize=(21, 5)
)

# 1. Original MRI
axes[0].imshow(original_image)
axes[0].set_title("Original MRI")
axes[0].axis("off")


# 2. Signed LRP
im1 = axes[1].imshow(
    signed_map,
    cmap="seismic",
    vmin=-signed_limit,
    vmax=signed_limit
)

axes[1].set_title("Signed LRP Relevance")
axes[1].axis("off")

fig.colorbar(
    im1,
    ax=axes[1],
    fraction=0.046
)


# 3. Absolute LRP
im2 = axes[2].imshow(
    absolute_map,
    cmap="hot",
    vmin=0,
    vmax=absolute_limit
)

axes[2].set_title("Absolute LRP Relevance")
axes[2].axis("off")

fig.colorbar(
    im2,
    ax=axes[2],
    fraction=0.046
)


# 4. MRI + LRP Overlay
axes[3].imshow(original_image)

axes[3].imshow(
    signed_map,
    cmap="seismic",
    alpha=0.5,
    vmin=-signed_limit,
    vmax=signed_limit
)

axes[3].set_title("MRI + LRP Overlay")
axes[3].axis("off")


plt.suptitle(
    f"LRP | Actual: {class_names[true_label]} | "
    f"Predicted: {class_names[predicted_label]} | "
    f"Confidence: {confidence:.2%}"
)

plt.tight_layout()
plt.show()


# %% 13. GENERATE GRAD-CAM FOR PREDICTED CLASS

print("\nGenerating Grad-CAM for predicted class...")

gradcam_predicted, _, _ = generate_gradcam(
    model,
    image
)


# %% 14. GENERATE GRAD-CAM FOR ACTUAL CLASS

print("\nGenerating Grad-CAM for actual class...")

gradcam_actual, _, _ = generate_gradcam(
    model,
    image,
    target_class=true_label
)


# %% 15. VISUALIZE GRAD-CAM RESULTS

fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 5)
)

# Original MRI
axes[0].imshow(original_image)

axes[0].set_title(
    "Original MRI"
)

axes[0].axis("off")


# Grad-CAM predicted class
axes[1].imshow(original_image)

im1 = axes[1].imshow(
    gradcam_predicted,
    cmap="jet",
    alpha=0.45,
    vmin=0,
    vmax=1
)

axes[1].set_title(
    f"Grad-CAM: Predicted\n{class_names[predicted_label]}"
)

axes[1].axis("off")


# Grad-CAM actual class
axes[2].imshow(original_image)

im2 = axes[2].imshow(
    gradcam_actual,
    cmap="jet",
    alpha=0.45,
    vmin=0,
    vmax=1
)

axes[2].set_title(
    f"Grad-CAM: Actual\n{class_names[true_label]}"
)

axes[2].axis("off")


plt.suptitle(
    f"Grad-CAM | Actual: {class_names[true_label]} | "
    f"Predicted: {class_names[predicted_label]} | "
    f"Confidence: {confidence:.2%}"
)

plt.tight_layout()
plt.show()

# %% 15. COMBINED LRP AND GRAD-CAM COMPARISON

# Use the Grad-CAM map for the predicted class
# This matches the target class used by LRP.

fig, axes = plt.subplots(1, 3, figsize=(17, 6))

# Panel A: Original MRI
axes[0].imshow(original_image)
axes[0].set_title("A. Original MRI")
axes[0].axis("off")

# Panel B: LRP overlay
axes[1].imshow(original_image)

lrp_plot = axes[1].imshow(
    signed_map,
    cmap="seismic",
    alpha=0.5,
    vmin=-signed_limit,
    vmax=signed_limit
)

axes[1].set_title(
    f"B. LRP Overlay\nTarget: {class_names[predicted_label]}"
)
axes[1].axis("off")

fig.colorbar(
    lrp_plot,
    ax=axes[1],
    fraction=0.046,
    label="Signed relevance"
)

# Panel C: Grad-CAM overlay
axes[2].imshow(original_image)

cam_plot = axes[2].imshow(
    gradcam_predicted,
    cmap="jet",
    alpha=0.45,
    vmin=0,
    vmax=1
)

axes[2].set_title(
    f"C. Grad-CAM Overlay\nTarget: {class_names[predicted_label]}"
)
axes[2].axis("off")

fig.colorbar(
    cam_plot,
    ax=axes[2],
    fraction=0.046,
    label="Normalised Grad-CAM intensity"
)

plt.suptitle(
    f"XAI Comparison | Image ID: {IMAGE_ID}\n"
    f"Actual: {class_names[true_label]} | "
    f"Predicted: {class_names[predicted_label]} | "
    f"Softmax score: {confidence:.2%}"
)

plt.tight_layout()
plt.savefig(
    f"xai_comparison_image_{IMAGE_ID}.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()


# %% 16. SUMMARY

print("\n==============================")
print("XAI ANALYSIS SUMMARY")
print("==============================")

print("Image ID:", IMAGE_ID)
print("Actual class:", class_names[true_label])
print("Predicted class:", class_names[predicted_label])
print(f"Confidence: {confidence:.2%}")

print(
    "Correct prediction:",
    true_label == predicted_label
)

print("\nGenerated explanations:")
print("1. Signed LRP relevance map")
print("2. Absolute LRP relevance map")
print("3. Grad-CAM for predicted class")
print("4. Grad-CAM for actual class")

print("\nAnalysis completed successfully!")
