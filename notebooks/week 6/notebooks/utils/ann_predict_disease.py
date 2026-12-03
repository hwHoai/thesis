
import json
import pickle
import torch
import torch.nn as nn
import numpy as np

from pathlib import Path
from dataclasses import dataclass

class ANNDiseaseClassifier(nn.Module):
    def __init__(
        self,
        input_dim,
        num_classes,
        dropout_rates=(0.3, 0.3, 0.2)
    ):
        super().__init__()

        self.fc1 = nn.Linear(input_dim, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.dropout1 = nn.Dropout(dropout_rates[0])

        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.dropout2 = nn.Dropout(dropout_rates[1])

        self.fc3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.dropout3 = nn.Dropout(dropout_rates[2])

        self.fc4 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.dropout1(self.relu(self.bn1(self.fc1(x))))
        x = self.dropout2(self.relu(self.bn2(self.fc2(x))))
        x = self.dropout3(self.relu(self.bn3(self.fc3(x))))

        return self.fc4(x)


@dataclass
class ANNBundle:
    model: ANNDiseaseClassifier
    label_encoder: object
    symptom_columns: list
    model_config: dict
    device: torch.device


def load_ann_model(root_dir=Path(".."), device=None):
    """
    Load pretrained ANN and its associated resources.
    """

    root_dir = Path(root_dir)

    model_dir = root_dir / "model"
    symptoms_path = root_dir / "symptoms.json"

    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load symptom vocabulary
    with open(symptoms_path, "r", encoding="utf-8") as f:
        symptom_columns = json.load(f)

    # Load label encoder
    with open(model_dir / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    # Load model configuration
    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        model_config = json.load(f)

    # Initialize model
    model = ANNDiseaseClassifier(
        input_dim=len(symptom_columns),
        num_classes=len(label_encoder.classes_)
    ).to(device)

    # Load pretrained weights
    checkpoint = torch.load(
        model_dir / "best_model.pth",
        map_location=device,
        weights_only=False
    )

    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )

    model.load_state_dict(state_dict)
    model.eval()

    return ANNBundle(
        model=model,
        label_encoder=label_encoder,
        symptom_columns=symptom_columns,
        model_config=model_config,
        device=device
    )


def predict_diseases(
    symptom_state,
    ann,
    top_k=5
):
    """
    Predict diseases from a symptom vector.

    Parameters:
        symptom_state: 1D symptom vector (0/1).
        ann: ANNBundle returned by load_ann_model().
        top_k: Number of top predictions to return.

    Returns:
        dict containing probability distribution and Top-K predictions.
    """

    symptom_vector = np.asarray(symptom_state, dtype=np.float32)

    if symptom_vector.ndim != 1:
        raise ValueError("symptom_state must be a 1D vector.")

    if len(symptom_vector) != len(ann.symptom_columns):
        raise ValueError(
            f"Expected {len(ann.symptom_columns)} symptoms, "
            f"got {len(symptom_vector)}."
        )

    if not 1 <= top_k <= len(ann.label_encoder.classes_):
        raise ValueError("top_k is outside the valid range.")

    x_tensor = torch.from_numpy(symptom_vector).unsqueeze(0).to(ann.device)

    with torch.no_grad():
        logits = ann.model(x_tensor)
        probs = torch.softmax(logits, dim=-1).cpu().numpy().squeeze(0)

    top_indices = np.argsort(probs)[::-1][:top_k]

    topk_diseases = [
        ann.label_encoder.classes_[i]
        for i in top_indices
    ]

    topk_probs = [
        float(probs[i])
        for i in top_indices
    ]

    return {
        "probabilities": probs,
        "top1_disease": topk_diseases[0],
        "top1_confidence": topk_probs[0],
        "topk_diseases": topk_diseases,
        "topk_probabilities": topk_probs,
    }
