from typing import Dict, Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _batch_column(value: Tensor, batch: int, name: str) -> Tensor:
    """Broadcast a shared scalar, never one sample against every other sample."""
    if value.ndim == 0:
        return value.expand(batch, 1)
    if value.ndim == 1:
        value = value.unsqueeze(-1)
    if value.shape == (1, 1):
        return value.expand(batch, 1)
    if value.shape != (batch, 1):
        raise ValueError(f"{name} must be scalar, ({batch},) or ({batch}, 1)")
    return value


class CNN3DEncoder(nn.Module):
    """
    3D CNN encoder for static pore structure and remaining-oil morphology.

    The encoder downsamples the input volume with three conv-pool blocks and
    squeezes features to a 512-d vector via adaptive pooling, so it can handle
    different spatial sizes (e.g. 256x256x64 for production or smaller shapes
    in tests).
    """

    output_dim: int = 512

    def __init__(self, in_channels: int = 1, dropout: float = 0.2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64, self.output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        feats = self.features(x)
        return self.projection(feats)


class LSTMEncoder(nn.Module):
    """
    Bidirectional two-layer LSTM encoder for dynamic displacement sequences.

    Input shape: (batch, seq_len, feature_dim)
    Output: 512-d vector summarizing temporal evolution.
    Note: LSTM dropout is applied only when num_layers > 1 (PyTorch behavior).
    """

    output_dim: int = 512

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1 for LSTMEncoder.")
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )
        self.projection = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, self.output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        # We only need the last timestep hidden state from both directions.
        _, (h_n, _) = self.lstm(x)
        # h_n shape: (num_layers * num_directions, batch, hidden_size)
        # Ordering is [layer0_fwd, layer0_bwd, layer1_fwd, layer1_bwd]; indices -2/-1
        # pick the top layer's forward and backward states.
        forward_final = h_n[-2]
        backward_final = h_n[-1]
        final_state = torch.cat([forward_final, backward_final], dim=1)
        return self.projection(final_state)


class ChannelAttention(nn.Module):
    """
    Lightweight channel attention to re-weight fused static + dynamic features.
    """

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        reduced = max(channels // reduction, 1)
        self.attn = nn.Sequential(
            nn.Linear(channels, reduced),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        weights = self.attn(x)
        return x * weights


class FusionModel(nn.Module):
    """
    CNN + LSTM feature fusion with Darcy-law physical constraint.

    The forward pass returns predictions for saturation, seepage velocity, and
    dynamic/static transition probability. Velocity is softly corrected with a
    Darcy-based estimate using permeability, viscosity, and pressure gradient.
    """

    def __init__(
        self,
        static_channels: int = 1,
        dynamic_features: int = 5,
        physics_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.physics_weight = physics_weight
        self.static_encoder = CNN3DEncoder(in_channels=static_channels)
        self.dynamic_encoder = LSTMEncoder(input_size=dynamic_features)
        fused_dim = self.static_encoder.output_dim + self.dynamic_encoder.output_dim
        self.attention = ChannelAttention(fused_dim)
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )
        self.saturation_head = nn.Linear(512, 1)
        self.velocity_head = nn.Linear(512, 1)
        self.transition_head = nn.Linear(512, 1)

    @staticmethod
    def _darcy_velocity(
        permeability: Tensor, viscosity: Tensor, pressure_gradient: Tensor,
        batch_size: Optional[int] = None,
    ) -> Tensor:
        """Compute one Darcy estimate per row; scalars are shared across rows."""
        if batch_size is None:
            batch_size = max(x.shape[0] if x.ndim else 1
                             for x in (permeability, viscosity, pressure_gradient))
        permeability = _batch_column(permeability, batch_size, "permeability")
        viscosity = _batch_column(viscosity, batch_size, "viscosity")
        pressure_gradient = _batch_column(pressure_gradient, batch_size, "pressure_gradient")
        return (permeability / (viscosity + 1e-6)) * pressure_gradient

    def forward(
        self,
        static_volume: Tensor,
        dynamic_sequence: Tensor,
        permeability: Tensor,
        viscosity: Tensor,
        pressure_gradient: Tensor,
    ) -> Dict[str, Tensor]:
        static_feat = self.static_encoder(static_volume)
        dynamic_feat = self.dynamic_encoder(dynamic_sequence)
        fused = torch.cat([static_feat, dynamic_feat], dim=1)
        fused = self.attention(fused)
        fused = self.head(fused)

        saturation = torch.sigmoid(self.saturation_head(fused))
        velocity_pred = F.relu(self.velocity_head(fused))
        transition_prob = torch.sigmoid(self.transition_head(fused))

        darcy_velocity = self._darcy_velocity(
            permeability, viscosity, pressure_gradient, batch_size=velocity_pred.shape[0]
        )
        corrected_velocity = torch.clamp(
            (1 - self.physics_weight) * velocity_pred
            + self.physics_weight * darcy_velocity,
            min=0.0,
        )

        return {
            "saturation": saturation,
            "velocity": corrected_velocity,
            "transition_prob": transition_prob,
            "darcy_velocity": darcy_velocity,
        }


class PhysicalConstraintLoss(nn.Module):
    """
    Composite loss combining data fit (MSE) and Darcy consistency.
    """

    def __init__(self, lambda_darcy: float = 0.05) -> None:
        super().__init__()
        self.lambda_darcy = lambda_darcy
        self.mse = nn.MSELoss()

    def forward(
        self,
        predictions: Dict[str, Tensor],
        targets: Dict[str, Tensor],
        permeability: Tensor,
        viscosity: Tensor,
        pressure_gradient: Tensor,
    ) -> Tensor:
        batch = predictions["velocity"].shape[0]
        velocity = _batch_column(predictions["velocity"], batch, "velocity")
        loss = velocity.new_zeros(())
        for key in ("saturation", "velocity", "transition_prob"):
            if key in targets:
                prediction = _batch_column(predictions[key], batch, key)
                target = _batch_column(targets[key], batch, f"target {key}")
                loss = loss + self.mse(prediction, target)

        darcy_velocity = FusionModel._darcy_velocity(
            permeability, viscosity, pressure_gradient, batch_size=batch
        )
        return loss + self.lambda_darcy * self.mse(velocity, darcy_velocity)


def predict_with_model(
    model: FusionModel,
    static_volume: Tensor,
    dynamic_sequence: Tensor,
    permeability: Tensor,
    viscosity: Tensor,
    pressure_gradient: Tensor,
    targets: Optional[Dict[str, Tensor]] = None,
) -> Dict[str, Tensor]:
    """
    Convenience wrapper to run the model and optionally compute loss.
    """
    outputs = model(
        static_volume=static_volume,
        dynamic_sequence=dynamic_sequence,
        permeability=permeability,
        viscosity=viscosity,
        pressure_gradient=pressure_gradient,
    )
    if targets is not None:
        criterion = PhysicalConstraintLoss()
        outputs["loss"] = criterion(
            outputs, targets, permeability, viscosity, pressure_gradient
        )
    return outputs
