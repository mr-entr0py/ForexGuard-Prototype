"""
ForexGuard: LSTM Autoencoder Model.

Sequence-based anomaly detection via reconstruction error.
Architecture: Encoder (Linear  LSTM)  Decoder (LSTM  Linear)
Score: MSE between input and reconstruction.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from .config import LSTM_PARAMS, ARTIFACTS_DIR


#
# Dataset
#


class SequenceDataset(Dataset):
    """PyTorch dataset for windowed event sequences."""

    def __init__(self, sequences: list[tuple[np.ndarray, list[str]]]):
        """
        Args:
            sequences: list of (seq_array, event_ids) tuples
                       seq_array shape: (seq_len, n_features)
        """
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq, eids = self.sequences[idx]
        return torch.FloatTensor(seq), eids


def collate_fn(batch):
    """Custom collate: stack tensors, keep event IDs as list."""
    seqs, eids = zip(*batch)
    return torch.stack(seqs), list(eids)


#
# Model Architecture
#


class LSTMAutoencoder(nn.Module):
    """
    LSTM Autoencoder for sequence reconstruction.

    Encoder: Linear  LSTM  last hidden state
    Decoder: Repeat  LSTM  Linear  reconstruction
    """

    def __init__(
        self,
        input_dim: int,
        encoder_hidden: int = 64,
        latent_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.1,
        seq_len: int = 32,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.latent_dim = latent_dim

        # Encoder
        self.encoder_fc = nn.Linear(input_dim, encoder_hidden)
        self.encoder_relu = nn.ReLU()
        self.encoder_lstm = nn.LSTM(
            encoder_hidden,
            latent_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Decoder
        self.decoder_lstm = nn.LSTM(
            latent_dim,
            encoder_hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.decoder_fc = nn.Linear(encoder_hidden, input_dim)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, input_dim)

        Returns:
            reconstruction: (batch, seq_len, input_dim)
        """
        x.size(0)

        # Encode
        h = self.encoder_relu(self.encoder_fc(x))  # (batch, seq, hidden)
        _, (hidden, cell) = self.encoder_lstm(h)  # hidden: (layers, batch, latent)

        # Bottleneck: take last layer hidden state
        latent = hidden[-1]  # (batch, latent)

        # Decode: repeat latent across sequence length
        repeated = latent.unsqueeze(1).repeat(
            1, self.seq_len, 1
        )  # (batch, seq, latent)
        decoded, _ = self.decoder_lstm(repeated)  # (batch, seq, hidden)
        reconstruction = self.decoder_fc(decoded)  # (batch, seq, input_dim)

        return reconstruction


#
# Training
#


def train_lstm_autoencoder(
    sequences_train: list,
    sequences_val: list,
    input_dim: int,
) -> LSTMAutoencoder:
    """
    Train LSTM Autoencoder.

    Early stopping on validation reconstruction loss.
    """
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    print(f"   Using device: {device}")

    params = LSTM_PARAMS
    model = LSTMAutoencoder(
        input_dim=input_dim,
        encoder_hidden=params["encoder_hidden"],
        latent_dim=params["latent_dim"],
        num_layers=params["num_layers"],
        dropout=params["dropout"],
        seq_len=params["seq_len"],
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )
    criterion = nn.MSELoss()

    train_loader = DataLoader(
        SequenceDataset(sequences_train),
        batch_size=params["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        SequenceDataset(sequences_val),
        batch_size=params["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
    )

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    print(
        f"   Training LSTM-AE: {len(sequences_train):,} train, "
        f"{len(sequences_val):,} val sequences"
    )
    print(
        f"   Architecture: {input_dim}  {params['encoder_hidden']}  "
        f"{params['latent_dim']}  {params['encoder_hidden']}  {input_dim}"
    )

    for epoch in range(params["epochs"]):
        # Train
        model.train()
        train_loss = 0.0
        n_batches = 0
        for batch_x, _ in train_loader:
            batch_x = batch_x.to(device)
            reconstruction = model(batch_x)
            loss = criterion(reconstruction, batch_x)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            n_batches += 1

        avg_train = train_loss / max(n_batches, 1)

        # Validate
        model.eval()
        val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for batch_x, _ in val_loader:
                batch_x = batch_x.to(device)
                reconstruction = model(batch_x)
                loss = criterion(reconstruction, batch_x)
                val_loss += loss.item()
                n_val += 1

        avg_val = val_loss / max(n_val, 1)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"   Epoch {epoch + 1:3d}/{params['epochs']}: "
                f"train_loss={avg_train:.6f}, val_loss={avg_val:.6f}"
            )

        # Early stopping
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= params["patience"]:
                print(
                    f"   Early stopping at epoch {epoch + 1} "
                    f"(best val_loss={best_val_loss:.6f})"
                )
                break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.cpu()

    print(f"    LSTM-AE training complete (best val_loss={best_val_loss:.6f})")
    return model


#
# Scoring
#


def score_lstm_sequences(
    model: LSTMAutoencoder,
    sequences: list[tuple[np.ndarray, list[str]]],
) -> dict[str, float]:
    """
    Score sequences and return per-event anomaly scores.

    Events in overlapping windows get their MSE averaged.

    Returns:
        dict: event_id -> anomaly_score (MSE)
    """
    device = torch.device("cpu")
    model = model.to(device)
    model.eval()

    event_scores = {}  # event_id -> list of MSE values
    event_counts = {}  # event_id -> count of windows containing it

    loader = DataLoader(
        SequenceDataset(sequences),
        batch_size=64,
        shuffle=False,
        collate_fn=collate_fn,
    )

    with torch.no_grad():
        for batch_x, batch_eids in loader:
            batch_x = batch_x.to(device)
            reconstruction = model(batch_x)

            # Per-event MSE: (batch, seq_len, features) -> (batch, seq_len)
            per_event_mse = ((batch_x - reconstruction) ** 2).mean(dim=2)

            for i in range(batch_x.size(0)):
                eids = batch_eids[i]
                mse_vals = per_event_mse[i].cpu().numpy()

                for j, eid in enumerate(eids):
                    if eid == "__pad__":
                        continue
                    if eid not in event_scores:
                        event_scores[eid] = 0.0
                        event_counts[eid] = 0
                    event_scores[eid] += float(mse_vals[j])
                    event_counts[eid] += 1

    # Average MSE across overlapping windows
    result = {eid: event_scores[eid] / event_counts[eid] for eid in event_scores}

    return result


def explain_lstm_event(
    model: LSTMAutoencoder,
    sequence: np.ndarray,
    feature_names: list[str],
    event_idx: int,
    top_k: int = 5,
) -> list[dict]:
    """
    Explain a single event's anomaly score using per-feature residuals.

    Returns top-k features with highest reconstruction error.
    """
    model.eval()
    with torch.no_grad():
        x = torch.FloatTensor(sequence).unsqueeze(0)  # (1, seq_len, features)
        recon = model(x)

        # Per-feature residual for the target event
        residual = (x[0, event_idx] - recon[0, event_idx]).abs().numpy()

    top_idx = np.argsort(residual)[::-1][:top_k]
    return [
        {
            "name": feature_names[j],
            "value": float(sequence[event_idx, j]),
            "contribution": float(residual[j]),
        }
        for j in top_idx
    ]


#
# Serialization
#


def save_lstm_model(model: LSTMAutoencoder) -> str:
    """Save trained LSTM model weights."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    path = os.path.join(ARTIFACTS_DIR, "lstm_autoencoder.pt")
    torch.save(model.state_dict(), path)
    return path
