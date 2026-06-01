#!/usr/bin/env python3
"""
Battery Transformer — retrained from scratch on NASA + CALCE.

Architecture : Encoder-Decoder Transformer
               d_model=128  nhead=4  num_layers=2  seq_len=64  input_dim=11
Inputs       : 11 features — Temperature_measured removed (target only)
Targets      : SOC (ECM-based), SOH, Temperature_measured
Split        : NASA by battery identity (B0005/B0006 train, B0007 val, B0018 test)
               All CALCE → held-out test (cross-dataset generalisation)

Usage:
  python train.py                                      # uses default paths below
  python train.py --nasa-dir  ./processed_nasa/processed_final  \\
                  --nasa-soh  ./processed_nasa/soh.csv          \\
                  --calce-dir ./processed_calce_v2/processed_final \\
                  --calce-soh ./processed_calce_v2/soh.csv
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

# ═══════════════════════════════════════════════════════════════════════════════
# BATTERY SPLIT CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
# Option A — pattern matching (source files named B0005_*.csv →
#   processed stem "cycle_B0005_001" contains "B0005").
#   Leave lists empty to disable.
NASA_BATTERY_PATTERNS: dict[str, list[str]] = {
    "train": ["B0005", "B0006"],
    "val":   ["B0007"],
    "test":  ["B0018"],
}

# Option B — integer ranges (source files numbered 00001.csv …).
#   Maps a label to closed int range [lo, hi] over the numeric cycle index.
#   Also fill NASA_RANGE_SPLIT to say which split each label belongs to.
#   Enable by uncommenting; these override pattern matching when set.
NASA_BATTERY_RANGES: dict[str, tuple[int, int]] = {
    # "B0005": (1,    168),
    # "B0006": (169,  336),
    # "B0007": (337,  504),
    # "B0018": (505,  636),
}
NASA_RANGE_SPLIT: dict[str, str] = {
    # "B0005": "train",
    # "B0006": "train",
    # "B0007": "val",
    # "B0018": "test",
}

# ═══════════════════════════════════════════════════════════════════════════════
# HYPER-PARAMETERS  (unchanged from original notebook)
# ═══════════════════════════════════════════════════════════════════════════════
SEQ_LEN      = 64
D_MODEL      = 128
N_HEADS      = 4
N_LAYERS     = 2
DROPOUT      = 0.2
BATCH_SIZE   = 64
LR           = 1e-4
WEIGHT_DECAY = 1e-5
MAX_EPOCHS   = 50
PATIENCE     = 10

# 11 inputs — Temperature_measured is a TARGET, not an input
FEATURE_COLS = [
    "Voltage_measured", "Current_measured", "dV_dt", "dT_dt",
    "power", "V_RC", "Time_uniform", "cycle_index",
    "mode_flag", "SOC_ECM", "V_ECM",
]
INPUT_DIM = len(FEATURE_COLS)   # 11

SAVE_PATH = Path("best_battery_transformer.pt")


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _cycle_id(f: Path) -> str:
    """Strip the leading 'cycle_' prefix to recover the original cycle_id."""
    stem = f.stem
    return stem[len("cycle_"):] if stem.startswith("cycle_") else stem


def _read_discharge_cycle(f: Path) -> pd.DataFrame | None:
    """
    Load one processed cycle CSV. Returns a clean DataFrame for discharge
    cycles only; returns None for charge cycles or unreadable files.
    """
    try:
        df = pd.read_csv(f)
    except Exception:
        return None

    df = df.ffill().fillna(0)

    # Discharge gate — use 'mode' column when present, else check current sign
    if "mode" in df.columns:
        if df["mode"].iloc[0] != "discharge":
            return None
    elif df["Current_measured"].mean() >= 0:
        return None

    # Require ECM columns (NaN-only means ECM was not run on this cycle)
    if "SOC_ECM" not in df.columns or df["SOC_ECM"].isna().all():
        return None

    # Ensure every required column exists
    for col in FEATURE_COLS + ["Temperature_measured", "SOC_ECM"]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = df[col].ffill().bfill().fillna(0.0)

    # Derived: mode_flag always 1 (discharge), Time_uniform normalised 0→1
    df["mode_flag"] = 1.0
    t_max = df["Time_uniform"].max()
    if t_max > 0:
        df["Time_uniform"] = df["Time_uniform"] / t_max

    return df


def _load_soh_map(soh_csv: Path) -> dict[str, float]:
    """Return {cycle_id: SOH} from a preprocessed soh.csv."""
    if not soh_csv.exists():
        print(f"[WARN] soh.csv not found: {soh_csv}", file=sys.stderr)
        return {}
    df = pd.read_csv(soh_csv)
    if "cycle_id" not in df.columns or "SOH" not in df.columns:
        print(f"[WARN] soh.csv missing required columns: {soh_csv}", file=sys.stderr)
        return {}
    return {str(cid): float(soh)
            for cid, soh in zip(df["cycle_id"], df["SOH"])
            if not pd.isna(soh)}


def _assign_nasa_split(cycle_files: list[Path]) -> dict[str, list[Path]]:
    """
    Assign each processed NASA cycle file to train / val / test by battery ID.
    Tries pattern matching first; falls back to integer ranges if configured.
    Files that match no battery are excluded with a warning.
    """
    result: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    unassigned: list[Path] = []

    for f in sorted(cycle_files):
        stem = f.stem          # "cycle_B0005_001"  or  "cycle_00042"
        assigned: str | None = None

        # Option A — battery ID string in stem
        if any(NASA_BATTERY_PATTERNS.values()):
            for split, patterns in NASA_BATTERY_PATTERNS.items():
                if any(p in stem for p in patterns):
                    assigned = split
                    break

        # Option B — integer range (override / fallback)
        if assigned is None and NASA_BATTERY_RANGES:
            num_part = stem.replace("cycle_", "", 1)
            try:
                idx = int(num_part)
                for bat_label, (lo, hi) in NASA_BATTERY_RANGES.items():
                    if lo <= idx <= hi:
                        assigned = NASA_RANGE_SPLIT.get(bat_label)
                        break
            except ValueError:
                pass

        if assigned in result:
            result[assigned].append(f)
        else:
            unassigned.append(f)

    if unassigned:
        print(
            f"[WARN] {len(unassigned)} NASA files unassigned to any battery split. "
            "Update NASA_BATTERY_PATTERNS or NASA_BATTERY_RANGES.",
            file=sys.stderr,
        )
    for split, files in result.items():
        print(f"[Split]  NASA {split:5s}: {len(files):4d} cycle files")
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# SCALER FITTING  (train data only — never touch val/test)
# ═══════════════════════════════════════════════════════════════════════════════

def fit_scalers(
    train_files: list[Path],
    soh_map: dict[str, float],
) -> tuple[StandardScaler, StandardScaler]:
    """
    Fit one StandardScaler for input features and one for the Temperature target.
    Both are fitted exclusively on discharge cycles from the training split.
    cycle_index is given placeholder uniform values [0,1] during fitting;
    the scale is correct because the actual per-dataset values are also [0,1].
    """
    feat_rows: list[np.ndarray] = []
    temp_rows: list[np.ndarray] = []

    valid_files = [
        f for f in sorted(train_files)
        if _cycle_id(f) in soh_map
    ]
    n = len(valid_files)
    if n == 0:
        raise RuntimeError(
            "No valid training discharge cycles found. "
            "Check NASA_BATTERY_PATTERNS and that soh.csv exists."
        )

    for rank, f in enumerate(valid_files):
        df = _read_discharge_cycle(f)
        if df is None:
            continue
        df["cycle_index"] = rank / max(n - 1, 1)
        feat_rows.append(df[FEATURE_COLS].values.astype(np.float32))
        temp_rows.append(df[["Temperature_measured"]].values.astype(np.float32))

    feat_scaler = StandardScaler().fit(np.vstack(feat_rows))
    temp_scaler = StandardScaler().fit(np.vstack(temp_rows))
    return feat_scaler, temp_scaler


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class BatteryDataset(Dataset):
    """
    Sliding-window dataset over preprocessed discharge cycle CSVs.

    Each sample is a tuple:
      x        : float32 tensor (SEQ_LEN, INPUT_DIM)   — input sequence
      y_soc    : float32 scalar  — SOC_ECM at step SEQ_LEN
      y_soh    : float32 scalar  — SOH for this cycle (constant)
      y_temp   : float32 scalar  — normalised Temperature_measured at step SEQ_LEN
    """

    def __init__(
        self,
        files: list[Path],
        soh_map: dict[str, float],
        feat_scaler: StandardScaler,
        temp_scaler: StandardScaler,
        dataset_label: str = "",
    ) -> None:
        self.samples: list[tuple[np.ndarray, float, float, float]] = []

        # Two passes: first collect valid DFs, then assign cycle_index by rank
        records: list[tuple[pd.DataFrame, float]] = []
        for f in sorted(files):
            cid = _cycle_id(f)
            soh = soh_map.get(cid)
            if soh is None or np.isnan(soh):
                continue
            df = _read_discharge_cycle(f)
            if df is None or len(df) <= SEQ_LEN:
                continue
            records.append((df, float(soh)))

        n_valid = len(records)
        n_samples = 0
        for rank, (df, soh) in enumerate(records):
            df = df.copy()
            df["cycle_index"] = rank / max(n_valid - 1, 1)

            feats = feat_scaler.transform(
                df[FEATURE_COLS].values.astype(np.float32)
            )
            soc_arr  = df["SOC_ECM"].values.astype(np.float32)
            soh_arr  = np.full(len(df), soh, dtype=np.float32)
            temp_arr = temp_scaler.transform(
                df[["Temperature_measured"]].values.astype(np.float32)
            ).ravel()

            for i in range(len(df) - SEQ_LEN):
                self.samples.append((
                    feats[i : i + SEQ_LEN],
                    soc_arr[i + SEQ_LEN],
                    soh_arr[i + SEQ_LEN],
                    temp_arr[i + SEQ_LEN],
                ))
            n_samples += len(df) - SEQ_LEN

        label = f" [{dataset_label}]" if dataset_label else ""
        print(
            f"[Dataset{label}]  {n_valid:4d} discharge cycles  "
            f"→ {len(self.samples):,} sequence samples"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        x, y_soc, y_soh, y_temp = self.samples[idx]
        return (
            torch.tensor(x,     dtype=torch.float32),
            torch.tensor(y_soc, dtype=torch.float32),
            torch.tensor(y_soh, dtype=torch.float32),
            torch.tensor(y_temp,dtype=torch.float32),
        )


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL  (identical architecture to notebook; only input_dim changes)
# ═══════════════════════════════════════════════════════════════════════════════

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class BatteryTransformer(nn.Module):
    """
    Encoder-Decoder Transformer for multi-target battery state estimation.
    Three learned query tokens decode into SOC, SOH, and Temperature heads.
    Each head produces (mu, log_var) for Gaussian NLL training.
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        d_model: int = D_MODEL,
        nhead: int = N_HEADS,
        num_layers: int = N_LAYERS,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.input_proj  = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=256, dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=256, dropout=dropout, batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)

        # One query token per target: [SOC, SOH, Temperature]
        self.query_embed = nn.Parameter(torch.randn(1, 3, d_model))

        self.soc_mu_head       = nn.Linear(d_model, 1)
        self.soc_logvar_head   = nn.Linear(d_model, 1)
        self.soh_mu_head       = nn.Linear(d_model, 1)
        self.soh_logvar_head   = nn.Linear(d_model, 1)
        self.temp_mu_head      = nn.Linear(d_model, 1)
        self.temp_logvar_head  = nn.Linear(d_model, 1)

        for head in (self.soc_logvar_head, self.soh_logvar_head, self.temp_logvar_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, x: torch.Tensor):
        B = x.size(0)
        x = self.pos_encoder(self.input_proj(x))
        memory = self.encoder(x)

        queries = self.query_embed.expand(B, -1, -1)
        decoded = self.decoder(queries, memory)       # (B, 3, d_model)

        soc_feat, soh_feat, temp_feat = (
            decoded[:, 0, :], decoded[:, 1, :], decoded[:, 2, :]
        )

        soc  = torch.cat([self.soc_mu_head(soc_feat),
                          self.soc_logvar_head(soc_feat.detach())],  dim=1)
        soh  = torch.cat([self.soh_mu_head(soh_feat),
                          self.soh_logvar_head(soh_feat.detach())],  dim=1)
        temp = torch.cat([self.temp_mu_head(temp_feat),
                          self.temp_logvar_head(temp_feat.detach())], dim=1)
        return soc, soh, temp


# ═══════════════════════════════════════════════════════════════════════════════
# LOSS  +  METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def gaussian_nll(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Gaussian negative log-likelihood with log-variance regularisation.
    pred: (B, 2) — columns are [mu, log_var]
    """
    mu, log_var = pred[:, 0], torch.clamp(pred[:, 1], -2.0, 2.0)
    precision = torch.exp(-log_var)
    loss = 0.5 * (precision * (target - mu) ** 2 + log_var)
    loss = loss + 0.01 * log_var ** 2   # regularise log_var toward 0
    return loss.mean()


def combined_loss(
    soc_pred, y_soc,
    soh_pred, y_soh,
    temp_pred, y_temp,
) -> torch.Tensor:
    return (
        gaussian_nll(soc_pred,  y_soc)
        + 0.5 * gaussian_nll(soh_pred,  y_soh)
        + 1.5 * gaussian_nll(temp_pred, y_temp)
    )


def _compute_metrics(true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "r2":   float(r2_score(true, pred)),
        "mae":  float(mean_absolute_error(true, pred)),
        "rmse": float(np.sqrt(mean_squared_error(true, pred))),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATION  (shared by val loop and final test)
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    temp_scaler: StandardScaler,
) -> dict:
    """
    Run one full pass over loader. Returns loss and per-target metrics.
    Temperature predictions are denormalised before computing metrics.
    """
    model.eval()
    total_loss = 0.0
    soc_t,  soc_p  = [], []
    soh_t,  soh_p  = [], []
    temp_t, temp_p = [], []

    with torch.no_grad():
        for x, y_soc, y_soh, y_temp in loader:
            x, y_soc, y_soh, y_temp = (
                t.to(device) for t in (x, y_soc, y_soh, y_temp)
            )
            sp, shp, tp = model(x)
            sp  = torch.nan_to_num(sp)
            shp = torch.nan_to_num(shp)
            tp  = torch.nan_to_num(tp)
            total_loss += combined_loss(sp, y_soc, shp, y_soh, tp, y_temp).item()

            soc_t.extend(y_soc.cpu().numpy());  soc_p.extend(sp[:,0].cpu().numpy())
            soh_t.extend(y_soh.cpu().numpy());  soh_p.extend(shp[:,0].cpu().numpy())
            temp_t.extend(y_temp.cpu().numpy()); temp_p.extend(tp[:,0].cpu().numpy())

    # Denormalise temperature for interpretable metrics
    inv = lambda arr: temp_scaler.inverse_transform(
        np.array(arr).reshape(-1, 1)
    ).ravel()

    return {
        "loss": total_loss / len(loader),
        "soc":  _compute_metrics(np.array(soc_t),  np.array(soc_p)),
        "soh":  _compute_metrics(np.array(soh_t),  np.array(soh_p)),
        "temp": _compute_metrics(inv(temp_t),       inv(temp_p)),
    }


def _print_metrics(label: str, m: dict) -> None:
    print(f"\n  {label}")
    print(f"  {'':18s}  {'R²':>8}  {'MAE':>8}  {'RMSE':>8}")
    print(f"  {'-'*50}")
    for name, k in [("SOC", "soc"), ("SOH", "soh"), ("Temperature (°C)", "temp")]:
        print(
            f"  {name:18s}  "
            f"{m[k]['r2']:>8.4f}  {m[k]['mae']:>8.4f}  {m[k]['rmse']:>8.4f}"
        )


_IS_TTY = sys.stdout.isatty()


def _step_banner(n: int, total: int, desc: str) -> None:
    """Print a clearly visible header for each major pipeline step."""
    bar = "━" * 60
    print(f"\n{bar}")
    print(f"  STEP {n} / {total}  ─  {desc}")
    print(f"{bar}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Battery Transformer — fresh training on NASA + CALCE.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--nasa-dir",  default="./processed/processed_final",
                   help="Processed NASA final cycle directory.")
    p.add_argument("--nasa-soh",  default="./processed/soh.csv",
                   help="NASA soh.csv path.")
    p.add_argument("--calce-dir", default="./processed_calce/processed_final",
                   help="Processed CALCE final cycle directory.")
    p.add_argument("--calce-soh", default="./processed_calce/soh.csv",
                   help="CALCE soh.csv path.")
    p.add_argument("--save",      default=str(SAVE_PATH),
                   help="Path to save best model weights.")
    p.add_argument("--no-cuda",   action="store_true",
                   help="Disable CUDA even if available.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    save_path    = Path(args.save)
    nasa_dir     = Path(args.nasa_dir)
    nasa_soh_csv = Path(args.nasa_soh)
    calce_dir    = Path(args.calce_dir)
    calce_soh_csv= Path(args.calce_soh)

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu"
    )
    print(f"Device: {device}")

    # ── STEP 1: Collect files ───────────────────────────────────────────────
    _step_banner(1, 7, "Collecting data files")
    if not nasa_dir.exists():
        sys.exit(f"[ERROR] NASA cycle directory not found: {nasa_dir}")
    if not calce_dir.exists():
        sys.exit(f"[ERROR] CALCE cycle directory not found: {calce_dir}")

    nasa_files  = sorted(nasa_dir.glob("cycle_*.csv"))
    calce_files = sorted(calce_dir.glob("cycle_*.csv"))
    print(f"  NASA  cycle files : {len(nasa_files):,}")
    print(f"  CALCE cycle files : {len(calce_files):,}")

    # ── STEP 2: Battery-identity split ──────────────────────────────────────
    _step_banner(2, 7, "Assigning NASA files to train / val / test by battery ID")
    nasa_split = _assign_nasa_split(nasa_files)
    train_files     = nasa_split["train"]
    val_files       = nasa_split["val"]
    nasa_test_files = nasa_split["test"]

    if not train_files:
        sys.exit(
            "[ERROR] No training files assigned. "
            "Update NASA_BATTERY_PATTERNS or NASA_BATTERY_RANGES at the top of train.py."
        )
    print(f"  Train files : {len(train_files):,}")
    print(f"  Val files   : {len(val_files):,}")
    print(f"  Test files  : {len(nasa_test_files):,}  (NASA)  +  "
          f"{len(calce_files):,}  (CALCE, all → test)")

    # ── STEP 3: Load SOH maps ───────────────────────────────────────────────
    _step_banner(3, 7, "Loading SOH maps from soh.csv files")
    nasa_soh_map  = _load_soh_map(nasa_soh_csv)
    calce_soh_map = _load_soh_map(calce_soh_csv)
    print(f"  NASA  SOH map : {len(nasa_soh_map):,} cycle entries")
    print(f"  CALCE SOH map : {len(calce_soh_map):,} cycle entries")

    # ── STEP 4: Fit scalers ─────────────────────────────────────────────────
    _step_banner(4, 7, "Fitting StandardScalers on training data only (features + temperature)")
    feat_scaler, temp_scaler = fit_scalers(train_files, nasa_soh_map)
    print("  Feature scaler : fitted")
    print("  Temp scaler    : fitted")

    # ── STEP 5: Build datasets ──────────────────────────────────────────────
    _step_banner(5, 7, "Building sliding-window datasets (seq_len=64)")
    train_ds      = BatteryDataset(train_files,     nasa_soh_map,  feat_scaler, temp_scaler, "train")
    val_ds        = BatteryDataset(val_files,        nasa_soh_map,  feat_scaler, temp_scaler, "val")
    nasa_test_ds  = BatteryDataset(nasa_test_files,  nasa_soh_map,  feat_scaler, temp_scaler, "NASA test")
    calce_test_ds = BatteryDataset(calce_files,      calce_soh_map, feat_scaler, temp_scaler, "CALCE test")

    if len(train_ds) == 0:
        sys.exit("[ERROR] Training dataset is empty after filtering.")
    if len(val_ds) == 0:
        sys.exit("[ERROR] Validation dataset is empty after filtering.")

    train_loader     = DataLoader(train_ds,     batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader       = DataLoader(val_ds,       batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    nasa_test_loader = DataLoader(nasa_test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    calce_loader     = DataLoader(calce_test_ds,batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── STEP 6: Initialise model ────────────────────────────────────────────
    _step_banner(6, 7, "Initialising BatteryTransformer (fresh weights — no checkpoint)")
    model = BatteryTransformer(input_dim=INPUT_DIM).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Architecture : d_model={D_MODEL}  nhead={N_HEADS}  "
          f"num_layers={N_LAYERS}  seq_len={SEQ_LEN}  input_dim={INPUT_DIM}")
    print(f"  Parameters   : {total_params:,} trainable")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=3, factor=0.5, verbose=False
    )

    # ── STEP 7: Train ──────────────────────────────────────────────────────
    _step_banner(7, 7, f"Training  (max {MAX_EPOCHS} epochs, patience={PATIENCE})")
    print(f"  Checkpoint will be saved to: {save_path}\n")

    best_val_loss    = float("inf")
    patience_counter = 0
    n_train_batches  = len(train_loader)
    n_val_batches    = len(val_loader)

    for epoch in range(1, MAX_EPOCHS + 1):
        # ── Epoch header ─────────────────────────────────────────────────
        print(f"  {'─'*56}")
        print(f"  Epoch {epoch:3d} / {MAX_EPOCHS}"
              f"   patience {patience_counter}/{PATIENCE}"
              f"   best_val {best_val_loss:.4f}")
        print(f"  {'─'*56}")

        # ── Train steps ──────────────────────────────────────────────────
        model.train()
        epoch_loss = 0.0
        for step, (x, y_soc, y_soh, y_temp) in enumerate(train_loader, 1):
            x, y_soc, y_soh, y_temp = (t.to(device) for t in (x, y_soc, y_soh, y_temp))
            optimizer.zero_grad()
            sp, shp, tp = model(x)
            loss = combined_loss(sp, y_soc, shp, y_soh, tp, y_temp)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

            avg_so_far = epoch_loss / step
            msg = (
                f"  [TRAIN]  step {step:>{len(str(n_train_batches))}d}"
                f" / {n_train_batches}"
                f"   batch_loss={loss.item():>8.4f}"
                f"   running_avg={avg_so_far:>8.4f}"
            )
            if _IS_TTY:
                print(msg, end="\r", flush=True)
            else:
                print(msg, flush=True)

        train_loss = epoch_loss / n_train_batches
        # Clear the \r line and print final train summary
        print(
            f"  [TRAIN]  {n_train_batches}/{n_train_batches} steps done"
            f"   avg_loss={train_loss:>8.4f}"
            + (" " * 30 if _IS_TTY else "")
        )

        # ── Validation steps ──────────────────────────────────────────────
        print(f"  [VAL]    running {n_val_batches} validation batches …",
              flush=True)
        vm = evaluate(model, val_loader, device, temp_scaler)
        val_loss = vm["loss"]
        print(f"  [VAL]    {n_val_batches}/{n_val_batches} batches done"
              f"   val_loss={val_loss:>8.4f}")

        # ── Epoch results ─────────────────────────────────────────────────
        scheduler.step(val_loss)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
            ckpt_note = "  ✓ new best — checkpoint saved"
        else:
            patience_counter += 1
            ckpt_note = f"  no improvement  (patience {patience_counter}/{PATIENCE})"

        print(f"\n  Epoch {epoch} results:")
        print(f"    train_loss  = {train_loss:.6f}")
        print(f"    val_loss    = {val_loss:.6f}")
        print(f"    SOC  R²     = {vm['soc']['r2']:.4f}"
              f"   MAE={vm['soc']['mae']:.4f}")
        print(f"    SOH  R²     = {vm['soh']['r2']:.4f}"
              f"   MAE={vm['soh']['mae']:.4f}")
        print(f"    TEMP R²     = {vm['temp']['r2']:.4f}"
              f"   MAE={vm['temp']['mae']:.4f}  (°C)")
        print(f"    {ckpt_note}")

        if patience_counter >= PATIENCE:
            print(f"\n  Early stopping triggered at epoch {epoch}.")
            break

    # ── Test evaluation — best model, test set ONLY touched here ───────────
    print(f"\n  Loading best checkpoint from: {save_path}")
    model.load_state_dict(torch.load(save_path, map_location=device))

    print(f"  [TEST]   evaluating NASA test set (B0018) …")
    nasa_test_m  = evaluate(model, nasa_test_loader, device, temp_scaler)
    print(f"  [TEST]   evaluating CALCE test set …")
    calce_test_m = evaluate(model, calce_loader,     device, temp_scaler)

    # Combined: collect raw predictions from both test sets
    def _raw_preds(loader):
        model.eval()
        st, sp_, sht, shp_, tt, tp_ = [], [], [], [], [], []
        with torch.no_grad():
            for x, y_soc, y_soh, y_temp in loader:
                x = x.to(device)
                sop, shp, tmp = model(x)
                sop = torch.nan_to_num(sop); shp = torch.nan_to_num(shp); tmp = torch.nan_to_num(tmp)
                st.extend(y_soc.numpy());    sp_.extend(sop[:,0].cpu().numpy())
                sht.extend(y_soh.numpy());   shp_.extend(shp[:,0].cpu().numpy())
                tt.extend(y_temp.numpy());   tp_.extend(tmp[:,0].cpu().numpy())
        inv = lambda a: temp_scaler.inverse_transform(
            np.array(a).reshape(-1,1)).ravel()
        return (np.array(st), np.array(sp_),
                np.array(sht), np.array(shp_),
                inv(tt), inv(tp_))

    st1,sp1,sht1,shp1,tt1,tp1 = _raw_preds(nasa_test_loader)
    st2,sp2,sht2,shp2,tt2,tp2 = _raw_preds(calce_loader)
    combined_m = {
        "soc":  _compute_metrics(np.concatenate([st1, st2]),  np.concatenate([sp1, sp2])),
        "soh":  _compute_metrics(np.concatenate([sht1,sht2]), np.concatenate([shp1,shp2])),
        "temp": _compute_metrics(np.concatenate([tt1, tt2]),  np.concatenate([tp1, tp2])),
    }

    print("\n" + "═" * 55)
    print("  FINAL TEST METRICS  (best model by val loss)")
    print("═" * 55)
    _print_metrics("NASA test — B0018",             nasa_test_m)
    _print_metrics("CALCE test — cross-dataset",    calce_test_m)
    _print_metrics("Combined test (NASA + CALCE)",  combined_m)
    print("\n" + "═" * 55)


if __name__ == "__main__":
    main()
