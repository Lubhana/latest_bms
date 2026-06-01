#!/usr/bin/env python3
"""
Battery preprocessing pipeline — NASA and CALCE (CX2_4) datasets.

Fixes from notebooks:
  1. ECM runs on ALL discharge cycles (not just cycles[0])
  2. OCV polynomial fitted across 20+ cycles before ECM runs
  3. R0 estimated from voltage step per cycle (not hardcoded 0.02)
  4. Single Q_rated derived from data max discharge capacity
  5. dV_dt / dT_dt NaN on first row filled with 0
  6. OCV polynomial fitted from binned data across multiple cycles
  7. Explicit saves at every stage

Usage:
  python preprocess.py --dataset nasa  --data-dir ./NASA        --output-dir ./processed
  python preprocess.py --dataset calce --data-dir ./CX2_4/source_data --output-dir ./processed
"""

import argparse
import glob
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

# ══════════════════════════════════════════════════════════════════
# Shared data container
# ══════════════════════════════════════════════════════════════════

@dataclass
class CycleRecord:
    """One charge or discharge half-cycle, in common schema."""
    cycle_id: str
    df: pd.DataFrame  # columns: Voltage_measured, Current_measured,
                      #          Temperature_measured (may be NaN), Time


# ══════════════════════════════════════════════════════════════════
# Dataset adapters
# ══════════════════════════════════════════════════════════════════

class NASAAdapter:
    """
    One CSV file = one cycle.
    Columns already in target schema:
      Voltage_measured, Current_measured, Temperature_measured, Time
    NASA convention: discharge current is NEGATIVE.
    """

    _REQUIRED     = {"time", "current_measured"}
    _MIN_ROWS     = 50     # skip very short files (rest / transition segments)
    _MIN_CURRENT  = 0.1    # A — |mean(I)| below this = rest/EIS, skip

    def load(self, data_dir: str, max_cycles: Optional[int] = None) -> List[CycleRecord]:
        files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
        records, skipped = [], 0
        for f in files:
            if max_cycles and len(records) >= max_cycles:
                break
            try:
                df = pd.read_csv(f)
                cols_lower = set(df.columns.str.strip().str.lower())
                if not self._REQUIRED.issubset(cols_lower) or len(df) < self._MIN_ROWS:
                    skipped += 1
                    continue
                df.columns = df.columns.str.strip()
                # Skip rest / EIS cycles that have negligible current
                if abs(df["Current_measured"].mean()) < self._MIN_CURRENT:
                    skipped += 1
                    continue
                keep = [c for c in
                        ["Voltage_measured", "Current_measured",
                         "Temperature_measured", "Time"]
                        if c in df.columns]
                records.append(CycleRecord(Path(f).stem, df[keep].copy()))
            except Exception:
                skipped += 1
        n = len(records)
        cap = f" (capped at {max_cycles})" if max_cycles else ""
        print(f"[NASA]  {n} valid cycles{cap}, {skipped} skipped from {len(files)} files.")
        return records


class CALCEAdapter:
    """
    Arbin .txt files (tab-separated, columns: Time, mV, mA, Temperature, …)
    OR standard Arbin Excel files (.xlsx, columns: Cycle_Index, Voltage(V),
    Current(A), Test_Time(s), Temperature(°C)).

    Format is detected automatically.
    Discharge convention: current is NEGATIVE (same as NASA).
    """

    _DISCHARGE_THRESH_A = 0.05   # |I| < threshold → rest (ignored)
    _MIN_SEGMENT_ROWS   = 5      # discard segments shorter than this

    def load(self, data_dir: str) -> List[CycleRecord]:
        txt_files  = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
        xlsx_files = sorted(glob.glob(os.path.join(data_dir, "*.xlsx")))
        csv_files  = sorted(glob.glob(os.path.join(data_dir, "*.csv")))

        records: List[CycleRecord] = []
        global_idx = 0

        all_files = txt_files + xlsx_files + csv_files
        skipped = 0
        for f in all_files:
            try:
                segs = (self._load_xlsx(f) if f.endswith(".xlsx")
                        else self._load_txt(f))
                for seg in segs:
                    records.append(CycleRecord(f"{global_idx:05d}", seg))
                    global_idx += 1
            except Exception as e:
                skipped += 1
                print(f"[WARN] {Path(f).name}: {e}")

        n = len(records)
        print(f"[CALCE] {n} half-cycles from {len(all_files) - skipped} files "
              f"({skipped} skipped).")

        # CX2_4: merge thermocouple data from a separate Temperature/ subfolder
        temp_dir = Path(data_dir) / "Temperature"
        if temp_dir.is_dir():
            temp_files = (sorted(temp_dir.glob("*.xlsx")) +
                          sorted(temp_dir.glob("*.txt")))
            t_all, T_all = [], []
            for tf in temp_files:
                try:
                    tdf = (pd.read_excel(tf) if str(tf).endswith(".xlsx")
                           else pd.read_csv(tf, sep="\t"))
                    # Accept any column whose name contains "time" or "temp"
                    t_col = next((c for c in tdf.columns
                                  if "time" in c.lower()), None)
                    T_col = next((c for c in tdf.columns
                                  if "temp" in c.lower()), None)
                    if t_col and T_col:
                        t_all.append(tdf[t_col].values)
                        T_all.append(tdf[T_col].values)
                except Exception as e:
                    print(f"[WARN] Temperature file {tf.name}: {e}")

            if t_all:
                lookup = pd.DataFrame({
                    "time": np.concatenate(t_all),
                    "Temperature_measured": np.concatenate(T_all),
                }).dropna().sort_values("time").reset_index(drop=True)

                for rec in records:
                    df = rec.df
                    if "Temperature_measured" not in df.columns or \
                            df["Temperature_measured"].isna().all():
                        offset = df.attrs.get("time_offset", 0.0)
                        left = df.sort_values("Time").copy()
                        left["_abs_time"] = left["Time"] + offset
                        merged = pd.merge_asof(
                            left,
                            lookup,
                            left_on="_abs_time", right_on="time",
                            direction="nearest",
                        )
                        df["Temperature_measured"] = \
                            merged["Temperature_measured"].values
                print(f"[CALCE] Temperature merged from {len(temp_files)} "
                      f"file(s) in {temp_dir}.")

        return records

    # ── Format-specific loaders ──────────────────────────────────

    def _load_txt(self, f: str) -> List[pd.DataFrame]:
        """Arbin .txt (mV / mA, Discharge count column)."""
        df = pd.read_csv(f, sep="\t")
        if "mV" not in df.columns or "mA" not in df.columns:
            return []

        raw = pd.DataFrame({
            "Time":                 df["Time"].values,
            "Voltage_measured":     df["mV"].values / 1000.0,
            "Current_measured":     df["mA"].values / 1000.0,
            "Temperature_measured": df["Temperature"].values
                                    if "Temperature" in df.columns else np.nan,
        })

        # Prefer Discharge count column to split into discharge segments
        if "Discharge count" in df.columns:
            segs = []
            for dc, grp in df.groupby("Discharge count"):
                if dc == 0:
                    continue
                # within this count group, take only negative-current rows
                mask = grp["mA"].values < -(self._DISCHARGE_THRESH_A * 1000)
                idx  = grp.index[mask]
                if len(idx) < self._MIN_SEGMENT_ROWS:
                    continue
                seg = raw.loc[idx].copy().reset_index(drop=True)
                seg.attrs["time_offset"] = float(seg["Time"].iloc[0])
                seg["Time"] = seg["Time"] - seg["Time"].iloc[0]
                segs.append(seg)
            # Also split charge rows using Charge count
            if "Charge count" in df.columns:
                for cc, grp in df.groupby("Charge count"):
                    if cc == 0:
                        continue
                    mask = grp["mA"].values > (self._DISCHARGE_THRESH_A * 1000)
                    idx  = grp.index[mask]
                    if len(idx) < self._MIN_SEGMENT_ROWS:
                        continue
                    seg = raw.loc[idx].copy().reset_index(drop=True)
                    seg.attrs["time_offset"] = float(seg["Time"].iloc[0])
                    seg["Time"] = seg["Time"] - seg["Time"].iloc[0]
                    segs.append(seg)
            if segs:
                return segs

        # Fallback: split by current sign
        return self._split_by_current_sign(raw)

    def _load_xlsx(self, f: str) -> List[pd.DataFrame]:
        """Standard Arbin Excel export: Cycle_Index, Voltage(V), Current(A),
        Test_Time(s), Temperature(°C)."""
        try:
            df = pd.read_excel(f)
        except Exception:
            return []

        # Flexible column detection
        col_map = {}
        for col in df.columns:
            cl = col.lower().strip()
            if "cycle" in cl and "index" in cl:
                col_map["Cycle_Index"] = col
            elif cl in ("voltage(v)", "voltage_v", "voltage"):
                col_map["Voltage_measured"] = col
            elif cl in ("current(a)", "current_a", "current"):
                col_map["Current_measured"] = col
            elif "test_time" in cl or "time(s)" in cl:
                col_map["Time"] = col
            elif "temperature" in cl:
                col_map["Temperature_measured"] = col

        required = {"Cycle_Index", "Voltage_measured", "Current_measured", "Time"}
        if not required.issubset(col_map):
            return []

        df = df.rename(columns={v: k for k, v in col_map.items()})
        if "Temperature_measured" not in df.columns:
            df["Temperature_measured"] = np.nan

        segs = []
        for cycle_idx, grp in df.groupby("Cycle_Index"):
            grp = grp.copy().reset_index(drop=True)
            seg = grp[["Voltage_measured", "Current_measured",
                        "Temperature_measured", "Time"]].copy()
            seg.attrs["time_offset"] = float(seg["Time"].iloc[0])
            seg["Time"] = seg["Time"] - seg["Time"].iloc[0]
            if len(seg) >= self._MIN_SEGMENT_ROWS:
                segs.append(seg)
        return segs

    def _split_by_current_sign(self, raw: pd.DataFrame) -> List[pd.DataFrame]:
        """Generic fallback: split into charge/discharge runs by current sign."""
        I = raw["Current_measured"].values
        thr = self._DISCHARGE_THRESH_A
        label = np.where(I > thr, 1, np.where(I < -thr, -1, 0))

        segs, start, n = [], 0, len(label)
        for i in range(1, n + 1):
            if i == n or label[i] != label[start]:
                if label[start] != 0 and (i - start) >= self._MIN_SEGMENT_ROWS:
                    seg = raw.iloc[start:i].copy().reset_index(drop=True)
                    seg.attrs["time_offset"] = float(seg["Time"].iloc[0])
                    seg["Time"] = seg["Time"] - seg["Time"].iloc[0]
                    segs.append(seg)
                start = i
        return segs


# ══════════════════════════════════════════════════════════════════
# Stage 1 — Resample to 1 s, compute derivatives
# ══════════════════════════════════════════════════════════════════

def stage1_resample(
    records: List[CycleRecord],
    out_dir: Path,
) -> List[Tuple[str, pd.DataFrame]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: List[Tuple[str, pd.DataFrame]] = []

    for rec in records:
        df = rec.df.dropna(subset=["Voltage_measured", "Current_measured"])
        if len(df) < 5:
            continue

        df = df.sort_values("Time").reset_index(drop=True)
        df["_td"] = pd.to_timedelta(df["Time"], unit="s")
        df = df.set_index("_td")

        # Resample numeric columns to 1 s grid
        numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        df = df[numeric].resample("1s").mean().interpolate()

        df["Time_uniform"] = df.index.total_seconds()

        # Bug #5: fillna(0) on first row of derivatives
        df["dV_dt"] = df["Voltage_measured"].diff().fillna(0)
        if "Temperature_measured" in df.columns:
            df["dT_dt"] = df["Temperature_measured"].diff().fillna(0)
        else:
            df["Temperature_measured"] = np.nan
            df["dT_dt"] = 0.0

        df["power"] = df["Voltage_measured"] * df["Current_measured"]

        df = df.reset_index(drop=True)

        # Mode: discharge if mean current is negative (NASA convention)
        df["mode"] = "discharge" if df["Current_measured"].mean() < 0 else "charge"

        out_path = out_dir / f"{rec.cycle_id}_common.csv"
        df.to_csv(out_path, index=False)
        results.append((rec.cycle_id, df))

    n_disc = sum(1 for _, d in results if d["mode"].iloc[0] == "discharge")
    n_chrg = len(results) - n_disc
    print(f"[Stage 1] {len(results)} cycles → {out_dir}  "
          f"(discharge={n_disc}, charge={n_chrg})")
    return results


# ══════════════════════════════════════════════════════════════════
# Stage 2 — Coulomb-counting SOC + SOH
# ══════════════════════════════════════════════════════════════════

def _derive_q_rated(common: List[Tuple[str, pd.DataFrame]]) -> float:
    """
    Bug #4: derive rated capacity from data (max measured discharge capacity).
    Uses the 95th-percentile of per-cycle discharge capacities to avoid
    outlier inflation while capturing the true peak capacity.
    """
    caps = []
    for _, df in common:
        if df["mode"].iloc[0] != "discharge":
            continue
        I_neg = df["Current_measured"][df["Current_measured"] < 0]
        if len(I_neg) < 5:
            continue
        caps.append(-float(I_neg.sum()) / 3600.0)   # Ah, DT = 1 s

    if not caps:
        raise RuntimeError("No valid discharge cycles found — cannot derive Q_rated.")

    q = float(np.percentile(caps, 95))
    print(f"[Stage 2] Q_rated = {q:.4f} Ah  "
          f"(95th-pctile of {len(caps)} discharge cycles; "
          f"max = {max(caps):.4f} Ah)")
    return q


def stage2_soc_soh(
    common: List[Tuple[str, pd.DataFrame]],
    out_dir: Path,
    Q_rated: float,
) -> Tuple[List[Tuple[str, pd.DataFrame]], pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    DT = 1.0

    soc_cycles: List[Tuple[str, pd.DataFrame]] = []
    soh_records = []
    disc_idx = 0

    for cycle_id, df in common:
        df = df.copy()
        mode = df["mode"].iloc[0]
        I = df["Current_measured"]

        # Coulomb counting — start full for discharge, empty for charge
        SOC0 = 1.0 if mode == "discharge" else 0.0
        df["SOC"] = (SOC0 + I.cumsum() * DT / (Q_rated * 3600)).clip(0.0, 1.0)

        out_path = out_dir / f"{cycle_id}_soc.csv"
        df.to_csv(out_path, index=False)
        soc_cycles.append((cycle_id, df))

        if mode == "discharge":
            I_neg = I[I < 0]
            cap = -float(I_neg.sum()) * DT / 3600 if len(I_neg) > 0 else 0.0
            soh_records.append({
                "cycle_id":      cycle_id,
                "capacity_ah":   cap,
            })
            disc_idx += 1

    soh_df = pd.DataFrame(soh_records)
    if not soh_df.empty:
        soh_df["SOH"] = (soh_df["capacity_ah"] / Q_rated).clip(0.0, 1.05)

    soh_out = out_dir.parent / "soh.csv"
    soh_df.to_csv(soh_out, index=False)

    if not soh_df.empty:
        print(f"[Stage 2] {disc_idx} discharge cycles, "
              f"SOH=[{soh_df['SOH'].min():.3f}, {soh_df['SOH'].max():.3f}]")
    print(f"[Stage 2] {len(soc_cycles)} cycles → {out_dir}")
    return soc_cycles, soh_df


# ══════════════════════════════════════════════════════════════════
# Stage 3 — OCV polynomial + ECM on all discharge cycles
# ══════════════════════════════════════════════════════════════════

def fit_ocv_polynomial(
    soc_cycles: List[Tuple[str, pd.DataFrame]],
    deg: int = 5,
    target_n: int = 30,
) -> np.poly1d:
    """
    Bug #6: fit OCV–SOC polynomial across multiple discharge cycles.
    Samples evenly from early, mid, and late life to capture aging effects.
    Bins voltage at each SOC level to suppress noise before fitting.
    """
    discharge = [(cid, df) for cid, df in soc_cycles
                 if df["mode"].iloc[0] == "discharge"]
    n = len(discharge)
    if n == 0:
        raise RuntimeError("No discharge cycles for OCV fitting.")

    # Sample evenly across cycle life
    step = max(1, n // target_n)
    selected = discharge[::step][:target_n]

    all_soc: List[np.ndarray] = []
    all_v:   List[np.ndarray] = []
    for _, df in selected:
        soc = df["SOC"].values
        v   = df["Voltage_measured"].values
        mask = (soc > 0.05) & (soc < 0.97)
        if mask.sum() > 5:
            all_soc.append(soc[mask])
            all_v.append(v[mask])

    if not all_soc:
        raise RuntimeError("Not enough valid SOC/voltage data for OCV fitting.")

    soc_cat = np.concatenate(all_soc)
    v_cat   = np.concatenate(all_v)

    # Bin into 80 SOC slots to suppress per-sample noise
    bins = np.linspace(0.05, 0.97, 80)
    soc_c, v_c = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        idx = (soc_cat >= lo) & (soc_cat < hi)
        if idx.sum() > 5:
            soc_c.append(float(np.mean(soc_cat[idx])))
            v_c.append(float(np.mean(v_cat[idx])))

    if len(soc_c) <= deg:
        raise RuntimeError("Too few OCV bins to fit polynomial.")

    coeffs = np.polyfit(soc_c, v_c, deg=deg)
    poly   = np.poly1d(coeffs)
    print(f"[Stage 3] OCV poly (deg={deg}) from {len(selected)}/{n} discharge cycles, "
          f"{len(soc_c)} bins.  "
          f"OCV(SOC=1)={poly(1.0):.3f} V  OCV(SOC=0)={poly(0.0):.3f} V")
    return poly


def _estimate_r0(df: pd.DataFrame, n1: int = 5, n2: int = 50) -> float:
    """
    Bug #3: estimate R0 from the initial voltage step at discharge onset.
    Compares average voltage and current in a short early window vs a
    slightly later window, and divides ΔV / ΔI.
    """
    current = -df["Current_measured"].values   # positive during discharge
    voltage =  df["Voltage_measured"].values
    if len(current) <= n2:
        return 0.10                            # safe fallback

    I1 = float(np.mean(np.abs(current[:n1])))
    I2 = float(np.mean(np.abs(current[n1:n2])))
    V1 = float(np.mean(voltage[:n1]))
    V2 = float(np.mean(voltage[n1:n2]))
    dI = I2 - I1
    if abs(dI) < 1e-6:
        return 0.10
    r0 = abs((V1 - V2) / dI)
    return float(np.clip(r0, 0.005, 0.25))


class BatteryECM:
    """Single RC (Thevenin) equivalent-circuit model."""

    def __init__(
        self,
        Q: float,           # Ah
        R0: float,          # Ω  ohmic resistance
        R1: float,          # Ω  diffusion / charge-transfer resistance
        C1: float,          # F  RC time-constant capacitance
        dt: float,          # s  (1 after resampling)
        ocv_poly: np.poly1d,
        soc_init: float = 1.0,
    ):
        self.Q, self.R0, self.R1, self.C1 = Q, R0, R1, C1
        self.dt, self.ocv_poly = dt, ocv_poly
        self.SOC  = float(soc_init)
        self.V_RC = 0.0

    def step(self, I: float) -> Tuple[float, float, float, float]:
        
        """Advance one time step.  I > 0 means discharge current (A)."""
        self.SOC -= (I * self.dt) / (3600.0 * self.Q)
        self.SOC  = float(np.clip(self.SOC, 0.0, 1.0))

        alpha     = np.exp(-self.dt / (self.R1 * self.C1))
        self.V_RC = alpha * self.V_RC + self.R1 * (1.0 - alpha) * I

        OCV   = float(self.ocv_poly(self.SOC))
        V_ecm = OCV - I * self.R0 - self.V_RC
        return self.SOC, self.V_RC, OCV, V_ecm


# Columns that every output file must contain (BatteryDataset schema)
_FINAL_COLS = [
    "Voltage_measured", "Current_measured", "Temperature_measured",
    "Time_uniform", "dV_dt", "dT_dt", "power", "mode",
    "SOC", "SOC_ECM", "V_RC", "OCV_ECM", "V_ECM", "V_error",
]


def stage3_ecm(
    soc_cycles: List[Tuple[str, pd.DataFrame]],
    out_dir: Path,
    Q_rated: float,
    ocv_poly: np.poly1d,
    R1: float = 0.01,
    C1: float = 2000.0,
) -> None:
    """
    Bugs #1 / #2 / #3:
    Run ECM on ALL discharge cycles with:
      • fitted OCV polynomial (not placeholder)
      • R0 estimated per cycle from data (not hardcoded)
    Non-discharge cycles: ECM columns set to NaN.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    n_ecm = 0

    for cycle_id, df in soc_cycles:
        df   = df.copy()
        mode = df["mode"].iloc[0]

        if mode == "discharge":
            R0      = _estimate_r0(df)
            current = -df["Current_measured"].values   # positive
            voltage =  df["Voltage_measured"].values

            ecm = BatteryECM(
                Q=Q_rated, R0=R0, R1=R1, C1=C1, dt=1.0,
                ocv_poly=ocv_poly,
                soc_init=float(df["SOC"].iloc[0]),
            )

            soc_ecm, v_rc_lst, ocv_lst, v_ecm_lst = [], [], [], []
            for I_val in current:
                s, vrc, ocv, ve = ecm.step(float(I_val))
                soc_ecm.append(s);  v_rc_lst.append(vrc)
                ocv_lst.append(ocv); v_ecm_lst.append(ve)

            df["SOC_ECM"] = soc_ecm
            df["V_RC"]    = v_rc_lst
            df["OCV_ECM"] = ocv_lst
            df["V_ECM"]   = v_ecm_lst
            df["V_error"] = voltage - np.array(v_ecm_lst)
            n_ecm += 1
        else:
            for col in ["SOC_ECM", "V_RC", "OCV_ECM", "V_ECM", "V_error"]:
                df[col] = np.nan

        # Ensure all schema columns are present
        for col in _FINAL_COLS:
            if col not in df.columns:
                df[col] = np.nan

        out_path = out_dir / f"cycle_{cycle_id}.csv"
        df[_FINAL_COLS].to_csv(out_path, index=False)

    print(f"[Stage 3] ECM applied to {n_ecm} discharge cycles. "
          f"{len(soc_cycles)} files → {out_dir}")


# ══════════════════════════════════════════════════════════════════
# Validation report
# ══════════════════════════════════════════════════════════════════

def validate(final_dir: Path, soh_path: Path) -> None:
    files = sorted(final_dir.glob("cycle_*.csv"))
    if not files:
        print("[VALIDATE] No output cycle files found.")
        return

    n_disc = n_chrg = 0
    lengths: List[int] = []
    soc_lo_all: List[float] = []
    soc_hi_all: List[float] = []
    temp_lo_all: List[float] = []
    temp_hi_all: List[float] = []
    anomalies: List[str] = []

    for f in files:
        df = pd.read_csv(f)
        mode = df["mode"].iloc[0] if "mode" in df.columns else "unknown"
        if mode == "discharge":
            n_disc += 1
        else:
            n_chrg += 1

        lengths.append(len(df))

        if "SOC" in df.columns:
            lo, hi = float(df["SOC"].min()), float(df["SOC"].max())
            soc_lo_all.append(lo)
            soc_hi_all.append(hi)
            if hi > 1.01 or lo < -0.01:
                anomalies.append(f"{f.name}: SOC out of [0,1] "
                                 f"(min={lo:.3f}, max={hi:.3f})")

        if "Temperature_measured" in df.columns:
            t = df["Temperature_measured"].dropna()
            if len(t) > 0:
                temp_lo_all.append(float(t.min()))
                temp_hi_all.append(float(t.max()))

    soh_df: Optional[pd.DataFrame] = None
    if soh_path.exists():
        soh_df = pd.read_csv(soh_path)

    print()
    print("=" * 62)
    print("  VALIDATION REPORT")
    print("=" * 62)
    print(f"  Total cycle files  : {len(files)}")
    print(f"    Discharge        : {n_disc}")
    print(f"    Charge           : {n_chrg}")
    if lengths:
        print(f"  Sequence lengths   : min={min(lengths)}  "
              f"max={max(lengths)}  mean={np.mean(lengths):.0f}")
    if soc_lo_all:
        print(f"  SOC range          : [{min(soc_lo_all):.4f}, "
              f"{max(soc_hi_all):.4f}]")
    if temp_lo_all:
        print(f"  Temperature range  : [{min(temp_lo_all):.1f}, "
              f"{max(temp_hi_all):.1f}] °C")
    if soh_df is not None and not soh_df.empty:
        print(f"  SOH range          : [{soh_df['SOH'].min():.4f}, "
              f"{soh_df['SOH'].max():.4f}]")
        if float(soh_df["SOH"].max()) > 1.10:
            anomalies.append(f"SOH > 1.10  (max={soh_df['SOH'].max():.3f})")
        if float(soh_df["SOH"].min()) < 0.0:
            anomalies.append(f"SOH < 0  (min={soh_df['SOH'].min():.3f})")

    if anomalies:
        print(f"\n  ANOMALIES ({len(anomalies)}):")
        for a in anomalies:
            print(f"    ⚠  {a}")
    else:
        print("\n  No anomalies detected.")
    print("=" * 62)
    print()


# ══════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Battery preprocessing pipeline (NASA / CALCE).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset",    choices=["nasa", "calce"], required=True)
    parser.add_argument("--data-dir",   required=True,
                        help="Path to raw data directory.")
    parser.add_argument("--output-dir", required=True,
                        help="Root output directory (sub-dirs created automatically).")
    parser.add_argument("--ocv-deg",    type=int, default=5,
                        help="OCV polynomial degree.")
    parser.add_argument("--ocv-cycles", type=int, default=30,
                        help="Max discharge cycles used for OCV fitting.")
    parser.add_argument("--max-cycles", type=int, default=None,
                        help="NASA only: stop loading after this many valid cycles "
                             "(useful to process a single battery's worth of data).")
    args = parser.parse_args()

    out = Path(args.output_dir)

    # ── Load ──────────────────────────────────────────────────────
    if args.dataset == "nasa":
        adapter = NASAAdapter()
        records = adapter.load(args.data_dir, max_cycles=args.max_cycles)
    else:
        adapter = CALCEAdapter()
        records = adapter.load(args.data_dir)

    # ── Stage 1 ───────────────────────────────────────────────────
    common = stage1_resample(records, out / "processed_common")

    # ── Derive capacity (Bug #4) ───────────────────────────────────
    Q_rated = _derive_q_rated(common)

    # ── Stage 2 ───────────────────────────────────────────────────
    soc_cycles, soh_df = stage2_soc_soh(
        common, out / "processed_soc", Q_rated
    )

    # ── Fit OCV polynomial (Bugs #2 & #6) ─────────────────────────
    ocv_poly = fit_ocv_polynomial(
        soc_cycles, deg=args.ocv_deg, target_n=args.ocv_cycles
    )

    # ── Stage 3 (Bugs #1 & #3) ────────────────────────────────────
    stage3_ecm(soc_cycles, out / "processed_final", Q_rated, ocv_poly)

    # ── Validate ──────────────────────────────────────────────────
    validate(out / "processed_final", out / "soh.csv")


if __name__ == "__main__":
    main()
