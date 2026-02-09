import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt
import math



def is_holdout(s):
    if HOLDOUT_SHEET is not None:
        return s["sheet"] == HOLDOUT_SHEET
    return (s["substrate"] == HOLDOUT_SUBSTRATE) and (s["material"] == HOLDOUT_MATERIAL)


def make_windows_dirrec(gdf, seq_len, use_derivs=True):
    """
    Build DirRec 1-step windows for a single series.

    X window (T rows):
      if use_derivs: [y_scaled, dy, d2y, Cordura, Membrane, Au, Ag] -> (T, 7)
      else:          [y_scaled, Cordura, Membrane, Au, Ag]          -> (T, 5)

    Target y: Δy_scaled at window end (1-step ahead).
    """
    gdf = gdf.sort_values("N_cycles")
    y_vals = gdf["y_scaled"].to_numpy(np.float32)
    meta = gdf[["Cordura", "Membrane", "Au", "Ag"]].iloc[0].to_numpy(np.float32)

    if use_derivs:
        dy_vals  = gdf["dy"].to_numpy(np.float32)
        d2y_vals = gdf["d2y"].to_numpy(np.float32)

    X_list, y_list = [], []
    T = seq_len
    N = len(y_vals)

    for start in range(0, N - T):
        end = start + T
        if end >= N:
            break

        if use_derivs:
            window = np.column_stack([
                y_vals[start:end],
                dy_vals[start:end],
                d2y_vals[start:end],
                np.tile(meta, (T, 1))
            ]).astype(np.float32)  # (T,7)
        else:
            window = np.column_stack([
                y_vals[start:end],
                np.tile(meta, (T, 1))
            ]).astype(np.float32)  # (T,5)

        next_delta = y_vals[end] - y_vals[end - 1]
        X_list.append(window)
        y_list.append(next_delta)

    in_dim = 7 if use_derivs else 5
    X_all = np.stack(X_list, axis=0) if X_list else np.empty((0, T, in_dim), np.float32)
    y_all = np.array(y_list, dtype=np.float32) if y_list else np.empty((0,), np.float32)
    return X_all, y_all, in_dim


def check_array(name, arr):
    print(f"[Diag] {name} NaN:", np.isnan(arr).any(), "Inf:", np.isinf(arr).any())


def evaluate(loader, model, DEVICE, loss_fn):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            total += loss.item() * len(xb)
            n += len(xb)
    return total / max(1, n)


class Seq1StepDs(Dataset):
    def __init__(self, X, y_scaled):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y_scaled).float()
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
    

class LSTM1Step(nn.Module):
    def __init__(self, in_dim, hidden=256, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True
        )
        self.head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        # x: (B, T, in_dim)
        out, _ = self.lstm(x)                 # (B, T, hidden)
        out_last = out[:, -1, :]              # (B, hidden)
        return self.head(out_last).squeeze(-1)  # (B,)
    

@torch.no_grad()
def recursive_predict_dirrec(model, gdf, seq_len,
                             delta_clip_low=None, delta_clip_high=None,
                             start_idx=0, y_mu=0.0, y_std=1.0,
                             use_derivs=True, DEVICE="cpu"):
    """
    Roll in y_scaled space:
      - model outputs Δy_scaled
      - update last y, slide window; recompute dy/d2y if enabled
      - invert to absolute domain at end
    
    Returns:
      DataFrame with full length of original gdf.
      'r_pred' is NaN for the first (start_idx + seq_len) entries.
    """
    model.eval()
    gdf = gdf.sort_values("N_cycles").reset_index(drop=True)

    # Extract FULL arrays
    n_cycles = gdf["N_cycles"].to_numpy(np.float32)
    y_scaled_full = gdf["y_scaled"].to_numpy(np.float32)
    r_true = gdf["r_abs"].to_numpy(np.float32)
    meta = gdf[["Cordura", "Membrane", "Au", "Ag"]].iloc[0].to_numpy(np.float32)

    T = seq_len
    if len(gdf) < start_idx + T + 1:
        raise RuntimeError(f"Series too short for start_idx={start_idx} and seq_len={T}.")

    # Initial seed window from true y_scaled
    y_win = y_scaled_full[start_idx : start_idx + T].copy()

    # Initialize derivatives if needed
    if use_derivs:
        dy_win = np.zeros_like(y_win)
        dy_win[1:] = y_win[1:] - y_win[:-1]

        d2y_win = np.zeros_like(y_win)
        d2y_win[2:] = y_win[2:] - 2 * y_win[1:-1] + y_win[:-2]

        window = np.column_stack([y_win, dy_win, d2y_win, np.tile(meta, (T, 1))]).astype(np.float32)
    else:
        window = np.column_stack([y_win, np.tile(meta, (T, 1))]).astype(np.float32)

    # List to store ONLY the predicted values (not the seed)
    pred_y_scaled_list = []

    # Recursive rollout
    # We iterate from the first point *after* the seed window until the end of the dataframe
    for i in range(start_idx + T, len(gdf)):
        xb = torch.from_numpy(window[None, ...]).float().to(DEVICE)
        delta_scaled = float(model(xb).item())

        # Clip delta to train distribution (if provided)
        if (delta_clip_low is not None) and (delta_clip_high is not None):
            delta_scaled = float(np.clip(delta_scaled, delta_clip_low, delta_clip_high))

        # Update
        # Note: y_win[-1] is the last known value (y_t-1). We add delta to get y_t.
        y_next = float(y_win[-1] + delta_scaled)
        
        # Update the rolling window
        y_win = np.concatenate([y_win[1:], [y_next]]).astype(np.float32)

        if use_derivs:
            dy_win = np.concatenate(
                [dy_win[1:], [y_win[-1] - y_win[-2]]]
            ).astype(np.float32)

            d2y_new = y_win[-1] - 2 * y_win[-2] + y_win[-3]
            d2y_win = np.concatenate(
                [d2y_win[1:], [d2y_new]]
            ).astype(np.float32)

            window = np.column_stack(
                [y_win, dy_win, d2y_win, np.tile(meta, (T, 1))]
            ).astype(np.float32)
        else:
            window = np.column_stack(
                [y_win, np.tile(meta, (T, 1))]
            ).astype(np.float32)

        # Append prediction
        pred_y_scaled_list.append(y_next)

    # --- Reconstruction ---
    
    # 1. Create a full array of NaNs matching the original data length
    r_pred_full = np.full(len(gdf), np.nan, dtype=np.float32)

    # 2. Process the predictions: Invert scaling & log1p
    if len(pred_y_scaled_list) > 0:
        y_series_pred = (np.array(pred_y_scaled_list, np.float32) * y_std) + y_mu
        r_pred_calculated = np.expm1(y_series_pred)
        
        # 3. Fill the predicted portion into the full array
        # The predictions start at index (start_idx + T)
        r_pred_full[start_idx + T :] = r_pred_calculated

    return pd.DataFrame({
        "N_cycles": n_cycles, # Full length
        "r_true": r_true,     # Full length
        "r_pred": r_pred_full # Full length (NaNs + predictions)
    })


def make_prefix_windows_dirrec(gdf, seq_len, end_limit, use_derivs=True, DEVICE="cpu"):
    """
    Build windows that END before end_limit (exclusive).
    Target is 1-step Δy_scaled at the window end.
    Only uses known prefix up to end_limit-1 (no leakage).
    """
    gdf = gdf.sort_values("N_cycles").reset_index(drop=True)
    y_vals = gdf["y_scaled"].to_numpy(np.float32)
    meta = gdf[["Cordura", "Membrane", "Au", "Ag"]].iloc[0].to_numpy(np.float32)

    if use_derivs:
        dy_vals  = gdf["dy"].to_numpy(np.float32)
        d2y_vals = gdf["d2y"].to_numpy(np.float32)

    X_list, y_list = [], []
    T = seq_len
    N = len(y_vals)
    end_limit = int(end_limit)

    for start in range(0, min(N - T, end_limit - T)):
        end = start + T
        if end >= end_limit:
            break

        if use_derivs:
            window = np.column_stack([
                y_vals[start:end],
                dy_vals[start:end],
                d2y_vals[start:end],
                np.tile(meta, (T, 1))
            ]).astype(np.float32)
        else:
            window = np.column_stack([
                y_vals[start:end],
                np.tile(meta, (T, 1))
            ]).astype(np.float32)

        next_delta = y_vals[end] - y_vals[end - 1]
        X_list.append(window)
        y_list.append(next_delta)

    in_dim = 7 if use_derivs else 5
    X_all = np.stack(X_list, axis=0) if X_list else np.empty((0, T, in_dim), np.float32)
    y_all = np.array(y_list, dtype=np.float32) if y_list else np.empty((0,), np.float32)
    return X_all, y_all

def head_only_adapt_on_prefix(model, df_holdout, seq_len, start_idx, use_derivs,
                              steps=200, lr=5e-3, batch_size=64, verbose=True, DEVICE="cpu"):
    """
    Freeze the LSTM, fine-tune the final head on the hold-out's known prefix.
    """
    model.train()

    # 1) freeze everything but the head
    for n, p in model.named_parameters():
        p.requires_grad = ("head" in n)

    # 2) build prefix windows up to the forecast start (start_idx + seq_len)
    end_limit = start_idx + seq_len
    
    Xp, yp = make_prefix_windows_dirrec(df_holdout, seq_len, end_limit, use_derivs)

    if len(Xp) == 0:
        if verbose:
            print("[Adapt] No prefix windows available; skipping adaptation.")
        # unfreeze again
        for p in model.parameters():
            p.requires_grad = True
        model.eval()
        return

    # 3) quick SGD on the head
    Xp = torch.from_numpy(Xp).float().to(DEVICE)
    yp = torch.from_numpy(yp).float().to(DEVICE)

    opt_head = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr
    )
    loss_fn_local = nn.MSELoss()

    n = len(Xp)
    if verbose:
        print(f"[Adapt] Prefix windows: {n}, steps: {steps}, lr: {lr}")

    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (min(batch_size, n),), device=DEVICE)
        xb, yb = Xp[idx], yp[idx]

        opt_head.zero_grad()
        pred = model(xb).squeeze(-1)
        loss = loss_fn_local(pred, yb)
        loss.backward()
        opt_head.step()

        if verbose and (step % max(steps // 5, 1) == 0):
            print(f"[Adapt] step {step:04d}/{steps}  loss {loss.item():.6f}")

    # 4) unfreeze everything again
    for p in model.parameters():
        p.requires_grad = True

    model.eval()

