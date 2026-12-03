# Cybersickness ranking on VRWalking: N-HiTS backbone
#
# Two-stage pipeline from the paper "Not All Scores Are Equal: Forecasting Cybersickness Severity Across Participants".
#
# - Stage 1. A multimodal N-HiTS network is trained with ListMLE on within-participant ranked lists of windows.
# - Stage 2. Personalized isotonic recalibration (PIR). Isotonic regression is fit on the training participants, then shifted to each test participant using their first FMS report.
#
# Evaluation uses leave-one-participant-out (LOPO) cross-validation. Spearman correlation and RMSE are computed per participant from the second window onward.
#
# Set DATA_PATH and OUTPUT_DIR below before running.

# Setup

import os
import random
import time
from datetime import datetime, timedelta
from itertools import product

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import Add, Flatten, MaxPooling1D, Permute, Reshape, Subtract, Dense, Dropout, Input, Lambda, TimeDistributed, concatenate
from tensorflow.keras.models import Model

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# Preprocessed VRWalking data at 1 Hz (one row per second per participant)
DATA_PATH = "data/vrwalking_preprocessed.csv"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPERIMENT_NAME = "vrwalking_nhits_listmle"
SEED = 42

start_time = time.perf_counter()

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
print("GPUs:", gpus if gpus else "none, running on CPU")


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


set_seed(SEED)

df = pd.read_csv(DATA_PATH)
print("Data shape:", df.shape)
print("Participants:", df["Participant"].nunique())

# Configuration

EPOCHS = 300
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
PATIENCE = 15
VAL_FRACTION = 0.20

# FMS is reported once per minute, so windows and horizon are 60 s
WINDOW_SIZE = 60
PREDICTION_HORIZON = 60
STRIDE = 60

EYE_COLS = [
    "Left_GazeDir_X", "Left_GazeDir_Y", "Left_GazeDir_Z",
    "Left_PupilSensor_X", "Left_PupilSensor_Y", "Left_Diameter", "Left_Openness",
    "Right_GazeDir_X", "Right_GazeDir_Y", "Right_GazeDir_Z",
    "Right_PupilSensor_X", "Right_PupilSensor_Y", "Right_Diameter", "Right_Openness",
]
HR_COLS = ["HR"]
EDA_COLS = ["GSR"]
HEAD_COLS = ["HMDRot_X", "HMDRot_Y", "HMDRot_Z", "HMDRot_W"]

MODALITY_ORDER = ["eye", "hr", "eda", "head"]
MODALITY_COLS = {"eye": EYE_COLS, "hr": HR_COLS, "eda": EDA_COLS, "head": HEAD_COLS}

# +1 for the time channel appended to every modality
MODALITY_CHANNELS = {m: len(cols) + 1 for m, cols in MODALITY_COLS.items()}

# Windowing
#
# Each participant's session is cut into non-overlapping 60 s windows. The label of a window is the FMS value at the end of the following 60 s, so every window is paired with exactly one future FMS report.

def create_windows(df, participant_list):
    data = {m: [] for m in MODALITY_ORDER}
    data["time"], data["fms"], data["pid"] = [], [], []

    for pid in participant_list:
        sub_df = df[df["Participant"] == pid].reset_index(drop=True)
        last_start = len(sub_df) - WINDOW_SIZE - PREDICTION_HORIZON + 1

        for start in range(0, last_start, STRIDE):
            end = start + WINDOW_SIZE
            for m in MODALITY_ORDER:
                data[m].append(sub_df.loc[start:end - 1, MODALITY_COLS[m]].values)

            # session time in seconds, appended to each modality later
            data["time"].append(np.arange(start + 1, end + 1, dtype="float32").reshape(-1, 1))

            target_idx = end + PREDICTION_HORIZON - 1
            data["fms"].append(int(sub_df.loc[target_idx, "fms"]))
            data["pid"].append(pid)

    return {k: np.array(v) for k, v in data.items()}

# Ranked lists
#
# Windows of each training participant are grouped into buckets by FMS label. A ranked list takes one window from every bucket of the same participant, and all such combinations are used. Lists never mix participants.

def create_participant_fms_buckets(fms, pids):
    buckets = {}
    for pid in sorted(np.unique(pids)):
        pid_idx = np.where(pids == pid)[0]
        pid_fms = fms[pid_idx]
        buckets[pid] = {
            int(level): pid_idx[pid_fms == level].tolist()
            for level in sorted(np.unique(pid_fms))
        }
    return buckets


def generate_ranked_lists(participant_buckets):
    # Lists are grouped by size, since participants have different numbers of FMS levels
    lists_by_size = {}
    for pid in sorted(participant_buckets):
        bucket = participant_buckets[pid]
        levels = sorted(bucket)
        combos = list(product(*[bucket[level] for level in levels]))
        lists_by_size.setdefault(len(levels), []).extend(combos)

    return {size: np.array(lists) for size, lists in sorted(lists_by_size.items())}

# Normalization and list tensors
#
# Each channel is min-max scaled with statistics from the training participants of the current fold. The time channel is scaled the same way and appended to every modality.

def scale_modalities(train_data, target_data):
    scaled = {}
    for m in MODALITY_ORDER + ["time"]:
        n_ch = train_data[m].shape[-1]
        scaler = MinMaxScaler().fit(train_data[m].reshape(-1, n_ch))
        scaled[m] = scaler.transform(target_data[m].reshape(-1, n_ch)).reshape(target_data[m].shape)

    for m in MODALITY_ORDER:
        scaled[m] = np.concatenate([scaled[m], scaled["time"]], axis=-1)

    scaled["fms"] = target_data["fms"]
    scaled["pid"] = target_data["pid"]
    return scaled


def build_rank_tensor(rank_lists, scaled):
    # Shapes: (n_lists, list_size, WINDOW_SIZE, channels) per modality, labels (n_lists, list_size)
    out = {m: scaled[m][rank_lists] for m in MODALITY_ORDER}
    out["labels"] = scaled["fms"][rank_lists].astype("float32")
    return out

# Model
#
# Each modality has its own N-HiTS encoder. It follows the N-BEATS encoder, but the three blocks see the residual max-pooled by 4, 2 and 1, and each backcast is predicted at that coarser rate and linearly interpolated back to the window length. The block embeddings are summed instead of producing a forecast. The four encodings are concatenated and mapped to one score per window. The network scores every window of a list independently.

def get_nhits(input_shape, pools=(4, 2, 1), hidden=128, n_layers=2, emb_dim=64, dropout=0.2):
    inp = Input(shape=input_shape)
    L, c = input_shape
    x_res = inp
    emb_sum = None

    for i, k in enumerate(pools):
        h = MaxPooling1D(pool_size=k, strides=k, padding="same")(x_res)
        h = Flatten()(h)
        for _ in range(n_layers):
            h = Dense(hidden, activation="relu")(h)
            h = Dropout(dropout)(h)

        # Embedding output in place of the original forecast head
        e = Dense(emb_dim)(h)
        emb_sum = e if emb_sum is None else Add()([emb_sum, e])

        # Backcast with ceil(L / k) points per channel; the last block has none
        if i < len(pools) - 1:
            n_coef = -(-L // k)
            theta = Reshape((n_coef, c))(Dense(n_coef * c)(h))
            if n_coef != L:
                # Fixed (non-trainable) linear interpolation from n_coef points to L
                src = np.clip((np.arange(L) + 0.5) * n_coef / L - 0.5, 0, n_coef - 1)
                lo = np.floor(src).astype(int)
                hi = np.minimum(lo + 1, n_coef - 1)
                w = src - lo
                M = np.zeros((n_coef, L), dtype="float32")
                M[lo, np.arange(L)] += 1 - w
                M[hi, np.arange(L)] += w
                theta = Permute((2, 1))(theta)
                theta = Dense(L, use_bias=False, trainable=False,
                              kernel_initializer=tf.keras.initializers.Constant(M))(theta)
                theta = Permute((2, 1))(theta)
            x_res = Subtract()([x_res, theta])

    x = Dense(128, activation="relu")(emb_sum)
    x = Dropout(0.2)(x)
    return inp, x


def squeeze_last_axis(x):
    return tf.squeeze(x, axis=-1)


def get_ranking_model():
    inputs, feats = [], []
    for m in MODALITY_ORDER:
        c = MODALITY_CHANNELS[m]
        mod_input = Input(shape=(None, WINDOW_SIZE, c))  # (list_size, window, channels)
        enc_in, enc_out = get_nhits((WINDOW_SIZE, c))
        encoder = Model(enc_in, enc_out)
        inputs.append(mod_input)
        feats.append(TimeDistributed(encoder)(mod_input))

    merged = concatenate(feats)
    x = TimeDistributed(Dense(64, activation="relu"))(merged)
    x = Dropout(0.3)(x)
    x = TimeDistributed(Dense(1))(x)
    scores = Lambda(squeeze_last_axis)(x)
    return Model(inputs=inputs, outputs=scores)

# ListMLE loss
#
# Negative log-likelihood of the true ordering under the Plackett-Luce model (Eq. 2 in the paper).

def listmle_loss(y_true, y_pred):
    order = tf.argsort(y_true, direction="DESCENDING", stable=True)
    sorted_scores = tf.gather(y_pred, order, batch_dims=1)

    # log of sum_{j >= i} exp(s_j) for every position i
    denom = tf.cumsum(tf.exp(sorted_scores), axis=1, reverse=True)

    return -tf.reduce_mean(
        tf.reduce_sum(sorted_scores - tf.math.log(denom + 1e-10), axis=1)
    )

# Training
#
# Lists of different sizes cannot share a batch, so each epoch runs one pass per list size in random order. Early stopping keeps the weights with the lowest validation loss.

def train_ranking_model(model, train_by_size, val_by_size):
    best_val_loss = np.inf
    best_weights = None
    wait = 0

    for epoch in range(EPOCHS):
        sizes = list(train_by_size.keys())
        random.shuffle(sizes)

        train_loss, n_train = 0.0, 0
        for size in sizes:
            d = train_by_size[size]
            hist = model.fit([d[m] for m in MODALITY_ORDER], d["labels"],
                             epochs=1, batch_size=BATCH_SIZE, shuffle=True, verbose=0)
            train_loss += hist.history["loss"][0] * len(d["labels"])
            n_train += len(d["labels"])
        train_loss /= n_train

        val_loss, n_val = 0.0, 0
        for size in sorted(val_by_size):
            d = val_by_size[size]
            loss = model.evaluate([d[m] for m in MODALITY_ORDER], d["labels"],
                                  batch_size=BATCH_SIZE, verbose=0)
            val_loss += loss * len(d["labels"])
            n_val += len(d["labels"])
        val_loss /= n_val

        print(f"Epoch {epoch + 1}: train {train_loss:.4f}, val {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = model.get_weights()
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print("Early stopping")
                break

    if best_weights is not None:
        model.set_weights(best_weights)
    return model


def predict_windows(model, scaled):
    # Each window is fed as a list of size one
    inputs = [np.expand_dims(scaled[m], axis=1) for m in MODALITY_ORDER]
    return model.predict(inputs, verbose=0).reshape(-1)

# Stage 2: personalized isotonic recalibration
#
# Isotonic regression is fit on the training participants' scores. For a test participant, the difference between their first FMS report and the calibrated score of their first window is added to all later windows. The result is clipped to the FMS range of the training data. The first window is used only for this offset, so it is left out of evaluation.

def fit_population_isotonic(train_scores, train_fms):
    iso = IsotonicRegression(increasing="auto", out_of_bounds="clip")
    return iso.fit(train_scores, train_fms)


def apply_pir(iso, scores, fms, fms_min, fms_max):
    calibrated = iso.predict(scores)
    offset = fms[0] - calibrated[0]
    return np.clip(calibrated + offset, fms_min, fms_max)

# Evaluation

def participant_metrics(y_true, y_pred):
    # Spearman is undefined if either side is constant
    constant = len(np.unique(y_true)) < 2 or len(np.unique(np.round(y_pred, 12))) < 2
    spearman = np.nan if constant else spearmanr(y_true, y_pred)[0]
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return spearman, rmse

# Leave-one-participant-out fold

def run_fold(fold_num, train_pids, test_pids):
    set_seed(SEED + fold_num)

    train_data = create_windows(df, train_pids)
    test_data = create_windows(df, test_pids)
    train_scaled = scale_modalities(train_data, train_data)
    test_scaled = scale_modalities(train_data, test_data)

    buckets = create_participant_fms_buckets(train_scaled["fms"], train_scaled["pid"])
    lists_by_size = generate_ranked_lists(buckets)

    train_by_size, val_by_size = {}, {}
    for size, lists in lists_by_size.items():
        if len(lists) < 2:
            continue
        train_lists, val_lists = train_test_split(
            lists, test_size=VAL_FRACTION, random_state=SEED + fold_num, shuffle=True
        )
        train_by_size[size] = build_rank_tensor(train_lists, train_scaled)
        val_by_size[size] = build_rank_tensor(val_lists, train_scaled)

    n_train = sum(len(d["labels"]) for d in train_by_size.values())
    n_val = sum(len(d["labels"]) for d in val_by_size.values())
    print(f"Fold {fold_num}: {n_train} train lists, {n_val} validation lists")

    model = get_ranking_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE), loss=listmle_loss)
    model = train_ranking_model(model, train_by_size, val_by_size)

    # Stage 2 is fit on the model's scores for the training windows
    train_scores = predict_windows(model, train_scaled)
    test_scores = predict_windows(model, test_scaled)
    iso = fit_population_isotonic(train_scores, train_scaled["fms"])
    fms_min, fms_max = train_scaled["fms"].min(), train_scaled["fms"].max()

    results, window_rows = [], []
    for pid in sorted(np.unique(test_scaled["pid"])):
        idx = np.where(test_scaled["pid"] == pid)[0]
        y = test_scaled["fms"][idx].astype(float)
        pir = apply_pir(iso, test_scores[idx], y, fms_min, fms_max)

        spearman, rmse = participant_metrics(y[1:], pir[1:])
        results.append({"fold": fold_num, "participant": pid, "n_windows": len(y) - 1,
                        "spearman": spearman, "rmse": rmse})

        window_rows.append(pd.DataFrame({
            "fold": fold_num,
            "participant": pid,
            "window_position": np.arange(1, len(y) + 1),
            "true_fms": y,
            "raw_score": test_scores[idx],
            "pir_score": pir,
        }))

        print(f"  Participant {pid}: Spearman {spearman:.4f}, RMSE {rmse:.4f}")

    return results, pd.concat(window_rows, ignore_index=True)

# Run all folds

participants = sorted(df["Participant"].unique())
all_results, all_windows = [], []

for fold_num, test_pid in enumerate(participants, start=1):
    train_pids = np.array([p for p in participants if p != test_pid])
    results, windows = run_fold(fold_num, train_pids, np.array([test_pid]))
    all_results.extend(results)
    all_windows.append(windows)

results_df = pd.DataFrame(all_results)
windows_df = pd.concat(all_windows, ignore_index=True)

results_path = os.path.join(OUTPUT_DIR, f"{EXPERIMENT_NAME}_seed{SEED}_participant_results.csv")
windows_path = os.path.join(OUTPUT_DIR, f"{EXPERIMENT_NAME}_seed{SEED}_window_scores.csv")
results_df.to_csv(results_path, index=False)
windows_df.to_csv(windows_path, index=False)

# Summary
#
# Spearman is averaged over participants with at least two distinct FMS values after the first window. RMSE is averaged over all participants.

mean_spearman = np.nanmean(results_df["spearman"])
mean_rmse = results_df["rmse"].mean()
n_spearman = results_df["spearman"].notna().sum()
runtime = timedelta(seconds=round(time.perf_counter() - start_time))

summary = (
    f"Experiment : {EXPERIMENT_NAME}\n"
    f"Seed       : {SEED}\n"
    f"Date       : {datetime.now():%Y-%m-%d %H:%M}\n"
    f"Folds      : {len(participants)}\n"
    f"Spearman   : {mean_spearman:.4f} (n = {n_spearman})\n"
    f"RMSE       : {mean_rmse:.4f} (n = {len(results_df)})\n"
    f"Runtime    : {runtime}\n"
)
print(summary)

log_path = os.path.join(OUTPUT_DIR, f"{EXPERIMENT_NAME}_seed{SEED}_summary.txt")
with open(log_path, "w") as f:
    f.write(summary)
