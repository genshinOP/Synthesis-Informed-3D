# -*- coding: utf-8 -*-
"""
Predict generated/unlabeled catalysts for one substrate using a final similarity-mapping XGBoost model.

Use case:
    Train final model on all valid labeled reactions, then predict ABS_delta_G for
    all generated/unlabeled catalysts toward a target substrate.

Target substrate:
    O=C(C)CC

Notes:
    - Use catalyst-grouped CV results separately for model-performance reporting.
    - For final candidate ranking before DFT, training on all valid labeled data is appropriate.
"""

import os
import json
import random
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
from xgboost import XGBRegressor

from rdkit import Chem
from rdkit.Chem import AllChem


# =========================================================
# 1. Path settings
# =========================================================
LABELED_PATH = r"descriptor_labeled_dataset.xlsx"
UNLABELED_PATH = r"descriptor_unlabeled_dataset.xlsx"
OUTPUT_DIR = r"predict_generated_catalysts_O_C_C_CC"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_SUBSTRATE_SMILES = "O=C(C)CC"


# =========================================================
# 2. Global settings
# =========================================================

RANDOM_STATE = 666
TEST_SIZE = 0.2

# 底物 fingerprint
USE_FP = True
FP_RADIUS = 2
FP_BITS = 256

# 相似性映射参数
K_LIST = [1, 3, 5]
EPS = 1e-8

USE_UNLABELED_POOL_FOR_SCALER = True

XGB_PARAMS = {
    "n_estimators": 200,
    "max_depth": 2,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
    "gamma": 0,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

CATALYST_FEATURE_COLS = [
    "Vbur_total", "Vbur_Q1", "Vbur_Q2", "Vbur_Q3", "Vbur_Q4",
    "Vbur_Q5", "Vbur_Q6", "Vbur_Q7", "Vbur_Q8",
    "Vbur_upper", "Vbur_lower", "DeltaVbur_octant", "StdVbur_octant",
    "d_Ir_P", "d_Ir_N_fixed", "d_Ir_X",
    "spiro_dihedral_deg", "spiro_chirality_pm1",
    "X_type_N", "X_type_P", "X_type_S",
]


# =========================================================
# 3. Utilities
# =========================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


def load_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xlsx":
        return pd.read_excel(path)
    if ext == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file format: {ext}")


def smiles_to_morgan_fp(smiles, n_bits=256, radius=2):
    arr = np.zeros((n_bits,), dtype=np.float32)
    if pd.isna(smiles):
        return arr
    smiles = str(smiles).strip()
    if not smiles:
        return arr
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print(f"[WARNING] Invalid substrate SMILES: {smiles}. Zero fingerprint used.")
        return arr
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    for i in fp.GetOnBits():
        arr[i] = 1.0
    return arr


def build_fingerprint_matrix(smiles_series, n_bits=256, radius=2):
    fps = [smiles_to_morgan_fp(s, n_bits=n_bits, radius=radius) for s in smiles_series]
    return np.vstack(fps).astype(np.float32)


def prepare_numeric_feature_table(df, feature_cols):
    out = df.copy()
    for col in feature_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def weighted_mean(values, weights):
    return np.sum(values * weights, axis=1) / (np.sum(weights, axis=1) + EPS)


def weighted_std(values, weights):
    mu = weighted_mean(values, weights)[:, None]
    var = np.sum(weights * (values - mu) ** 2, axis=1) / (np.sum(weights, axis=1) + EPS)
    return np.sqrt(var)


def build_train_catalyst_prototypes(df_train, feature_cols, target_col="ABS_delta_G"):
    agg_target = (
        df_train.groupby("catalyst_id")[target_col]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "cat_target_mean", "std": "cat_target_std", "count": "cat_target_count"})
    )
    agg_target["cat_target_std"] = agg_target["cat_target_std"].fillna(0.0)

    cat_desc = df_train.drop_duplicates(subset=["catalyst_id"])[["catalyst_id"] + feature_cols].copy()
    return cat_desc.merge(agg_target, on="catalyst_id", how="left")


def build_similarity_mapping_features(
    df_query_unique,
    df_train_proto,
    df_unlabeled_unique,
    feature_cols,
    k_list=(1, 3, 5),
    exclude_self=False,
    USE_UNLABELED_POOL=True,
    EXCLUDE_SELF_FROM_UNLABELED=False
):
    df_query_unique = prepare_numeric_feature_table(df_query_unique, feature_cols).reset_index(drop=True)
    df_train_proto = prepare_numeric_feature_table(df_train_proto, feature_cols).reset_index(drop=True)
    df_unlabeled_unique = prepare_numeric_feature_table(df_unlabeled_unique, feature_cols).reset_index(drop=True)

    if USE_UNLABELED_POOL and len(df_unlabeled_unique) > 0:

        # scaler 只用 train prototype + unlabeled 拟合
        fit_pool = pd.concat(
            [
                df_train_proto[feature_cols],
                df_unlabeled_unique[feature_cols]
            ],
            axis=0,
            ignore_index=True
        )

    else:
        fit_pool = df_train_proto[feature_cols].copy()

    fit_medians = fit_pool.median(numeric_only=True)

    X_fit = fit_pool.fillna(fit_medians).to_numpy(dtype=np.float32)
    X_train_proto = df_train_proto[feature_cols].fillna(fit_medians).to_numpy(dtype=np.float32)
    X_query = df_query_unique[feature_cols].fillna(fit_medians).to_numpy(dtype=np.float32)
    X_unlab = df_unlabeled_unique[feature_cols].fillna(fit_medians).to_numpy(dtype=np.float32)

    scaler = StandardScaler()
    scaler.fit(X_fit)

    Z_train_proto = scaler.transform(X_train_proto)
    Z_query = scaler.transform(X_query)
    Z_unlab = scaler.transform(X_unlab) if len(df_unlabeled_unique) > 0 else None

    D_lab = pairwise_distances(Z_query, Z_train_proto, metric="euclidean")

    if exclude_self:
        query_ids = df_query_unique["catalyst_id"].astype(str).to_numpy()
        train_ids = df_train_proto["catalyst_id"].astype(str).to_numpy()
        for i, qid in enumerate(query_ids):
            D_lab[i, train_ids == qid] = np.inf

    y_proto_mean = df_train_proto["cat_target_mean"].to_numpy(dtype=np.float32)
    y_proto_std = df_train_proto["cat_target_std"].to_numpy(dtype=np.float32)
    y_proto_count = df_train_proto["cat_target_count"].to_numpy(dtype=np.float32)

    feat = pd.DataFrame({"catalyst_id": df_query_unique["catalyst_id"].astype(str).to_numpy()})
    n_train_proto = len(df_train_proto)

    for k in k_list:
        k_use = min(k, max(1, n_train_proto - 1 if exclude_self else n_train_proto))
        idx = np.argsort(D_lab, axis=1)[:, :k_use]
        d_k = np.take_along_axis(D_lab, idx, axis=1)

        y_mean_k = y_proto_mean[idx]
        y_std_k = y_proto_std[idx]
        y_count_k = y_proto_count[idx]
        w = 1.0 / (d_k + EPS)

        feat[f"sim_lab_nn{k}_dist_min"] = d_k.min(axis=1)
        feat[f"sim_lab_nn{k}_dist_mean"] = d_k.mean(axis=1)
        feat[f"sim_lab_nn{k}_dist_max"] = d_k.max(axis=1)
        feat[f"sim_lab_ymean_k{k}"] = weighted_mean(y_mean_k, w)
        feat[f"sim_lab_ystd_k{k}"] = weighted_std(y_mean_k, w)
        feat[f"sim_lab_neighbor_stdmean_k{k}"] = weighted_mean(y_std_k, w)
        feat[f"sim_lab_neighbor_countmean_k{k}"] = weighted_mean(y_count_k, w)
        feat[f"sim_lab_weight_concentration_k{k}"] = np.max(w, axis=1) / (np.sum(w, axis=1) + EPS)
        feat["sim_confidence"] = 1.0 / (feat["sim_lab_nn1_dist_min"] + 1e-6)
        feat["sim_vs_raw_ratio"] = feat["sim_lab_ymean_k1"] / (
            pd.to_numeric(df_query_unique["Vbur_total"], errors="coerce") + 1e-6
        )

    if len(df_unlabeled_unique) > 0:
        D_unlab = pairwise_distances(Z_query, Z_unlab, metric="euclidean")

        if EXCLUDE_SELF_FROM_UNLABELED:
            query_ids = df_query_unique["catalyst_id"].astype(str).to_numpy()
            unlab_ids = df_unlabeled_unique["catalyst_id"].astype(str).to_numpy()

            for i, qid in enumerate(query_ids):
                same_mask = (unlab_ids == qid)
                D_unlab[i, same_mask] = np.inf

        for k in [1, 3, 5, 10]:
            k_use = min(k, len(df_unlabeled_unique))
            idx = np.argsort(D_unlab, axis=1)[:, :k_use]
            d_k = np.take_along_axis(D_unlab, idx, axis=1)
            feat[f"sim_unlab_nn{k}_dist_min"] = d_k.min(axis=1)
            feat[f"sim_unlab_nn{k}_dist_mean"] = d_k.mean(axis=1)

        feat["sim_support_ratio_lab3_unlab5"] = (
            feat["sim_lab_nn3_dist_mean"] / (feat["sim_unlab_nn5_dist_mean"] + EPS)
        )
    else:
        for k in [1, 3, 5, 10]:
            feat[f"sim_unlab_nn{k}_dist_min"] = 0.0
            feat[f"sim_unlab_nn{k}_dist_mean"] = 0.0
        feat["sim_support_ratio_lab3_unlab5"] = 0.0

    # Keep the same dropped columns as the current training script.
    drop_cols = [
        "sim_lab_nn1_dist_mean",
        "sim_lab_nn1_dist_max",
        "sim_lab_nn3_dist_min",
        "sim_lab_nn5_dist_min",
        "sim_unlab_nn3_dist_min",
        "sim_unlab_nn5_dist_min",
        "sim_unlab_nn10_dist_min",
    ]
    feat.drop(columns=[c for c in drop_cols if c in feat.columns], inplace=True)

    artifacts = {
        "fit_medians": fit_medians.to_dict(),
        "feature_cols_out": [c for c in feat.columns if c != "catalyst_id"],
        "n_query": int(len(df_query_unique)),
        "n_train_proto": int(len(df_train_proto)),
        "n_unlabeled_unique": int(len(df_unlabeled_unique)),
    }
    return feat, artifacts


def abs_delta_g_to_ee_percent(abs_delta_g, temperature_k=298.15):
    """
    Convert |DeltaDeltaG| in kcal/mol to approximate |ee|%.
    ee fraction = tanh(|DeltaDeltaG| / (2RT))
    This estimates only ee magnitude, not R/S direction.
    """
    R = 0.0019872041  # kcal mol-1 K-1
    x = np.asarray(abs_delta_g, dtype=float) / (2.0 * R * temperature_k)
    return 100.0 * np.tanh(x)


# =========================================================
# 4. Main workflow
# =========================================================
def main():
    set_seed(RANDOM_STATE)

    print("[INFO] Loading data...")
    df_labeled_raw = load_table(LABELED_PATH)
    df_unlabeled = load_table(UNLABELED_PATH)

    required_labeled = ["catalyst_id", "substrate_SMILES", "valid_ee", "ABS_delta_G"]
    missing_labeled = [c for c in required_labeled if c not in df_labeled_raw.columns]
    if missing_labeled:
        raise ValueError(f"Labeled data missing required columns: {missing_labeled}")

    missing_cat_cols_labeled = [c for c in CATALYST_FEATURE_COLS if c not in df_labeled_raw.columns]
    missing_cat_cols_unlabeled = [c for c in CATALYST_FEATURE_COLS if c not in df_unlabeled.columns]
    if missing_cat_cols_labeled:
        raise ValueError(f"Labeled data missing catalyst descriptor columns: {missing_cat_cols_labeled}")
    if missing_cat_cols_unlabeled:
        raise ValueError(f"Unlabeled data missing catalyst descriptor columns: {missing_cat_cols_unlabeled}")

    df_labeled = df_labeled_raw[df_labeled_raw["valid_ee"] == 1].copy()
    df_labeled = df_labeled.dropna(subset=["ABS_delta_G", "substrate_SMILES"]).reset_index(drop=True)
    df_unlabeled_unique = df_unlabeled.drop_duplicates(subset=["catalyst_id"]).copy().reset_index(drop=True)

    print(f"[INFO] Valid labeled reactions: {len(df_labeled)}")
    print(f"[INFO] Unique labeled catalysts: {df_labeled['catalyst_id'].nunique()}")
    print(f"[INFO] Unique generated/unlabeled catalysts: {df_unlabeled_unique['catalyst_id'].nunique()}")

    # Final model: train on all valid labeled reactions.
    df_labeled_unique = df_labeled.drop_duplicates(subset=["catalyst_id"]).copy()
    df_train_proto = build_train_catalyst_prototypes(
        df_labeled,
        feature_cols=CATALYST_FEATURE_COLS,
        target_col="ABS_delta_G",
    )

    print("[INFO] Building similarity features for labeled catalysts...")
    train_sim_map, sim_artifacts = build_similarity_mapping_features(
        df_query_unique=df_labeled_unique,
        df_train_proto=df_train_proto,
        df_unlabeled_unique=df_unlabeled_unique,
        feature_cols=CATALYST_FEATURE_COLS,
        k_list=K_LIST,
        exclude_self=True,
        USE_UNLABELED_POOL=USE_UNLABELED_POOL_FOR_SCALER,
    )

    sim_cols = [c for c in train_sim_map.columns if c != "catalyst_id"]
    df_train = df_labeled.merge(train_sim_map, on="catalyst_id", how="left")

    for col in CATALYST_FEATURE_COLS:
        df_train[col] = pd.to_numeric(df_train[col], errors="coerce")
        df_unlabeled_unique[col] = pd.to_numeric(df_unlabeled_unique[col], errors="coerce")

    fit_medians_raw = pd.concat(
        [df_train[CATALYST_FEATURE_COLS], df_unlabeled_unique[CATALYST_FEATURE_COLS]],
        axis=0,
        ignore_index=True,
    ).median(numeric_only=True)

    X_train_cat_raw = df_train[CATALYST_FEATURE_COLS].fillna(fit_medians_raw).to_numpy(dtype=np.float32)
    raw_scaler = StandardScaler()
    X_train_cat_raw = raw_scaler.fit_transform(X_train_cat_raw).astype(np.float32)

    X_train_sim = df_train[sim_cols].to_numpy(dtype=np.float32)

    if USE_FP:
        X_train_fp = build_fingerprint_matrix(df_train["substrate_SMILES"], n_bits=FP_BITS, radius=FP_RADIUS)
        X_train = np.hstack([X_train_cat_raw, X_train_sim, X_train_fp]).astype(np.float32)
    else:
        X_train = np.hstack([X_train_cat_raw, X_train_sim]).astype(np.float32)

    y_train = df_train["ABS_delta_G"].to_numpy(dtype=np.float32)
    print(f"[INFO] Final training matrix: {X_train.shape}")

    print("[INFO] Training final XGBoost model on all valid labeled data...")
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(X_train, y_train, verbose=False)

    # Prediction table: one row per generated/unlabeled catalyst for target substrate.
    df_pred = df_unlabeled_unique.copy()
    df_pred["substrate_SMILES"] = TARGET_SUBSTRATE_SMILES
    df_pred_unique = df_pred.drop_duplicates(subset=["catalyst_id"]).copy()

    print("[INFO] Building similarity features for generated/unlabeled catalysts...")
    pred_sim_map, pred_sim_artifacts = build_similarity_mapping_features(
        df_query_unique=df_pred_unique,
        df_train_proto=df_train_proto,
        df_unlabeled_unique=df_unlabeled_unique,
        feature_cols=CATALYST_FEATURE_COLS,
        k_list=K_LIST,
        exclude_self=False,
        USE_UNLABELED_POOL=USE_UNLABELED_POOL_FOR_SCALER,
        EXCLUDE_SELF_FROM_UNLABELED=True
    )

    missing_sim_cols = [c for c in sim_cols if c not in pred_sim_map.columns]
    if missing_sim_cols:
        raise ValueError(f"Prediction sim map missing columns used in training: {missing_sim_cols}")

    df_pred = df_pred.merge(pred_sim_map[["catalyst_id"] + sim_cols], on="catalyst_id", how="left")

    # coverage distance: distance to nearest labeled training catalyst prototype
    if "sim_lab_nn1_dist_min" in df_pred.columns:
        df_pred["coverage_dist"] = df_pred["sim_lab_nn1_dist_min"]
    else:
        df_pred["coverage_dist"] = np.nan

    for col in CATALYST_FEATURE_COLS:
        df_pred[col] = pd.to_numeric(df_pred[col], errors="coerce")

    X_pred_cat_raw = df_pred[CATALYST_FEATURE_COLS].fillna(fit_medians_raw).to_numpy(dtype=np.float32)
    X_pred_cat_raw = raw_scaler.transform(X_pred_cat_raw).astype(np.float32)
    X_pred_sim = df_pred[sim_cols].to_numpy(dtype=np.float32)

    if USE_FP:
        X_pred_fp = build_fingerprint_matrix(df_pred["substrate_SMILES"], n_bits=FP_BITS, radius=FP_RADIUS)
        X_pred = np.hstack([X_pred_cat_raw, X_pred_sim, X_pred_fp]).astype(np.float32)
    else:
        X_pred = np.hstack([X_pred_cat_raw, X_pred_sim]).astype(np.float32)

    if X_pred.shape[1] != X_train.shape[1]:
        raise ValueError(f"Feature dimension mismatch: train={X_train.shape[1]}, pred={X_pred.shape[1]}")

    print(f"[INFO] Prediction matrix: {X_pred.shape}")
    y_pred = model.predict(X_pred)

    df_pred["pred_ABS_delta_G"] = y_pred
    # df_pred["pred_abs_ee_percent_298K"] = abs_delta_g_to_ee_percent(df_pred["pred_ABS_delta_G"], temperature_k=298.15)

    useful_sim_cols = [
        c for c in [
            "coverage_dist",
            "sim_lab_nn1_dist_min",
            "sim_lab_nn3_dist_mean",
            "sim_lab_nn5_dist_mean",
            "sim_lab_ymean_k1",
            "sim_lab_ymean_k3",
            "sim_lab_neighbor_stdmean_k1",
            "sim_confidence",
            "sim_unlab_nn1_dist_min",
            "sim_unlab_nn5_dist_mean",
            "sim_support_ratio_lab3_unlab5",
        ]
        if c in df_pred.columns
    ]

    id_cols = [
        c for c in ["catalyst_id", "catalyst_name", "Spiro_chiral", "substrate_SMILES"]
        if c in df_pred.columns
    ]

    output_cols = id_cols + ["pred_ABS_delta_G", "pred_abs_ee_percent_298K"] + useful_sim_cols + CATALYST_FEATURE_COLS
    output_cols = [c for c in output_cols if c in df_pred.columns]

    result_df = df_pred[output_cols].copy()
    result_df = result_df.sort_values("pred_ABS_delta_G", ascending=False).reset_index(drop=True)
    result_df["rank_by_pred_ABS_delta_G"] = np.arange(1, len(result_df) + 1)

    out_csv = os.path.join(OUTPUT_DIR, "generated_catalyst_predictions_for_O_C_C_CC.csv")
    top_csv = os.path.join(OUTPUT_DIR, "top50_generated_catalysts_for_O_C_C_CC.csv")
    result_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    result_df.head(50).to_csv(top_csv, index=False, encoding="utf-8-sig")

    joblib.dump(model, os.path.join(OUTPUT_DIR, "final_xgb_model_all_labeled.joblib"))
    joblib.dump(raw_scaler, os.path.join(OUTPUT_DIR, "final_raw_catalyst_scaler.joblib"))

    meta = {
        "labeled_path": LABELED_PATH,
        "unlabeled_path": UNLABELED_PATH,
        "target_substrate_smiles": TARGET_SUBSTRATE_SMILES,
        "n_labeled_valid_reactions": int(len(df_labeled)),
        "n_labeled_unique_catalysts": int(df_labeled["catalyst_id"].nunique()),
        "n_predicted_generated_catalysts": int(len(result_df)),
        "catalyst_feature_cols": CATALYST_FEATURE_COLS,
        "similarity_feature_cols": sim_cols,
        "k_list": K_LIST,
        "use_fp": USE_FP,
        "fp_bits": FP_BITS if USE_FP else None,
        "fp_radius": FP_RADIUS if USE_FP else None,
        "xgb_params": XGB_PARAMS,
        "sim_artifacts_train": sim_artifacts,
        "sim_artifacts_prediction": pred_sim_artifacts,
        "note": "Final model trained on all valid labeled data for candidate ranking. CV results should be used separately for performance reporting.",
    }

    with open(os.path.join(OUTPUT_DIR, "prediction_run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("\n[INFO] Prediction finished.")
    print(f"[INFO] Full prediction CSV: {out_csv}")
    print(f"[INFO] Top-50 CSV: {top_csv}")
    show_cols = [c for c in ["rank_by_pred_ABS_delta_G", "catalyst_id", "catalyst_name", "pred_ABS_delta_G", "pred_abs_ee_percent_298K"] if c in result_df.columns]
    print("\n[Top 10 predicted catalysts]")
    print(result_df.head(10)[show_cols])


if __name__ == "__main__":
    main()
