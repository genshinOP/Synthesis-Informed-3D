import os
import json
import joblib
import random
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import GroupKFold
from sklearn.model_selection import train_test_split

from xgboost import XGBRegressor

from rdkit import Chem
from rdkit.Chem import AllChem


# =========================================================
# 路径设置
# =========================================================
LABELED_PATH = r"descriptor_labeled_dataset.xlsx"
UNLABELED_PATH = r"descriptor_unlabeled_dataset.xlsx"
OUTPUT_DIR = r"similarity_mapping_abs_dg_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================================================
# 全局参数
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
# =========================================================
# 随机种子
# =========================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)

set_seed(RANDOM_STATE)


# =========================================================
# 工具函数
# =========================================================
def load_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xlsx":
        return pd.read_excel(path)
    elif ext == ".csv":
        return pd.read_csv(path)
    else:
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
        return arr

    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    for i in fp.GetOnBits():
        arr[i] = 1.0
    return arr


def build_fingerprint_matrix(smiles_series, n_bits=256, radius=2):
    fps = [smiles_to_morgan_fp(s, n_bits=n_bits, radius=radius) for s in smiles_series]
    return np.vstack(fps)


def evaluate_regression(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {
        "RMSE": float(rmse),
        "MAE": float(mae),
        # "R2": float(r2),
    }


def weighted_mean(values, weights):
    return np.sum(values * weights, axis=1) / (np.sum(weights, axis=1) + EPS)


def weighted_std(values, weights):
    mu = weighted_mean(values, weights)[:, None]
    var = np.sum(weights * (values - mu) ** 2, axis=1) / (np.sum(weights, axis=1) + EPS)
    return np.sqrt(var)


# =========================================================
# 催化剂特征列
# =========================================================
CATALYST_FEATURE_COLS = [
    "Vbur_total",
    "Vbur_Q1",
    "Vbur_Q2",
    "Vbur_Q3",
    "Vbur_Q4",
    "Vbur_Q5",
    "Vbur_Q6",
    "Vbur_Q7",
    "Vbur_Q8",
    "Vbur_upper",
    "Vbur_lower",
    "DeltaVbur_octant",
    "StdVbur_octant",
    "d_Ir_P",
    "d_Ir_N_fixed",
    "d_Ir_X",
    "spiro_dihedral_deg",
    "spiro_chirality_pm1",
    "X_type_N",
    "X_type_P",
    "X_type_S",
]


# =========================================================
# 催化剂级别 target 聚合
# 关键：解决“同一 catalyst 有多个 y”
# =========================================================
def build_train_catalyst_prototypes(df_train, feature_cols, target_col="ABS_delta_G"):
    """
    输出每个训练 catalyst 的 prototype：
    - catalyst raw descriptors
    - catalyst-level target mean/std/count
    """
    agg_target = (
        df_train.groupby("catalyst_id")[target_col]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={
            "mean": "cat_target_mean",
            "std": "cat_target_std",
            "count": "cat_target_count",
        })
    )
    agg_target["cat_target_std"] = agg_target["cat_target_std"].fillna(0.0)

    cat_desc = (
        df_train.drop_duplicates(subset=["catalyst_id"])[["catalyst_id"] + feature_cols]
        .copy()
    )

    df_proto = cat_desc.merge(agg_target, on="catalyst_id", how="left")
    return df_proto


# =========================================================
# 数值化
# =========================================================
def prepare_numeric_feature_table(df, feature_cols):
    out = df.copy()
    for col in feature_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


# =========================================================
# 相似性映射特征
# 核心思想：
# 1. 用 train catalyst prototypes 做监督对齐的邻域映射
# 2. 用 unlabeled catalysts 提供背景密度/support信息
# 3. 对 train query 自身必须排除 self，避免泄漏
# =========================================================
def build_similarity_mapping_features(
    df_query_unique,
    df_train_proto,
    df_unlabeled_unique,
    feature_cols,
    k_list=(1, 3, 5),
    exclude_self=False,
    USE_UNLABELED_POOL = False
):
    # df_query_unique = prepare_numeric_feature_table(df_query_unique, feature_cols)
    # df_train_proto = prepare_numeric_feature_table(df_train_proto, feature_cols)
    # df_unlabeled_unique = prepare_numeric_feature_table(df_unlabeled_unique, feature_cols)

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

    fit_medians = fit_pool.median(numeric_only=True) # 中位数

    X_fit = fit_pool.fillna(fit_medians).to_numpy(dtype=np.float32)
    X_train_proto = df_train_proto[feature_cols].fillna(fit_medians).to_numpy(dtype=np.float32)
    X_query = df_query_unique[feature_cols].fillna(fit_medians).to_numpy(dtype=np.float32)
    X_unlab = df_unlabeled_unique[feature_cols].fillna(fit_medians).to_numpy(dtype=np.float32)

    scaler = StandardScaler()
    Z_fit = scaler.fit_transform(X_fit)
    Z_train_proto = scaler.transform(X_train_proto)
    Z_query = scaler.transform(X_query)
    Z_unlab = scaler.transform(X_unlab)

    # 距离：query -> train prototypes
    D_lab = pairwise_distances(Z_query, Z_train_proto, metric="euclidean")

    # 训练集自身构造特征时，排除 self
    if exclude_self:
        query_ids = df_query_unique["catalyst_id"].astype(str).to_numpy()
        train_ids = df_train_proto["catalyst_id"].astype(str).to_numpy()

        for i, qid in enumerate(query_ids):
            same_mask = (train_ids == qid)
            D_lab[i, same_mask] = np.inf

    y_proto_mean = df_train_proto["cat_target_mean"].to_numpy(dtype=np.float32)
    y_proto_std = df_train_proto["cat_target_std"].to_numpy(dtype=np.float32)
    y_proto_count = df_train_proto["cat_target_count"].to_numpy(dtype=np.float32)

    feat = pd.DataFrame({
        "catalyst_id": df_query_unique["catalyst_id"].astype(str).to_numpy()
    })

    n_train_proto = len(df_train_proto)

    for k in k_list:
        k_use = min(k, max(1, n_train_proto - 1 if exclude_self else n_train_proto))

        idx = np.argsort(D_lab, axis=1)[:, :k_use]  # 找最近的 k_use 个邻居序号
        d_k = np.take_along_axis(D_lab, idx, axis=1)  # 按照给定的索引数组 idx，从原数组 D_lab 中提取对应位置的值

        y_mean_k = y_proto_mean[idx]
        y_std_k = y_proto_std[idx]
        y_count_k = y_proto_count[idx]

        w = 1.0 / (d_k + EPS)

        # sigma = np.median(D_lab)  # Gaussian kernel平滑
        # w = np.exp(-(d_k ** 2) / (2 * sigma ** 2))  # Gaussian kernel平滑

        feat[f"sim_lab_nn{k}_dist_min"] = d_k.min(axis=1)
        feat[f"sim_lab_nn{k}_dist_mean"] = d_k.mean(axis=1)
        feat[f"sim_lab_nn{k}_dist_max"] = d_k.max(axis=1)

        feat[f"sim_lab_ymean_k{k}"] = weighted_mean(y_mean_k, w)  # 邻居cat_target_mean的加权均值
        feat[f"sim_lab_ystd_k{k}"] = weighted_std(y_mean_k, w)    # 邻居cat_target_mean的加权标准差

        feat[f"sim_lab_neighbor_stdmean_k{k}"] = weighted_mean(y_std_k, w)  # 邻居cat_target_std的加权平均
        feat[f"sim_lab_neighbor_countmean_k{k}"] = weighted_mean(y_count_k, w)  # 邻居cat_target_count的加权平均

        feat[f"sim_lab_weight_concentration_k{k}"] = np.max(w, axis=1) / (np.sum(w, axis=1) + EPS)  # 权重集中度

        # feat["sim_lab_effective_k"] = (np.sum(w, axis=1) ** 2) / np.sum(w ** 2, axis=1)

        feat["sim_confidence"] = 1.0 / (feat["sim_lab_nn1_dist_min"] + 1e-6)

        feat["sim_vs_raw_ratio"] = (
                feat["sim_lab_ymean_k1"] /
                (df_query_unique["Vbur_total"] + 1e-6)
        )
        # 把最近邻给出的 target 均值，与 query 自己的 Vbur_total 做一个比例

    # 距离：query -> unlabeled pool
    if USE_UNLABELED_POOL and len(df_unlabeled_unique) > 0:
        D_unlab = pairwise_distances(Z_query, Z_unlab, metric="euclidean")  # 计算 query 到无标签池的距离

        for k in [1, 3, 5, 10]:
            k_use = min(k, len(df_unlabeled_unique))
            idx = np.argsort(D_unlab, axis=1)[:, :k_use]
            d_k = np.take_along_axis(D_unlab, idx, axis=1)

            feat[f"sim_unlab_nn{k}_dist_min"] = d_k.min(axis=1)
            feat[f"sim_unlab_nn{k}_dist_mean"] = d_k.mean(axis=1)

        # 支撑度：query 更接近 labeled 还是只是处在 unlabeled 密集区
        if "sim_lab_nn3_dist_mean" in feat.columns and "sim_unlab_nn5_dist_mean" in feat.columns:
            feat["sim_support_ratio_lab3_unlab5"] = (
                feat["sim_lab_nn3_dist_mean"] / (feat["sim_unlab_nn5_dist_mean"] + EPS)
            )

    else:
        pass
        # for k in [1, 3, 5, 10]:
        #     feat[f"sim_unlab_nn{k}_dist_min"] = 0.0
        #     feat[f"sim_unlab_nn{k}_dist_mean"] = 0.0
        # feat["sim_support_ratio_lab3_unlab5"] = 0.0

    drop_cols = [
        "sim_lab_nn1_dist_mean",
        "sim_lab_nn1_dist_max",
        "sim_lab_nn3_dist_min",
        "sim_lab_nn5_dist_min",
        # 'sim_lab_ystd_k1',
        # 'sim_lab_weight_concentration_k1',
        # 'sim_unlab_nn1_dist_mean',
        "sim_unlab_nn3_dist_min",
        "sim_unlab_nn5_dist_min",
        "sim_unlab_nn10_dist_min",
    ]

    feat.drop(columns=[c for c in drop_cols if c in feat.columns], inplace=True)

    feature_cols_out = [c for c in feat.columns if c != "catalyst_id"]

    artifacts = {
        "fit_medians": fit_medians.to_dict(),
        "feature_cols_out": feature_cols_out,
        "n_query": int(len(df_query_unique)),
        "n_train_proto": int(len(df_train_proto)),
        "n_unlabeled_unique": int(len(df_unlabeled_unique)),
    }

    return feat, artifacts


# =========================================================
# GroupKFold 交叉验证
# =========================================================

def group_kfold_cross_validation(X, y, groups, xgb_params, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)

    rmse_list = []
    mae_list = []
    r2_list = []

    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups), 1):
        X_train_cv, X_test_cv = X[train_idx], X[test_idx]
        y_train_cv, y_test_cv = y[train_idx], y[test_idx]

        model = XGBRegressor(**xgb_params)
        model.fit(X_train_cv, y_train_cv, verbose=False)

        y_pred = model.predict(X_test_cv)

        rmse = np.sqrt(mean_squared_error(y_test_cv, y_pred))
        mae = mean_absolute_error(y_test_cv, y_pred)
        r2 = r2_score(y_test_cv, y_pred)

        rmse_list.append(rmse)
        mae_list.append(mae)
        r2_list.append(r2)

        fold_results.append({
            "Fold": fold,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2
        })

        print(f"[Fold {fold}] RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")

    summary = {
        "RMSE_mean": float(np.mean(rmse_list)),
        "RMSE_std": float(np.std(rmse_list)),
        "MAE_mean": float(np.mean(mae_list)),
        "MAE_std": float(np.std(mae_list)),
        "R2_mean": float(np.mean(r2_list)),
        "R2_std": float(np.std(r2_list)),
    }

    print("\n[GroupKFold Summary]")
    for k, v in summary.items():
        print(f"{k}: {v:.4f}")

    return pd.DataFrame(fold_results), summary

def group_kfold_cross_validation_with_rebuild(
    df_labeled_full,
    df_unlabeled_unique,
    catalyst_feature_cols,
    xgb_params,
    use_fp=True,
    fp_bits=256,
    fp_radius=2,
    k_list=(1, 3, 5),
    n_splits=5,
    output_dir=None,
):
    """
    针对 similarity mapping 的正确 GroupKFold:
    每一折内部重新构建 prototype / similarity features / raw scaler / fingerprint
    """

    groups_all = df_labeled_full["catalyst_id"].astype(str).to_numpy()
    y_all = df_labeled_full["ABS_delta_G"].to_numpy(dtype=np.float32)

    gkf = GroupKFold(n_splits=n_splits)

    fold_results = []
    oof_parts = []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(df_labeled_full, y_all, groups_all), 1):
        print(f"\n[INFO] ===== Fold {fold}/{n_splits} =====")

        # -------------------------------------------------
        # 1) 当前 fold 的 train/test 原始表
        # -------------------------------------------------
        df_train_cv = df_labeled_full.iloc[train_idx].copy().reset_index(drop=True)
        df_test_cv = df_labeled_full.iloc[test_idx].copy().reset_index(drop=True)

        print(f"[Fold {fold}] train samples: {len(df_train_cv)}")
        print(f"[Fold {fold}] test  samples: {len(df_test_cv)}")
        print(f"[Fold {fold}] train catalysts: {df_train_cv['catalyst_id'].nunique()}")
        print(f"[Fold {fold}] test  catalysts: {df_test_cv['catalyst_id'].nunique()}")

        df_train_unique_cv = df_train_cv.drop_duplicates(subset=["catalyst_id"]).copy()
        df_test_unique_cv = df_test_cv.drop_duplicates(subset=["catalyst_id"]).copy()

        # -------------------------------------------------
        # 2) 当前 fold 的 train prototypes
        # -------------------------------------------------
        df_train_proto_cv = build_train_catalyst_prototypes(
            df_train_cv,
            feature_cols=catalyst_feature_cols,
            target_col="ABS_delta_G"
        )

        # -------------------------------------------------
        # 3) 当前 fold 重新构建 sim features
        #    train 要 exclude_self=True
        #    test  要 exclude_self=False
        # -------------------------------------------------
        train_sim_map_cv, _ = build_similarity_mapping_features(
            df_query_unique=df_train_unique_cv,
            df_train_proto=df_train_proto_cv,
            df_unlabeled_unique=df_unlabeled_unique,
            feature_cols=catalyst_feature_cols,
            k_list=k_list,
            exclude_self=True,
            USE_UNLABELED_POOL=True
        )

        test_sim_map_cv, _ = build_similarity_mapping_features(
            df_query_unique=df_test_unique_cv,
            df_train_proto=df_train_proto_cv,
            df_unlabeled_unique=df_unlabeled_unique,
            feature_cols=catalyst_feature_cols,
            k_list=k_list,
            exclude_self=False,
            USE_UNLABELED_POOL=True
        )

        sim_cols_cv = [c for c in train_sim_map_cv.columns if c != "catalyst_id"]

        # merge 回 reaction-level
        df_train_cv = df_train_cv.merge(train_sim_map_cv, on="catalyst_id", how="left")
        df_test_cv = df_test_cv.merge(test_sim_map_cv, on="catalyst_id", how="left")

        # -------------------------------------------------
        # 4) 原始 catalyst 特征（当前 fold 单独 scaler）
        # -------------------------------------------------
        for col in catalyst_feature_cols:
            df_train_cv[col] = pd.to_numeric(df_train_cv[col], errors="coerce")
            df_test_cv[col] = pd.to_numeric(df_test_cv[col], errors="coerce")
            df_unlabeled_unique[col] = pd.to_numeric(df_unlabeled_unique[col], errors="coerce")

        fit_medians_raw_cv = pd.concat(
            [df_train_cv[catalyst_feature_cols], df_unlabeled_unique[catalyst_feature_cols]],
            axis=0
        ).median(numeric_only=True)

        X_train_cat_raw_cv = df_train_cv[catalyst_feature_cols].fillna(fit_medians_raw_cv).to_numpy(dtype=np.float32)
        X_test_cat_raw_cv = df_test_cv[catalyst_feature_cols].fillna(fit_medians_raw_cv).to_numpy(dtype=np.float32)

        raw_scaler_cv = StandardScaler()
        X_train_cat_raw_cv = raw_scaler_cv.fit_transform(X_train_cat_raw_cv)
        X_test_cat_raw_cv = raw_scaler_cv.transform(X_test_cat_raw_cv)

        # -------------------------------------------------
        # 5) sim 特征矩阵
        # -------------------------------------------------
        X_train_sim_cv = df_train_cv[sim_cols_cv].to_numpy(dtype=np.float32)
        X_test_sim_cv = df_test_cv[sim_cols_cv].to_numpy(dtype=np.float32)

        # -------------------------------------------------
        # 6) substrate fingerprint（当前 fold 分别计算）
        # -------------------------------------------------
        if use_fp:
            X_train_fp_cv = build_fingerprint_matrix(
                df_train_cv["substrate_SMILES"],
                n_bits=fp_bits,
                radius=fp_radius
            ).astype(np.float32)

            X_test_fp_cv = build_fingerprint_matrix(
                df_test_cv["substrate_SMILES"],
                n_bits=fp_bits,
                radius=fp_radius
            ).astype(np.float32)

            X_train_cv_final = np.hstack([
                X_train_cat_raw_cv,
                X_train_sim_cv,
                X_train_fp_cv
            ]).astype(np.float32)

            X_test_cv_final = np.hstack([
                X_test_cat_raw_cv,
                X_test_sim_cv,
                X_test_fp_cv
            ]).astype(np.float32)

        else:
            X_train_cv_final = np.hstack([
                X_train_cat_raw_cv,
                X_train_sim_cv
            ]).astype(np.float32)

            X_test_cv_final = np.hstack([
                X_test_cat_raw_cv,
                X_test_sim_cv
            ]).astype(np.float32)

        y_train_cv = df_train_cv["ABS_delta_G"].to_numpy(dtype=np.float32)
        y_test_cv = df_test_cv["ABS_delta_G"].to_numpy(dtype=np.float32)

        # -------------------------------------------------
        # 7) 训练与评估
        # -------------------------------------------------
        model_cv = XGBRegressor(**xgb_params)
        model_cv.fit(X_train_cv_final, y_train_cv, verbose=False)

        y_pred_cv = model_cv.predict(X_test_cv_final)

        rmse = np.sqrt(mean_squared_error(y_test_cv, y_pred_cv))
        mae = mean_absolute_error(y_test_cv, y_pred_cv)
        r2 = r2_score(y_test_cv, y_pred_cv)

        print(f"[Fold {fold}] RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")

        fold_results.append({
            "Fold": fold,
            "n_train_samples": len(df_train_cv),
            "n_test_samples": len(df_test_cv),
            "n_train_catalysts": int(df_train_cv["catalyst_id"].nunique()),
            "n_test_catalysts": int(df_test_cv["catalyst_id"].nunique()),
            "RMSE": float(rmse),
            "MAE": float(mae),
            "R2": float(r2),
        })

        fold_pred_df = df_test_cv[[
            "catalyst_id", "catalyst_name", "Spiro_chiral",
            "substrate_SMILES", "ABS_delta_G"
        ]].copy()
        fold_pred_df["pred_ABS_delta_G"] = y_pred_cv
        fold_pred_df["Fold"] = fold
        oof_parts.append(fold_pred_df)

    # -------------------------------------------------
    # 8) 汇总
    # -------------------------------------------------
    fold_df = pd.DataFrame(fold_results)

    summary = {
        "RMSE_mean": float(fold_df["RMSE"].mean()),
        "RMSE_std": float(fold_df["RMSE"].std(ddof=0)),
        "MAE_mean": float(fold_df["MAE"].mean()),
        "MAE_std": float(fold_df["MAE"].std(ddof=0)),
        "R2_mean": float(fold_df["R2"].mean()),
        "R2_std": float(fold_df["R2"].std(ddof=0)),
    }

    print("\n[GroupKFold Summary]")
    for k, v in summary.items():
        print(f"{k}: {v:.4f}")

    oof_df = pd.concat(oof_parts, axis=0, ignore_index=True)

    if output_dir is not None:
        fold_df.to_csv(
            os.path.join(output_dir, "groupkfold_results_rebuild.csv"),
            index=False,
            encoding="utf-8-sig"
        )
        oof_df.to_csv(
            os.path.join(output_dir, "groupkfold_oof_predictions_rebuild.csv"),
            index=False,
            encoding="utf-8-sig"
        )
        with open(os.path.join(output_dir, "groupkfold_summary_rebuild.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    return fold_df, summary, oof_df


# =========================================================
# 测试工具函数
# =========================================================
def calc_metrics(y_true, y_pred):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def summarize_metrics(df, y_col="ABS_delta_G", pred_col="pred_ABS_delta_G"):
    return calc_metrics(df[y_col].values, df[pred_col].values)


# =========================================================
# 单次 split / 单个 fold 的建模函数
# 关键点：
# - with_sim=True: 当前 train fold 内重建 sim 特征
# - with_sim=False: 不使用 sim 特征
# - 返回 test 预测结果，并可带 coverage_dist 方便 far/near 分析
# =========================================================
def run_one_split_model(
    df_train,
    df_test,
    df_unlabeled_unique,
    catalyst_feature_cols,
    xgb_params,
    use_fp=True,
    fp_bits=256,
    fp_radius=2,
    k_list=(1, 3, 5),
    with_sim=True,
):
    df_train = df_train.copy().reset_index(drop=True)
    df_test = df_test.copy().reset_index(drop=True)
    df_unlabeled_unique = df_unlabeled_unique.copy().reset_index(drop=True)

    df_train_unique = df_train.drop_duplicates(subset=["catalyst_id"]).copy()
    df_test_unique = df_test.drop_duplicates(subset=["catalyst_id"]).copy()

    # -------------------------------------------------
    # 1) 原始 catalyst 特征数值化 + scaler
    # -------------------------------------------------
    for col in catalyst_feature_cols:
        df_train[col] = pd.to_numeric(df_train[col], errors="coerce")
        df_test[col] = pd.to_numeric(df_test[col], errors="coerce")
        df_unlabeled_unique[col] = pd.to_numeric(df_unlabeled_unique[col], errors="coerce")

    fit_medians_raw = pd.concat(
        [df_train[catalyst_feature_cols], df_unlabeled_unique[catalyst_feature_cols]],
        axis=0
    ).median(numeric_only=True)

    X_train_cat_raw = df_train[catalyst_feature_cols].fillna(fit_medians_raw).to_numpy(dtype=np.float32)
    X_test_cat_raw = df_test[catalyst_feature_cols].fillna(fit_medians_raw).to_numpy(dtype=np.float32)

    raw_scaler = StandardScaler()
    X_train_cat_raw = raw_scaler.fit_transform(X_train_cat_raw)
    X_test_cat_raw = raw_scaler.transform(X_test_cat_raw)

    # -------------------------------------------------
    # 2) sim 特征
    # -------------------------------------------------
    if with_sim:
        df_train_proto = build_train_catalyst_prototypes(
            df_train,
            feature_cols=catalyst_feature_cols,
            target_col="ABS_delta_G"
        )

        train_sim_map, _ = build_similarity_mapping_features(
            df_query_unique=df_train_unique,
            df_train_proto=df_train_proto,
            df_unlabeled_unique=df_unlabeled_unique,
            feature_cols=catalyst_feature_cols,
            k_list=k_list,
            exclude_self=True,
            USE_UNLABELED_POOL=True
        )

        test_sim_map, _ = build_similarity_mapping_features(
            df_query_unique=df_test_unique,
            df_train_proto=df_train_proto,
            df_unlabeled_unique=df_unlabeled_unique,
            feature_cols=catalyst_feature_cols,
            k_list=k_list,
            exclude_self=False,
            USE_UNLABELED_POOL=True
        )

        sim_cols = [c for c in train_sim_map.columns if c != "catalyst_id"]

        df_train = df_train.merge(train_sim_map, on="catalyst_id", how="left")
        df_test = df_test.merge(test_sim_map, on="catalyst_id", how="left")

        X_train_sim = df_train[sim_cols].to_numpy(dtype=np.float32)
        X_test_sim = df_test[sim_cols].to_numpy(dtype=np.float32)

        # coverage distance 供 far/near 分析使用
        coverage_col = "sim_lab_nn1_dist_min"
        # coverage_col = "sim_lab_nn3_dist_mean"
        if coverage_col in df_test.columns:
            coverage_dist = df_test[coverage_col].values.astype(np.float32)
        else:
            coverage_dist = np.full(len(df_test), np.nan, dtype=np.float32)
    else:
        sim_cols = []
        X_train_sim = None
        X_test_sim = None
        coverage_dist = np.full(len(df_test), np.nan, dtype=np.float32)

    # -------------------------------------------------
    # 3) substrate fingerprint
    # -------------------------------------------------
    if use_fp:
        X_train_fp = build_fingerprint_matrix(
            df_train["substrate_SMILES"],
            n_bits=fp_bits,
            radius=fp_radius
        ).astype(np.float32)

        X_test_fp = build_fingerprint_matrix(
            df_test["substrate_SMILES"],
            n_bits=fp_bits,
            radius=fp_radius
        ).astype(np.float32)
    else:
        X_train_fp = None
        X_test_fp = None

    # -------------------------------------------------
    # 4) 拼接最终特征
    # -------------------------------------------------
    parts_train = [X_train_cat_raw]
    parts_test = [X_test_cat_raw]

    if with_sim:
        parts_train.append(X_train_sim)
        parts_test.append(X_test_sim)

    if use_fp:
        parts_train.append(X_train_fp)
        parts_test.append(X_test_fp)

    X_train = np.hstack(parts_train).astype(np.float32)
    X_test = np.hstack(parts_test).astype(np.float32)

    y_train = df_train["ABS_delta_G"].to_numpy(dtype=np.float32)
    y_test = df_test["ABS_delta_G"].to_numpy(dtype=np.float32)

    # -------------------------------------------------
    # 5) 训练模型
    # -------------------------------------------------
    model = XGBRegressor(**xgb_params)
    model.fit(X_train, y_train, verbose=False)

    y_pred_test = model.predict(X_test)
    test_metrics = calc_metrics(y_test, y_pred_test)

    pred_df = df_test[[
        "catalyst_id", "catalyst_name", "Spiro_chiral",
        "substrate_SMILES", "ABS_delta_G"
    ]].copy()
    pred_df["pred_ABS_delta_G"] = y_pred_test
    pred_df["coverage_dist"] = coverage_dist
    pred_df["with_sim"] = int(with_sim)

    return {
        "metrics": test_metrics,
        "pred_df": pred_df,
    }


# =========================================================
# 1) Paired GroupKFold comparison
# 同一 folds 下，比较 with_sim vs without_sim
# =========================================================
def paired_groupkfold_comparison(
    df_labeled_full,
    df_unlabeled_unique,
    catalyst_feature_cols,
    xgb_params,
    use_fp=True,
    fp_bits=256,
    fp_radius=2,
    k_list=(1, 3, 5),
    n_splits=5,
    output_dir=None,
):
    groups_all = df_labeled_full["catalyst_id"].astype(str).to_numpy()
    y_all = df_labeled_full["ABS_delta_G"].to_numpy(dtype=np.float32)

    gkf = GroupKFold(n_splits=n_splits)

    fold_rows = []  # 每一折的指标汇总
    oof_sim_parts = []  # 每一折 with_sim 模型的测试集预测
    oof_nosim_parts = []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(df_labeled_full, y_all, groups_all), 1):
        print(f"\n[INFO] ===== Paired GroupKFold Fold {fold}/{n_splits} =====")

        df_train_cv = df_labeled_full.iloc[train_idx].copy().reset_index(drop=True)
        df_test_cv = df_labeled_full.iloc[test_idx].copy().reset_index(drop=True)

        out_sim = run_one_split_model(
            df_train=df_train_cv,
            df_test=df_test_cv,
            df_unlabeled_unique=df_unlabeled_unique,
            catalyst_feature_cols=catalyst_feature_cols,
            xgb_params=xgb_params,
            use_fp=use_fp,
            fp_bits=fp_bits,
            fp_radius=fp_radius,
            k_list=k_list,
            with_sim=True,
        )

        out_nosim = run_one_split_model(
            df_train=df_train_cv,
            df_test=df_test_cv,
            df_unlabeled_unique=df_unlabeled_unique,
            catalyst_feature_cols=catalyst_feature_cols,
            xgb_params=xgb_params,
            use_fp=use_fp,
            fp_bits=fp_bits,
            fp_radius=fp_radius,
            k_list=k_list,
            with_sim=False,
        )

        m_sim = out_sim["metrics"]
        m_nosim = out_nosim["metrics"]

        row = {
            "Fold": fold,
            "n_train_samples": len(df_train_cv),
            "n_test_samples": len(df_test_cv),
            "n_train_catalysts": int(df_train_cv["catalyst_id"].nunique()),
            "n_test_catalysts": int(df_test_cv["catalyst_id"].nunique()),

            "RMSE_sim": m_sim["RMSE"],
            "MAE_sim": m_sim["MAE"],
            # "R2_sim": m_sim["R2"],

            "RMSE_nosim": m_nosim["RMSE"],
            "MAE_nosim": m_nosim["MAE"],
            # "R2_nosim": m_nosim["R2"],

            "delta_RMSE": m_nosim["RMSE"] - m_sim["RMSE"],  # >0 则 sim 好
            "delta_MAE": m_nosim["MAE"] - m_sim["MAE"],    # >0 则 sim 好
            # "delta_R2": m_sim["R2"] - m_nosim["R2"],       # >0 则 sim 好
        }
        fold_rows.append(row)

        sim_df = out_sim["pred_df"].copy()
        sim_df["Fold"] = fold
        oof_sim_parts.append(sim_df)  # 保存当前折 sim 模型的 OOF 预测

        nosim_df = out_nosim["pred_df"].copy()
        nosim_df["Fold"] = fold
        oof_nosim_parts.append(nosim_df)  # 保存当前折 no_sim 模型的 OOF 预测

        print(
            f"[Fold {fold}] "
            f"sim RMSE={m_sim['RMSE']:.4f}, MAE={m_sim['MAE']:.4f} | "
            f"nosim RMSE={m_nosim['RMSE']:.4f}, MAE={m_nosim['MAE']:.4f}"
        )

    fold_df = pd.DataFrame(fold_rows)
    oof_sim = pd.concat(oof_sim_parts, axis=0, ignore_index=True)
    oof_nosim = pd.concat(oof_nosim_parts, axis=0, ignore_index=True)

    summary = {
        "RMSE_sim_mean": float(fold_df["RMSE_sim"].mean()),
        "RMSE_sim_std": float(fold_df["RMSE_sim"].std(ddof=1)),
        "MAE_sim_mean": float(fold_df["MAE_sim"].mean()),
        "MAE_sim_std": float(fold_df["MAE_sim"].std(ddof=1)),

        "RMSE_nosim_mean": float(fold_df["RMSE_nosim"].mean()),
        "RMSE_nosim_std": float(fold_df["RMSE_nosim"].std(ddof=1)),
        "MAE_nosim_mean": float(fold_df["MAE_nosim"].mean()),
        "MAE_nosim_std": float(fold_df["MAE_nosim"].std(ddof=1)),

        "delta_RMSE_mean": float(fold_df["delta_RMSE"].mean()),
        "delta_MAE_mean": float(fold_df["delta_MAE"].mean()),
        "sim_win_count_RMSE": int((fold_df["delta_RMSE"] > 0).sum()),
        "sim_win_count_MAE": int((fold_df["delta_MAE"] > 0).sum()),
        "n_folds": int(n_splits),
    }

    print("\n[Paired GroupKFold Summary]")
    for k, v in summary.items():
        print(f"{k}: {v}")

    if output_dir is not None:
        fold_df.to_csv(
            os.path.join(output_dir, "paired_groupkfold_foldwise_comparison.csv"),
            index=False,
            encoding="utf-8-sig"
        )
        oof_sim.to_csv(
            os.path.join(output_dir, "paired_groupkfold_oof_sim.csv"),
            index=False,
            encoding="utf-8-sig"
        )
        oof_nosim.to_csv(
            os.path.join(output_dir, "paired_groupkfold_oof_nosim.csv"),
            index=False,
            encoding="utf-8-sig"
        )
        with open(os.path.join(output_dir, "paired_groupkfold_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    return fold_df, summary, oof_sim, oof_nosim


# =========================================================
# 2) Far vs Near 子集分析
# 用 with_sim 模型得到的 coverage_dist 来定义 near/far
# 然后对 sim / nosim 在相同样本子集上分别算指标
# =========================================================
def far_near_subset_analysis(
    oof_sim,
    oof_nosim,
    quantile=0.5,
    output_dir=None,
):
    oof_sim = oof_sim.copy()
    oof_nosim = oof_nosim.copy()

    key_cols = ["Fold", "catalyst_id", "substrate_SMILES"]

    # -------------------------------------------------
    # 1) 识别 sim 里的 coverage_dist
    # -------------------------------------------------
    coverage_col = None
    if "coverage_dist" in oof_sim.columns:
        coverage_col = "coverage_dist"
    else:
        cand = [c for c in oof_sim.columns if "coverage_dist" in c]
        if len(cand) == 1:
            coverage_col = cand[0]
        elif len(cand) > 1:
            coverage_col = cand[0]

    if coverage_col is None:
        raise ValueError(
            f"oof_sim 中未找到 coverage_dist 列。当前列名：{list(oof_sim.columns)}"
        )

    if coverage_col != "coverage_dist":
        oof_sim = oof_sim.rename(columns={coverage_col: "coverage_dist"})

    # -------------------------------------------------
    # 2) 建立参考表
    # -------------------------------------------------
    ref = oof_sim[key_cols + ["coverage_dist"]].drop_duplicates(subset=key_cols).copy()  # 按照key_cols找独立样本

    # -------------------------------------------------
    # 3) 删除 no-sim 里原本的 coverage_dist，避免 merge 冲突
    # -------------------------------------------------
    conflict_cols = [c for c in oof_nosim.columns if "coverage_dist" in c]
    if len(conflict_cols) > 0:
        oof_nosim = oof_nosim.drop(columns=conflict_cols)

    # -------------------------------------------------
    # 4) 映射 coverage_dist 到 no-sim
    # -------------------------------------------------
    oof_nosim = oof_nosim.merge(
        ref,
        on=key_cols,
        how="left"
    )

    if "coverage_dist" not in oof_nosim.columns:
        raise ValueError(
            f"oof_nosim 合并后仍未获得 coverage_dist 列。当前列名：{list(oof_nosim.columns)}"
        )

    # -------------------------------------------------
    # 5) coverage_dist 有效性检查
    # -------------------------------------------------
    valid_cov = oof_sim["coverage_dist"].dropna().values
    if len(valid_cov) == 0:
        raise ValueError("oof_sim 的 coverage_dist 全为空，无法进行 far / near 分析。")

    threshold = np.nanquantile(valid_cov, quantile)

    oof_sim["subset"] = np.where(oof_sim["coverage_dist"] >= threshold, "far", "near")
    oof_nosim["subset"] = np.where(oof_nosim["coverage_dist"] >= threshold, "far", "near")

    # -------------------------------------------------
    # 6) 计算指标
    # -------------------------------------------------
    rows = []

    for model_name, df in [("sim", oof_sim), ("nosim", oof_nosim)]:
        for subset_name in ["all", "near", "far"]:
            sub = df.copy() if subset_name == "all" else df[df["subset"] == subset_name].copy()

            if len(sub) == 0:
                continue

            rmse = np.sqrt(mean_squared_error(sub["ABS_delta_G"], sub["pred_ABS_delta_G"]))
            mae = mean_absolute_error(sub["ABS_delta_G"], sub["pred_ABS_delta_G"])
            r2 = r2_score(sub["ABS_delta_G"], sub["pred_ABS_delta_G"])

            rows.append({
                "model": model_name,
                "subset": subset_name,
                "n_samples": int(len(sub)),
                "RMSE": float(rmse),
                "MAE": float(mae),
                "R2": float(r2),
            })

    result_df = pd.DataFrame(rows)

    pivot = result_df.pivot(index="subset", columns="model", values=["RMSE", "MAE", "R2", "n_samples"])
    pivot.columns = [f"{a}_{b}" for a, b in pivot.columns]
    pivot = pivot.reset_index()

    if "RMSE_nosim" in pivot.columns and "RMSE_sim" in pivot.columns:
        pivot["delta_RMSE"] = pivot["RMSE_nosim"] - pivot["RMSE_sim"]
    if "MAE_nosim" in pivot.columns and "MAE_sim" in pivot.columns:
        pivot["delta_MAE"] = pivot["MAE_nosim"] - pivot["MAE_sim"]
    if "R2_sim" in pivot.columns and "R2_nosim" in pivot.columns:
        pivot["delta_R2"] = pivot["R2_sim"] - pivot["R2_nosim"]

    print("\n[Far/Near Subset Analysis]")
    print(f"coverage threshold (quantile={quantile}): {threshold:.6f}")
    print(pivot)

    if output_dir is not None:
        result_df.to_csv(
            os.path.join(output_dir, "far_near_subset_metrics_long.csv"),
            index=False,
            encoding="utf-8-sig"
        )
        pivot.to_csv(
            os.path.join(output_dir, "far_near_subset_metrics_wide.csv"),
            index=False,
            encoding="utf-8-sig"
        )

    return result_df, pivot

# =========================================================
# 导出 test catalyst 到 train prototype 的距离排序
# 用于 far/near 代表性催化剂 case study
# =========================================================
def build_fold_test_to_prototype_distance_ranking(
    df_test_unique,
    df_train_proto,
    df_unlabeled_unique,
    feature_cols,
    fold,
    use_unlabeled_pool=True,
):
    """
    对当前 fold 中每个 test catalyst，计算其到所有 train catalyst prototypes 的距离排序。

    输出 long-format table：
    每一行 = 一个 test catalyst 与一个 train prototype 的距离关系。

    注意：
    - 距离计算方式应与 build_similarity_mapping_features 保持一致；
    - scaler 拟合池默认使用 train prototypes + unlabeled catalysts；
    - 不使用 test catalyst 拟合 scaler，避免信息泄露。
    """

    df_test_unique = prepare_numeric_feature_table(df_test_unique, feature_cols).reset_index(drop=True)
    df_train_proto = prepare_numeric_feature_table(df_train_proto, feature_cols).reset_index(drop=True)
    df_unlabeled_unique = prepare_numeric_feature_table(df_unlabeled_unique, feature_cols).reset_index(drop=True)

    # -------------------------------------------------
    # 1) scaler fit pool
    # 与 build_similarity_mapping_features 中 USE_UNLABELED_POOL=True 的逻辑保持一致
    # -------------------------------------------------
    if use_unlabeled_pool and len(df_unlabeled_unique) > 0:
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
    X_test = df_test_unique[feature_cols].fillna(fit_medians).to_numpy(dtype=np.float32)
    X_train_proto = df_train_proto[feature_cols].fillna(fit_medians).to_numpy(dtype=np.float32)

    scaler = StandardScaler()
    Z_fit = scaler.fit_transform(X_fit)
    Z_test = scaler.transform(X_test)
    Z_train_proto = scaler.transform(X_train_proto)

    # -------------------------------------------------
    # 2) 计算 test catalyst 到所有 train prototype 的欧氏距离
    # -------------------------------------------------
    D = pairwise_distances(Z_test, Z_train_proto, metric="euclidean")

    rows = []

    test_ids = df_test_unique["catalyst_id"].astype(str).to_numpy()
    train_ids = df_train_proto["catalyst_id"].astype(str).to_numpy()

    test_names = (
        df_test_unique["catalyst_name"].astype(str).to_numpy()
        if "catalyst_name" in df_test_unique.columns
        else np.array([""] * len(df_test_unique))
    )

    train_names = (
        df_train_proto["catalyst_name"].astype(str).to_numpy()
        if "catalyst_name" in df_train_proto.columns
        else np.array([""] * len(df_train_proto))
    )

    # -------------------------------------------------
    # 3) 对每个 test catalyst 排序
    # -------------------------------------------------
    for i, test_id in enumerate(test_ids):
        order = np.argsort(D[i])

        for rank, j in enumerate(order, 1):
            rows.append({
                "Fold": fold,

                "test_catalyst_id": test_id,
                "test_catalyst_name": test_names[i],

                "prototype_rank": rank,
                "prototype_catalyst_id": train_ids[j],
                "prototype_catalyst_name": train_names[j],

                "distance": float(D[i, j]),
            })

    ranking_df = pd.DataFrame(rows)

    return ranking_df


# =========================================================
# 导出 test catalyst 到 unlabeled catalyst 的距离排序
# =========================================================
def build_fold_test_to_unlabeled_distance_ranking(
    df_test_unique,
    df_train_proto,
    df_unlabeled_unique,
    feature_cols,
    fold,
    top_k=20,
    use_unlabeled_pool=True,
):
    """
    对当前 fold 中每个 test catalyst，计算其到 unlabeled catalysts 的距离排序。

    输出 long-format table：
    每一行 = 一个 test catalyst 与一个 unlabeled catalyst 的距离关系。

    top_k:
    - 默认只保存最近 20 个 unlabeled catalysts，避免文件过大。
    """

    df_test_unique = prepare_numeric_feature_table(df_test_unique, feature_cols).reset_index(drop=True)
    df_train_proto = prepare_numeric_feature_table(df_train_proto, feature_cols).reset_index(drop=True)
    df_unlabeled_unique = prepare_numeric_feature_table(df_unlabeled_unique, feature_cols).reset_index(drop=True)

    if len(df_unlabeled_unique) == 0:
        return pd.DataFrame()

    # -------------------------------------------------
    # 与 sim 特征计算保持一致的 scaler fit pool
    # -------------------------------------------------
    if use_unlabeled_pool and len(df_unlabeled_unique) > 0:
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
    X_test = df_test_unique[feature_cols].fillna(fit_medians).to_numpy(dtype=np.float32)
    X_unlab = df_unlabeled_unique[feature_cols].fillna(fit_medians).to_numpy(dtype=np.float32)

    scaler = StandardScaler()
    Z_fit = scaler.fit_transform(X_fit)
    Z_test = scaler.transform(X_test)
    Z_unlab = scaler.transform(X_unlab)

    D = pairwise_distances(Z_test, Z_unlab, metric="euclidean")

    rows = []

    test_ids = df_test_unique["catalyst_id"].astype(str).to_numpy()

    test_names = (
        df_test_unique["catalyst_name"].astype(str).to_numpy()
        if "catalyst_name" in df_test_unique.columns
        else np.array([""] * len(df_test_unique))
    )

    unlab_ids = df_unlabeled_unique["catalyst_id"].astype(str).to_numpy()

    unlab_names = (
        df_unlabeled_unique["catalyst_name"].astype(str).to_numpy()
        if "catalyst_name" in df_unlabeled_unique.columns
        else np.array([""] * len(df_unlabeled_unique))
    )

    top_k_use = min(top_k, len(df_unlabeled_unique))

    for i, test_id in enumerate(test_ids):
        order = np.argsort(D[i])[:top_k_use]

        for rank, j in enumerate(order, 1):
            rows.append({
                "Fold": fold,

                "test_catalyst_id": test_id,
                "test_catalyst_name": test_names[i],

                "unlabeled_rank": rank,
                "unlabeled_catalyst_id": unlab_ids[j],
                "unlabeled_catalyst_name": unlab_names[j],

                "distance": float(D[i, j]),
            })

    ranking_df = pd.DataFrame(rows)

    return ranking_df


# =========================================================
# 独立导出所有 folds 的 test-to-prototype / test-to-unlabeled 距离排序
# 不影响原 paired_groupkfold_comparison 函数
# =========================================================
def export_groupkfold_neighbor_rankings(
    df_labeled_full,
    df_unlabeled_unique,
    catalyst_feature_cols,
    n_splits=5,
    output_dir=None,
    top_k_unlabeled=20,
    use_unlabeled_pool=True,
):
    groups_all = df_labeled_full["catalyst_id"].astype(str).to_numpy()
    y_all = df_labeled_full["ABS_delta_G"].to_numpy(dtype=np.float32)

    gkf = GroupKFold(n_splits=n_splits)

    proto_rank_parts = []
    unlab_rank_parts = []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(df_labeled_full, y_all, groups_all), 1):
        print(f"\n[INFO] Exporting neighbor rankings for Fold {fold}/{n_splits}")

        df_train_cv = df_labeled_full.iloc[train_idx].copy().reset_index(drop=True)
        df_test_cv = df_labeled_full.iloc[test_idx].copy().reset_index(drop=True)

        df_test_unique_cv = df_test_cv.drop_duplicates(subset=["catalyst_id"]).copy()

        df_train_proto_cv = build_train_catalyst_prototypes(
            df_train_cv,
            feature_cols=catalyst_feature_cols,
            target_col="ABS_delta_G"
        )

        proto_rank_df = build_fold_test_to_prototype_distance_ranking(
            df_test_unique=df_test_unique_cv,
            df_train_proto=df_train_proto_cv,
            df_unlabeled_unique=df_unlabeled_unique,
            feature_cols=catalyst_feature_cols,
            fold=fold,
            use_unlabeled_pool=use_unlabeled_pool,
        )
        proto_rank_parts.append(proto_rank_df)

        unlab_rank_df = build_fold_test_to_unlabeled_distance_ranking(
            df_test_unique=df_test_unique_cv,
            df_train_proto=df_train_proto_cv,
            df_unlabeled_unique=df_unlabeled_unique,
            feature_cols=catalyst_feature_cols,
            fold=fold,
            top_k=top_k_unlabeled,
            use_unlabeled_pool=use_unlabeled_pool,
        )
        unlab_rank_parts.append(unlab_rank_df)

    proto_rank_all = pd.concat(proto_rank_parts, axis=0, ignore_index=True)
    unlab_rank_all = pd.concat(unlab_rank_parts, axis=0, ignore_index=True)

    if output_dir is not None:
        proto_rank_all.to_csv(
            os.path.join(output_dir, "fold_test_to_train_prototype_distance_ranking.csv"),
            index=False,
            encoding="utf-8-sig"
        )

        unlab_rank_all.to_csv(
            os.path.join(output_dir, "fold_test_to_unlabeled_distance_ranking_top20.csv"),
            index=False,
            encoding="utf-8-sig"
        )

    return proto_rank_all, unlab_rank_all

# =========================================================
# Repeated GroupShuffleSplit evaluation
# 用 run_one_split_model 做多次随机 group split
# 输出 RMSE / MAE mean ± std
# =========================================================
def repeated_group_shuffle_evaluation(
    df_labeled_full,
    df_unlabeled_unique,
    catalyst_feature_cols,
    xgb_params,
    use_fp=True,
    fp_bits=256,
    fp_radius=2,
    k_list=(1, 3, 5),
    test_size=0.2,
    n_splits=10,
    random_state=666,
    output_dir=None,
):
    groups_all = df_labeled_full["catalyst_id"].astype(str).to_numpy()
    y_all = df_labeled_full["ABS_delta_G"].to_numpy(dtype=np.float32)

    gss = GroupShuffleSplit(
        n_splits=n_splits,
        test_size=test_size,
        random_state=random_state
    )

    rows = []

    for i, (train_idx, test_idx) in enumerate(gss.split(df_labeled_full, y_all, groups_all), 1):
        print(f"\n[INFO] ===== GroupShuffleSplit {i}/{n_splits} =====")

        df_train = df_labeled_full.iloc[train_idx].copy().reset_index(drop=True)
        df_test = df_labeled_full.iloc[test_idx].copy().reset_index(drop=True)

        # -----------------------------
        # with sim
        # -----------------------------
        out_sim = run_one_split_model(
            df_train=df_train,
            df_test=df_test,
            df_unlabeled_unique=df_unlabeled_unique,
            catalyst_feature_cols=catalyst_feature_cols,
            xgb_params=xgb_params,
            use_fp=use_fp,
            fp_bits=fp_bits,
            fp_radius=fp_radius,
            k_list=k_list,
            with_sim=True,
        )

        # -----------------------------
        # no sim
        # -----------------------------
        out_nosim = run_one_split_model(
            df_train=df_train,
            df_test=df_test,
            df_unlabeled_unique=df_unlabeled_unique,
            catalyst_feature_cols=catalyst_feature_cols,
            xgb_params=xgb_params,
            use_fp=use_fp,
            fp_bits=fp_bits,
            fp_radius=fp_radius,
            k_list=k_list,
            with_sim=False,
        )

        m_sim = out_sim["metrics"]
        m_nosim = out_nosim["metrics"]

        row = {
            "split": i,

            "RMSE_sim": m_sim["RMSE"],
            "MAE_sim": m_sim["MAE"],

            "RMSE_nosim": m_nosim["RMSE"],
            "MAE_nosim": m_nosim["MAE"],

            "delta_RMSE": m_nosim["RMSE"] - m_sim["RMSE"],
            "delta_MAE": m_nosim["MAE"] - m_sim["MAE"],
        }

        rows.append(row)

        print(
            f"[Split {i}] "
            f"sim RMSE={m_sim['RMSE']:.4f}, MAE={m_sim['MAE']:.4f} | "
            f"nosim RMSE={m_nosim['RMSE']:.4f}, MAE={m_nosim['MAE']:.4f}"
        )

    df_res = pd.DataFrame(rows)

    # =========================
    # 汇总 mean ± std
    # =========================
    summary = {
        "RMSE_sim_mean": float(df_res["RMSE_sim"].mean()),
        "RMSE_sim_std": float(df_res["RMSE_sim"].std(ddof=1)),

        "MAE_sim_mean": float(df_res["MAE_sim"].mean()),
        "MAE_sim_std": float(df_res["MAE_sim"].std(ddof=1)),

        "RMSE_nosim_mean": float(df_res["RMSE_nosim"].mean()),
        "RMSE_nosim_std": float(df_res["RMSE_nosim"].std(ddof=1)),

        "MAE_nosim_mean": float(df_res["MAE_nosim"].mean()),
        "MAE_nosim_std": float(df_res["MAE_nosim"].std(ddof=1)),

        "delta_RMSE_mean": float(df_res["delta_RMSE"].mean()),
        "delta_RMSE_std": float(df_res["delta_RMSE"].std(ddof=1)),

        "delta_MAE_mean": float(df_res["delta_MAE"].mean()),
        "delta_MAE_std": float(df_res["delta_MAE"].std(ddof=1)),

        "sim_win_rate_RMSE": float((df_res["delta_RMSE"] > 0).mean()),
        "sim_win_rate_MAE": float((df_res["delta_MAE"] > 0).mean()),
    }

    print("\n[Repeated GroupShuffleSplit Summary]")
    for k, v in summary.items():
        print(f"{k}: {v:.4f}")

    if output_dir is not None:
        df_res.to_csv(
            os.path.join(output_dir, "repeated_gss_results.csv"),
            index=False,
            encoding="utf-8-sig"
        )

        with open(os.path.join(output_dir, "repeated_gss_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    return df_res, summary


# =========================================================
# 读取数据
# =========================================================
df_labeled_raw = load_table(LABELED_PATH)
df_unlabeled = load_table(UNLABELED_PATH)

print(f"[INFO] 有标签原始样本数: {len(df_labeled_raw)}")
print(f"[INFO] 无标签原始催化剂数: {len(df_unlabeled)}")

required_labeled = ["catalyst_id", "substrate_SMILES", "valid_ee", "ABS_delta_G"]
missing_labeled = [c for c in required_labeled if c not in df_labeled_raw.columns]
if missing_labeled:
    raise ValueError(f"有标签数据缺少必要列: {missing_labeled}")

missing_cat_cols_labeled = [c for c in CATALYST_FEATURE_COLS if c not in df_labeled_raw.columns]
missing_cat_cols_unlabeled = [c for c in CATALYST_FEATURE_COLS if c not in df_unlabeled.columns]

if missing_cat_cols_labeled:
    raise ValueError(f"有标签数据缺少催化剂特征列: {missing_cat_cols_labeled}")
if missing_cat_cols_unlabeled:
    raise ValueError(f"无标签数据缺少催化剂特征列: {missing_cat_cols_unlabeled}")


# =========================================================
# 过滤
# =========================================================
df_labeled = df_labeled_raw[df_labeled_raw["valid_ee"] == 1].copy()
df_labeled = df_labeled.dropna(subset=["ABS_delta_G", "substrate_SMILES"]).reset_index(drop=True)

print(f"[INFO] valid_ee == 1 后有标签样本数: {len(df_labeled)}")

all_cat_raw = set(df_labeled_raw["catalyst_id"].astype(str).dropna().unique())
all_cat_after_filter = set(df_labeled["catalyst_id"].astype(str).dropna().unique())
print(f"[INFO] 原始 catalyst 数: {len(all_cat_raw)}")
print(f"[INFO] 过滤后 catalyst 数: {len(all_cat_after_filter)}")
print(f"[INFO] 被过滤掉的 catalyst 数: {len(all_cat_raw - all_cat_after_filter)}")

if len(df_labeled) < 10:
    raise ValueError("有效有标签样本太少。")


# =========================================================
# 无标签去重
# =========================================================
df_unlabeled_unique = df_unlabeled.drop_duplicates(subset=["catalyst_id"]).copy()
print(f"[INFO] 无标签去重后催化剂数: {len(df_unlabeled_unique)}")


# =========================================================
# random split
# =========================================================

# train_idx, test_idx = train_test_split(
#     np.arange(len(df_labeled)),
#     test_size=TEST_SIZE,
#     random_state=RANDOM_STATE,
#     shuffle=True
# )
#
# df_train = df_labeled.iloc[train_idx].copy().reset_index(drop=True)
# df_test = df_labeled.iloc[test_idx].copy().reset_index(drop=True)
#
# # 检查 catalyst overlap
# train_cats = set(df_train["catalyst_id"].astype(str))
# test_cats = set(df_test["catalyst_id"].astype(str))
# overlap_cats = train_cats.intersection(test_cats)
#
# print("\n[Random Split Info]")
# print(f"Train samples: {len(df_train)}")
# print(f"Test samples : {len(df_test)}")
# print(f"Train catalysts: {df_train['catalyst_id'].nunique()}")
# print(f"Test catalysts : {df_test['catalyst_id'].nunique()}")
# print(f"Overlapped catalysts between train/test: {len(overlap_cats)}")


# =========================================================
# group split
# =========================================================

groups = df_labeled["catalyst_id"].astype(str).to_numpy()
y = df_labeled["ABS_delta_G"].to_numpy(dtype=np.float32)

gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
train_idx, test_idx = next(gss.split(df_labeled, y, groups=groups))

df_train = df_labeled.iloc[train_idx].copy().reset_index(drop=True)
df_test = df_labeled.iloc[test_idx].copy().reset_index(drop=True)

print(f"[INFO] 训练集样本数: {len(df_train)}")
print(f"[INFO] 测试集样本数: {len(df_test)}")
print(f"[INFO] 训练集催化剂数: {df_train['catalyst_id'].nunique()}")
print(f"[INFO] 测试集催化剂数: {df_test['catalyst_id'].nunique()}")


# =========================================================
# 构建训练 catalyst prototypes
# =========================================================

df_train_unique = df_train.drop_duplicates(subset=["catalyst_id"]).copy()
df_test_unique = df_test.drop_duplicates(subset=["catalyst_id"]).copy()

# print(df_train_unique)

df_train_proto = build_train_catalyst_prototypes(
    df_train,
    feature_cols=CATALYST_FEATURE_COLS,
    target_col="ABS_delta_G"
)

print(f"[INFO] 训练 catalyst prototype 数: {len(df_train_proto)}")


# =========================================================
# 构建 similarity mapping 特征
# train: exclude self
# test : 不 exclude self（因为 test catalyst 不在 train prototype 里）
# =========================================================
print("[INFO] 正在构建 similarity mapping 特征 ...")


train_sim_map, sim_artifacts = build_similarity_mapping_features(
    df_query_unique=df_train_unique,
    df_train_proto=df_train_proto,
    df_unlabeled_unique=df_unlabeled_unique,
    feature_cols=CATALYST_FEATURE_COLS,
    k_list=K_LIST,
    exclude_self=True,
    USE_UNLABELED_POOL=True
)

test_sim_map, _ = build_similarity_mapping_features(
    df_query_unique=df_test_unique,
    df_train_proto=df_train_proto,
    df_unlabeled_unique=df_unlabeled_unique,
    feature_cols=CATALYST_FEATURE_COLS,
    k_list=K_LIST,
    exclude_self=False,
    USE_UNLABELED_POOL=True
)

sim_cols = [c for c in train_sim_map.columns if c != "catalyst_id"]
print(f"[INFO] similarity mapping 特征维度: {len(sim_cols)}")


# =========================================================
# merge 回 reaction-level 样本
# =========================================================
df_train = df_train.merge(train_sim_map, on="catalyst_id", how="left")
df_test = df_test.merge(test_sim_map, on="catalyst_id", how="left")


# =========================================================
# 原始催化剂特征
# =========================================================
for col in CATALYST_FEATURE_COLS:
    df_train[col] = pd.to_numeric(df_train[col], errors="coerce")
    df_test[col] = pd.to_numeric(df_test[col], errors="coerce")
    df_unlabeled_unique[col] = pd.to_numeric(df_unlabeled_unique[col], errors="coerce")

fit_medians_raw = pd.concat(
    [df_train[CATALYST_FEATURE_COLS], df_unlabeled_unique[CATALYST_FEATURE_COLS]],
    axis=0
).median(numeric_only=True)

X_train_cat_raw = df_train[CATALYST_FEATURE_COLS].fillna(fit_medians_raw).to_numpy(dtype=np.float32)
X_test_cat_raw = df_test[CATALYST_FEATURE_COLS].fillna(fit_medians_raw).to_numpy(dtype=np.float32)

raw_scaler = StandardScaler()
X_train_cat_raw = raw_scaler.fit_transform(X_train_cat_raw)
X_test_cat_raw = raw_scaler.transform(X_test_cat_raw)


# =========================================================
# similarity mapping 特征矩阵
# =========================================================
X_train_sim = df_train[sim_cols].to_numpy(dtype=np.float32)
X_test_sim = df_test[sim_cols].to_numpy(dtype=np.float32)


# =========================================================
# 底物 fingerprint
# =========================================================
if USE_FP:
    print("[INFO] 正在计算 substrate_SMILES 的 Morgan fingerprints ...")

    X_train_fp = build_fingerprint_matrix(
        df_train["substrate_SMILES"],
        n_bits=FP_BITS,
        radius=FP_RADIUS
    ).astype(np.float32)

    X_test_fp = build_fingerprint_matrix(
        df_test["substrate_SMILES"],
        n_bits=FP_BITS,
        radius=FP_RADIUS
    ).astype(np.float32)

    print(f"[INFO] Train fingerprint 维度: {X_train_fp.shape}")
    print(f"[INFO] Test fingerprint 维度: {X_test_fp.shape}")


# =========================================================
# 拼接最终特征
# =========================================================
if USE_FP:
    # X_train = np.hstack([X_train_cat_raw, X_train_fp]).astype(np.float32)  #
    # X_test = np.hstack([X_test_cat_raw, X_test_fp]).astype(np.float32)
    X_train = np.hstack([X_train_cat_raw, X_train_sim, X_train_fp]).astype(np.float32)
    X_test = np.hstack([X_test_cat_raw, X_test_sim, X_test_fp]).astype(np.float32)
    feature_names = (
        [f"CAT_RAW_{c}" for c in CATALYST_FEATURE_COLS] +
        sim_cols +
        [f"FP_{i}" for i in range(FP_BITS)]
    )
else:
    X_train = np.hstack([X_train_cat_raw, X_train_sim]).astype(np.float32)
    X_test = np.hstack([X_test_cat_raw, X_test_sim]).astype(np.float32)
    feature_names = (
        [f"CAT_RAW_{c}" for c in CATALYST_FEATURE_COLS] +
        sim_cols
    )

y_train = df_train["ABS_delta_G"].to_numpy(dtype=np.float32)
y_test = df_test["ABS_delta_G"].to_numpy(dtype=np.float32)

print(f"[INFO] 最终训练特征维度: {X_train.shape}")
print(f"[INFO] 最终测试特征维度: {X_test.shape}")
# print(f"[INFO] feature_names 长度: {len(feature_names)}")
# assert X_train.shape[1] == len(feature_names), "feature_names 与 X_train 维度不一致"


# =========================================================
# 训练 XGBoost
# =========================================================
model = XGBRegressor(**XGB_PARAMS)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_train, y_train), (X_test, y_test)],
    verbose=False
)

print("[INFO] XGBoost 训练完成。")


# =========================================================
# 预测与评估
# =========================================================
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

train_metrics = evaluate_regression(y_train, train_pred)
test_metrics = evaluate_regression(y_test, test_pred)

print("\n[TRAIN METRICS]")
for k, v in train_metrics.items():
    print(f"{k}: {v:.6f}")

print("\n[TEST METRICS]")
for k, v in test_metrics.items():
    print(f"{k}: {v:.6f}")

print(f"Train y range: {y_train.min()} ~ {y_train.max()}")
print(f"Test y range: {y_test.min()} ~ {y_test.max()}")
print(f"Train std: {y_train.std()}")
print(f"Test std: {y_test.std()}")


# =========================================================
# 保存预测结果
# =========================================================
train_result = df_train[["catalyst_id", "catalyst_name", "Spiro_chiral", "substrate_SMILES", "ABS_delta_G"]].copy()
train_result["pred_ABS_delta_G"] = train_pred
train_result["split"] = "train"

test_result = df_test[["catalyst_id", "catalyst_name", "Spiro_chiral", "substrate_SMILES", "ABS_delta_G"]].copy()
test_result["pred_ABS_delta_G"] = test_pred
test_result["split"] = "test"

pred_result = pd.concat([train_result, test_result], axis=0, ignore_index=True)
pred_result.to_csv(os.path.join(OUTPUT_DIR, "predictions.csv"), index=False, encoding="utf-8-sig")


# =========================================================
# 保存 similarity mapping 特征
# =========================================================
train_sim_dump = df_train[["catalyst_id"] + sim_cols].drop_duplicates("catalyst_id").copy()
test_sim_dump = df_test[["catalyst_id"] + sim_cols].drop_duplicates("catalyst_id").copy()

train_sim_dump["split"] = "train"
test_sim_dump["split"] = "test"

sim_dump = pd.concat([train_sim_dump, test_sim_dump], axis=0, ignore_index=True)
sim_dump.to_csv(
    os.path.join(OUTPUT_DIR, "catalyst_similarity_mapping_features.csv"),
    index=False,
    encoding="utf-8-sig"
)


# =========================================================
# 特征重要性
# =========================================================
importance = model.feature_importances_
importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance
}).sort_values("importance", ascending=False)

importance_df.to_csv(
    os.path.join(OUTPUT_DIR, "feature_importance_full.csv"),
    index=False,
    encoding="utf-8-sig"
)

importance_df.head(200).to_csv(
    os.path.join(OUTPUT_DIR, "feature_importance_top200.csv"),
    index=False,
    encoding="utf-8-sig"
)


# # =========================================================
# # 保存模型与元信息
# # =========================================================
# joblib.dump(model, os.path.join(OUTPUT_DIR, "xgb_abs_delta_g_model.joblib"))
# joblib.dump(raw_scaler, os.path.join(OUTPUT_DIR, "raw_catalyst_scaler.joblib"))
#
# meta = {
#     "labeled_path": LABELED_PATH,
#     "unlabeled_path": UNLABELED_PATH,
#     "n_labeled_after_filter": int(len(df_labeled)),
#     "n_train": int(len(df_train)),
#     "n_test": int(len(df_test)),
#     "n_train_unique_catalysts": int(df_train["catalyst_id"].nunique()),
#     "n_test_unique_catalysts": int(df_test["catalyst_id"].nunique()),
#     "n_unlabeled_unique_catalysts": int(len(df_unlabeled_unique)),
#     "catalyst_feature_cols": CATALYST_FEATURE_COLS,
#     "similarity_feature_cols": sim_cols,
#     "k_list": K_LIST,
#     "use_fp": USE_FP,
#     "fp_bits": FP_BITS if USE_FP else None,
#     "fp_radius": FP_RADIUS if USE_FP else None,
#     "target": "ABS_delta_G",
#     "filter": "valid_ee == 1",
#     "train_metrics": train_metrics,
#     "test_metrics": test_metrics,
#     "xgb_params": XGB_PARAMS,
#     "similarity_mapping_summary": sim_artifacts,
# }
#
# with open(os.path.join(OUTPUT_DIR, "run_metadata.json"), "w", encoding="utf-8") as f:
#     json.dump(meta, f, indent=2, ensure_ascii=False)
#
# print(f"\n[INFO] 所有结果已保存到: {OUTPUT_DIR}")

#
print("\n[INFO] 开始 paired GroupKFold 对比（with sim vs without sim）...")
#
paired_fold_df, paired_summary, oof_sim, oof_nosim = paired_groupkfold_comparison(
    df_labeled_full=df_labeled,
    df_unlabeled_unique=df_unlabeled_unique,
    catalyst_feature_cols=CATALYST_FEATURE_COLS,
    xgb_params=XGB_PARAMS,
    use_fp=USE_FP,
    fp_bits=FP_BITS,
    fp_radius=FP_RADIUS,
    k_list=K_LIST,
    n_splits=5,
    output_dir=OUTPUT_DIR,
)
#
print("\n[INFO] 开始 far / near 子集分析...")

farnear_long, farnear_wide = far_near_subset_analysis(
    oof_sim=oof_sim,
    oof_nosim=oof_nosim,
    quantile=0.5,   # 按中位数分 near/far
    output_dir=OUTPUT_DIR,
)

# print("\n[INFO] 导出每折 test catalyst 到 train prototype / unlabeled catalyst 的距离排序...")
#
# proto_rank_all, unlab_rank_all = export_groupkfold_neighbor_rankings(
#     df_labeled_full=df_labeled,
#     df_unlabeled_unique=df_unlabeled_unique,
#     catalyst_feature_cols=CATALYST_FEATURE_COLS,
#     n_splits=5,
#     output_dir=OUTPUT_DIR,
#     top_k_unlabeled=20,
#     use_unlabeled_pool=True,
# )

#
# # #
print("\n[INFO] 开始 Repeated GroupShuffleSplit 评估...")

gss_df, gss_summary = repeated_group_shuffle_evaluation(
    df_labeled_full=df_labeled,
    df_unlabeled_unique=df_unlabeled_unique,
    catalyst_feature_cols=CATALYST_FEATURE_COLS,
    xgb_params=XGB_PARAMS,
    use_fp=USE_FP,
    fp_bits=FP_BITS,
    fp_radius=FP_RADIUS,
    k_list=K_LIST,
    test_size=0.2,
    n_splits=10,
    random_state=666,
    output_dir=OUTPUT_DIR,
)


