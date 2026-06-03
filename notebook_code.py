from pathlib import Path
import gc
import subprocess
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import VotingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.utils.validation import check_is_fitted

try:
    import kagglehub
    from kagglehub import KaggleDatasetAdapter
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "kagglehub[pandas-datasets]"])
    import kagglehub
    from kagglehub import KaggleDatasetAdapter

try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 120)
pd.set_option("display.float_format", "{:.4f}".format)

IS_KAGGLE = Path("/kaggle/input").exists()
OUTPUT_DIR = Path("/kaggle/working") if IS_KAGGLE else Path("outputs")
PLOT_DIR = OUTPUT_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

FORECAST_HORIZON = 28
VALIDATION_DAYS = 28
TRAIN_START_DAY = 1_000       # Increase history by lowering this; keep >= 1 for full data.
MAX_SERIES = None             # Set e.g. 5000 for faster experiments; None uses all series.
RANDOM_STATE = 42

# LightGBM GPU settings. A single LightGBM model uses one GPU, so two-GPU mode
# trains two GPU-specific LightGBM models and averages them with VotingRegressor.
USE_LGBM_GPU = True
LGBM_GPU_IDS = [0, 1]

KAGGLE_DATASET_HANDLE = "cyrilsabu/m5-by-wallmart"


def load_m5_csv(file_path, **pandas_kwargs):
    load_kwargs = {"pandas_kwargs": pandas_kwargs} if pandas_kwargs else {}
    return kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        KAGGLE_DATASET_HANDLE,
        file_path,
        **load_kwargs,
    )

print(f"Using KaggleHub dataset: {KAGGLE_DATASET_HANDLE}")
print(f"Writing outputs to: {OUTPUT_DIR}")

def reduce_mem_usage(df, verbose=True):
    start_mem = df.memory_usage(deep=True).sum() / 1024**2
    for col in df.columns:
        col_type = df[col].dtype
        if pd.api.types.is_numeric_dtype(col_type):
            c_min = df[col].min()
            c_max = df[col].max()
            if pd.api.types.is_integer_dtype(col_type):
                if c_min >= np.iinfo(np.int8).min and c_max <= np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min >= np.iinfo(np.int16).min and c_max <= np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
            else:
                df[col] = df[col].astype(np.float32)
        elif col != "date":
            df[col] = df[col].astype("category")
    end_mem = df.memory_usage(deep=True).sum() / 1024**2
    if verbose:
        print(f"{start_mem:.1f} MB -> {end_mem:.1f} MB ({100 * (start_mem - end_mem) / max(start_mem, 1e-9):.1f}% reduction)")
    return df

calendar = load_m5_csv("calendar.csv", parse_dates=["date"])
prices = load_m5_csv("sell_prices.csv")
sales_validation = load_m5_csv("sales_train_validation.csv")

try:
    sales_evaluation = load_m5_csv("sales_train_evaluation.csv")
except Exception as exc:
    print(f"sales_train_evaluation.csv not loaded; using validation history only. Reason: {exc}")
    sales_evaluation = None


calendar = reduce_mem_usage(calendar)
prices = reduce_mem_usage(prices)
sales_validation = reduce_mem_usage(sales_validation)
if sales_evaluation is not None:
    sales_evaluation = reduce_mem_usage(sales_evaluation)

sales = sales_evaluation if sales_evaluation is not None else sales_validation
d_cols = [c for c in sales.columns if c.startswith("d_")]
max_train_day = max(int(c.split("_")[1]) for c in d_cols)

summary = pd.DataFrame([
    {"table": "calendar", "rows": len(calendar), "cols": calendar.shape[1]},
    {"table": "sell_prices", "rows": len(prices), "cols": prices.shape[1]},
    {"table": "sales_train_validation", "rows": len(sales_validation), "cols": sales_validation.shape[1]},
    {"table": "sales_train_evaluation", "rows": 0 if sales_evaluation is None else len(sales_evaluation), "cols": 0 if sales_evaluation is None else sales_evaluation.shape[1]},
])
summary.to_csv(OUTPUT_DIR / "dataset_overview.csv", index=False)
summary

display(calendar.head())
display(prices.head())
display(sales[["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"] + d_cols[-5:]].head())

sales_values = sales[d_cols]
series_profile = sales[["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]].copy()
series_profile["total_units"] = sales_values.sum(axis=1).astype("float32")
series_profile["avg_daily_units"] = sales_values.mean(axis=1).astype("float32")
series_profile["zero_ratio"] = (sales_values == 0).mean(axis=1).astype("float32")
series_profile["first_sale_day"] = sales_values.gt(0).idxmax(axis=1).str.replace("d_", "", regex=False).astype("int16")
series_profile.loc[series_profile["total_units"].eq(0), "first_sale_day"] = np.nan

eda_summary = pd.DataFrame([
    {"metric": "calendar_min", "value": calendar["date"].min()},
    {"metric": "calendar_max", "value": calendar["date"].max()},
    {"metric": "training_days", "value": len(d_cols)},
    {"metric": "series", "value": sales["id"].nunique()},
    {"metric": "items", "value": sales["item_id"].nunique()},
    {"metric": "stores", "value": sales["store_id"].nunique()},
    {"metric": "states", "value": sales["state_id"].nunique()},
    {"metric": "categories", "value": sales["cat_id"].nunique()},
    {"metric": "departments", "value": sales["dept_id"].nunique()},
    {"metric": "median_zero_ratio", "value": series_profile["zero_ratio"].median()},
])
eda_summary.to_csv(OUTPUT_DIR / "eda_summary.csv", index=False)
display(eda_summary)
display(series_profile[["total_units", "avg_daily_units", "zero_ratio", "first_sale_day"]].describe())
display(series_profile.sort_values("total_units", ascending=False).head(10))

daily_sales = sales_values.sum(axis=0).rename_axis("d").reset_index(name="total_units")
daily_sales = daily_sales.merge(calendar, on="d", how="left")
daily_sales["week_start"] = daily_sales["date"].dt.to_period("W").dt.start_time
weekly_sales = daily_sales.groupby("week_start", as_index=False)["total_units"].sum()
weekday_sales = daily_sales.groupby("weekday", as_index=False)["total_units"].mean()
weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
weekday_sales["weekday"] = pd.Categorical(weekday_sales["weekday"], categories=weekday_order, ordered=True)
weekday_sales = weekday_sales.sort_values("weekday")

fig, axes = plt.subplots(2, 1, figsize=(14, 8), constrained_layout=True)
axes[0].plot(daily_sales["date"], daily_sales["total_units"], lw=1)
axes[0].set_title("Total Daily Unit Sales")
axes[0].set_ylabel("Units")
axes[1].plot(weekly_sales["week_start"], weekly_sales["total_units"], lw=1.5, color="tab:green")
axes[1].set_title("Weekly Unit Sales")
axes[1].set_ylabel("Units")
plt.show()

fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(weekday_sales["weekday"].astype(str), weekday_sales["total_units"], color="tab:blue")
ax.set_title("Average Sales by Weekday")
ax.set_ylabel("Average units")
plt.xticks(rotation=30)
plt.show()

daily_sales.to_csv(OUTPUT_DIR / "daily_sales.csv", index=False)
weekly_sales.to_csv(OUTPUT_DIR / "weekly_sales.csv", index=False)
weekday_sales.to_csv(OUTPUT_DIR / "weekday_sales.csv", index=False)

event_effect = (
    daily_sales.assign(
        event_flag=daily_sales["event_name_1"].notna() | daily_sales["event_name_2"].notna(),
        event_type=daily_sales["event_type_1"].astype("object").fillna(daily_sales["event_type_2"].astype("object")).fillna("No Event"),
    )
    .groupby(["event_flag", "event_type"], as_index=False)["total_units"]
    .agg(["mean", "median", "count"])
    .reset_index()
)
display(event_effect)

event_effect.to_csv(OUTPUT_DIR / "event_sales_effect.csv", index=False)

snap_rows = []
for state in ["CA", "TX", "WI"]:
    snap_col = f"snap_{state}"
    state_daily = sales.loc[sales["state_id"].astype(str).eq(state), d_cols].sum(axis=0).rename_axis("d").reset_index(name="state_units")
    state_daily = state_daily.merge(calendar[["d", snap_col]], on="d", how="left")
    snap_rows.append(state_daily.groupby(snap_col)["state_units"].mean().rename(state).reset_index())

snap_effect = pd.concat([df.assign(state_id=state) for df, state in zip(snap_rows, ["CA", "TX", "WI"])], ignore_index=True)
display(snap_effect)
snap_effect.to_csv(OUTPUT_DIR / "snap_sales_effect.csv", index=False)

price_profile = prices.copy()
price_profile["price_rank_in_item_store"] = price_profile.groupby(["store_id", "item_id"], observed=True)["sell_price"].rank(pct=True)
price_summary = price_profile["sell_price"].describe().to_frame("sell_price")
display(price_summary)
price_summary.to_csv(OUTPUT_DIR / "price_summary.csv")

id_columns = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
cat_features = [
    "item_id", "dept_id", "cat_id", "store_id", "state_id",
    "event_name_1", "event_type_1", "event_name_2", "event_type_2",
]
lag_days = [7, 14, 28, 35, 42, 56]
roll_specs = [(28, 7), (28, 28), (28, 56), (56, 28)]


def make_long_sales(sales_df, start_day=TRAIN_START_DAY, end_day=None, max_series=MAX_SERIES):
    d_columns = [c for c in sales_df.columns if c.startswith("d_")]
    max_day = max(int(c.split("_")[1]) for c in d_columns)
    end_day = max_day if end_day is None else min(end_day, max_day)
    use_cols = [f"d_{i}" for i in range(start_day, end_day + 1) if f"d_{i}" in sales_df.columns]
    base = sales_df[id_columns + use_cols].copy()
    if max_series is not None and len(base) > max_series:
        active = base[use_cols].sum(axis=1).sort_values(ascending=False).head(max_series).index
        base = base.loc[active].copy()
    long_df = base.melt(id_vars=id_columns, value_vars=use_cols, var_name="d", value_name="sales")
    long_df["d_int"] = long_df["d"].str.replace("d_", "", regex=False).astype("int16")
    return reduce_mem_usage(long_df, verbose=False)


def add_calendar_price_features(df):
    cal_cols = [
        "d", "date", "wm_yr_wk", "weekday", "wday", "month", "year",
        "event_name_1", "event_type_1", "event_name_2", "event_type_2", "snap_CA", "snap_TX", "snap_WI",
    ]
    out = df.merge(calendar[cal_cols], on="d", how="left")
    out = out.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    out["sell_price_missing"] = out["sell_price"].isna().astype("int8")
    out["sell_price"] = out.groupby(["store_id", "item_id"], observed=True)["sell_price"].ffill().bfill()
    out["sell_price"] = out["sell_price"].fillna(out["sell_price"].median()).astype("float32")
    out["day"] = out["date"].dt.day.astype("int8")
    out["week"] = out["date"].dt.isocalendar().week.astype("int8")
    out["quarter"] = out["date"].dt.quarter.astype("int8")
    out["is_weekend"] = out["wday"].isin([1, 2]).astype("int8")
    out["is_event"] = (out["event_name_1"].notna() | out["event_name_2"].notna()).astype("int8")
    out["snap"] = np.select(
        [out["state_id"].astype(str).eq("CA"), out["state_id"].astype(str).eq("TX"), out["state_id"].astype(str).eq("WI")],
        [out["snap_CA"], out["snap_TX"], out["snap_WI"]],
        default=0,
    ).astype("int8")
    return reduce_mem_usage(out, verbose=False)


def add_lag_roll_features(df):
    out = df.sort_values(["id", "d_int"]).copy()
    group = out.groupby("id", observed=True)["sales"]
    for lag in lag_days:
        out[f"lag_{lag}"] = group.shift(lag).astype("float32")
    for lag, window in roll_specs:
        shifted = group.shift(lag)
        out[f"rmean_{lag}_{window}"] = shifted.groupby(out["id"], observed=True).rolling(window).mean().reset_index(level=0, drop=True).astype("float32")
        out[f"rstd_{lag}_{window}"] = shifted.groupby(out["id"], observed=True).rolling(window).std().reset_index(level=0, drop=True).astype("float32")
    out["last_28_zero_ratio"] = (group.shift(28).eq(0).groupby(out["id"], observed=True).rolling(28).mean().reset_index(level=0, drop=True)).astype("float32")
    return reduce_mem_usage(out, verbose=False)


def add_price_features(df):
    out = df.sort_values(["id", "d_int"]).copy()
    group = out.groupby("id", observed=True)["sell_price"]
    out["price_max"] = group.transform("max").astype("float32")
    out["price_min"] = group.transform("min").astype("float32")
    out["price_mean"] = group.transform("mean").astype("float32")
    out["price_norm"] = (out["sell_price"] / out["price_max"].replace(0, np.nan)).fillna(1).astype("float32")
    out["price_momentum"] = group.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")
    return reduce_mem_usage(out, verbose=False)


def build_training_frame(sales_df, start_day=TRAIN_START_DAY, end_day=None, max_series=MAX_SERIES):
    frame = make_long_sales(sales_df, start_day=start_day, end_day=end_day, max_series=max_series)
    frame = add_calendar_price_features(frame)
    frame = add_lag_roll_features(frame)
    frame = add_price_features(frame)
    frame = frame.dropna(subset=["lag_28", "rmean_28_7", "rmean_28_28"])
    for col in cat_features:
        if col in frame.columns:
            frame[col] = frame[col].astype("category")
    return reduce_mem_usage(frame, verbose=False)

feature_columns = None
print("Feature helpers ready.")

train_frame = build_training_frame(sales, start_day=TRAIN_START_DAY, end_day=max_train_day, max_series=MAX_SERIES)
validation_start = max_train_day - VALIDATION_DAYS + 1
train_mask = train_frame["d_int"] < validation_start
valid_mask = train_frame["d_int"] >= validation_start

unused_cols = {"sales", "date", "d", "id"}
feature_columns = [c for c in train_frame.columns if c not in unused_cols]

X_train = train_frame.loc[train_mask, feature_columns]
y_train = train_frame.loc[train_mask, "sales"].astype("float32")
X_valid = train_frame.loc[valid_mask, feature_columns]
y_valid = train_frame.loc[valid_mask, "sales"].astype("float32")
valid_meta = train_frame.loc[valid_mask, ["id", "d", "date", "sales"]].copy()

print(train_frame.shape)
print(X_train.shape, X_valid.shape)
display(train_frame.head())

def rmse(actual, pred):
    try:
        return mean_squared_error(actual, pred, squared=False)
    except TypeError:
        return np.sqrt(mean_squared_error(actual, pred))

metrics = []

valid_eval = valid_meta.copy()
valid_eval["naive_lag_28"] = X_valid["lag_28"].to_numpy()
valid_eval["rolling_28_28"] = X_valid["rmean_28_28"].to_numpy()

for name, col in [("naive_lag_28", "naive_lag_28"), ("rolling_mean_28_28", "rolling_28_28")]:
    pred = np.clip(valid_eval[col].fillna(0), 0, None)
    metrics.append({
        "model": name,
        "mae": mean_absolute_error(y_valid, pred),
        "rmse": rmse(y_valid, pred),
    })

pd.DataFrame(metrics)

!pip install lightgbm
from lightgbm import LGBMRegressor

if LGBMRegressor is None:
    raise ImportError("LightGBM is not installed. Kaggle normally has it available; otherwise add it in notebook settings or install it in a setup cell.")

categorical_in_model = [c for c in cat_features if c in feature_columns]


def make_lgbm_estimator(seed=RANDOM_STATE, gpu_id=None):
    params = dict(
        objective="tweedie",
        tweedie_variance_power=1.1,
        n_estimators=900,
        learning_rate=0.035,
        num_leaves=96,
        max_depth=-1,
        min_child_samples=80,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )
    if USE_LGBM_GPU and gpu_id is not None:
        params.update(
            device_type="gpu",
            gpu_platform_id=0,
            gpu_device_id=gpu_id,
            max_bin=255,
        )
    return LGBMRegressor(**params)


def make_lgbm_model(seed_offset=0):
    if USE_LGBM_GPU and len(LGBM_GPU_IDS) >= 2:
        estimators = [
            (f"lgbm_gpu_{gpu_id}", make_lgbm_estimator(RANDOM_STATE + seed_offset + idx, gpu_id=gpu_id))
            for idx, gpu_id in enumerate(LGBM_GPU_IDS[:2])
        ]
        return VotingRegressor(estimators=estimators, n_jobs=len(estimators))
    gpu_id = LGBM_GPU_IDS[0] if USE_LGBM_GPU and LGBM_GPU_IDS else None
    return make_lgbm_estimator(RANDOM_STATE + seed_offset, gpu_id=gpu_id)


lgbm = make_lgbm_model(seed_offset=0)

try:
    lgbm.fit(X_train, y_train)
except Exception as exc:
    if USE_LGBM_GPU:
        print(f"GPU LightGBM training failed; falling back to CPU. Reason: {exc}")
        USE_LGBM_GPU = False
        lgbm = make_lgbm_model(seed_offset=0)
        lgbm.fit(X_train, y_train)
    else:
        raise

check_is_fitted(lgbm)
valid_eval["lgbm_prediction"] = np.clip(lgbm.predict(X_valid), 0, None)
metrics.append({
    "model": "lightgbm_tweedie_2gpu_voting" if isinstance(lgbm, VotingRegressor) else "lightgbm_tweedie",
    "mae": mean_absolute_error(y_valid, valid_eval["lgbm_prediction"]),
    "rmse": rmse(y_valid, valid_eval["lgbm_prediction"]),
    "actual_units": y_valid.sum(),
    "predicted_units": valid_eval["lgbm_prediction"].sum(),
    "bias_pct": (valid_eval["lgbm_prediction"].sum() / max(y_valid.sum(), 1e-9) - 1) * 100,
})
metrics_df = pd.DataFrame(metrics).sort_values("rmse")
metrics_df.to_csv(OUTPUT_DIR / "validation_metrics.csv", index=False)
metrics_df

def get_lgbm_feature_importance(model, feature_cols):
    if isinstance(model, VotingRegressor):
        rows = []
        for name, estimator in model.named_estimators_.items():
            rows.append(pd.DataFrame({
                "feature": feature_cols,
                "importance": estimator.feature_importances_,
                "estimator": name,
            }))
        raw = pd.concat(rows, ignore_index=True)
        return (
            raw.groupby("feature", as_index=False)["importance"]
            .mean()
            .sort_values("importance", ascending=False)
        )
    return pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

importance = get_lgbm_feature_importance(lgbm, feature_columns)

display(importance.head(30))
importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 8))
top_imp = importance.head(25).sort_values("importance")
ax.barh(top_imp["feature"], top_imp["importance"], color="tab:cyan")
ax.set_title("LightGBM Feature Importance")
plt.show()

example_id = valid_eval.groupby("id")["sales"].sum().sort_values(ascending=False).index[0]
example = valid_eval.loc[valid_eval["id"].eq(example_id)].sort_values("date")

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(example["date"], example["sales"], marker="o", label="actual")
ax.plot(example["date"], example["lgbm_prediction"], marker="o", label="LightGBM")
ax.plot(example["date"], example["rolling_28_28"], marker="o", label="rolling baseline", alpha=0.7)
ax.set_title(f"Validation Forecast Example: {example_id}")
ax.set_ylabel("Units")
ax.legend()
plt.xticks(rotation=30)
plt.show()

# Random Forest + XGBoost comparison
# TPU is not a good match for these tree models.
# sklearn RandomForest is CPU-only; XGBoost can use GPU if the runtime has CUDA enabled.

from sklearn.ensemble import RandomForestRegressor

try:
    from xgboost import XGBRegressor
except ImportError:
    !pip -q install xgboost
    from xgboost import XGBRegressor

def encode_for_tree_models(train_df, valid_df):
    train_enc = train_df.copy()
    valid_enc = valid_df.copy()

    for col in train_enc.columns:
        if isinstance(train_enc[col].dtype, pd.CategoricalDtype) or train_enc[col].dtype == "object":
            combined = pd.concat([train_enc[col], valid_enc[col]], axis=0).astype("category")
            codes = combined.cat.codes.astype("int32")
            train_enc[col] = codes.iloc[: len(train_enc)].to_numpy()
            valid_enc[col] = codes.iloc[len(train_enc):].to_numpy()
        elif train_enc[col].dtype == "bool":
            train_enc[col] = train_enc[col].astype("int8")
            valid_enc[col] = valid_enc[col].astype("int8")

    return train_enc.astype("float32"), valid_enc.astype("float32")

X_train_tree, X_valid_tree = encode_for_tree_models(X_train, X_valid)

metrics = [
    m for m in metrics
    if m.get("model") not in {"random_forest", "xgboost_gpu_hist", "xgboost_hist"}
]

rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=18,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=RANDOM_STATE,
)

rf.fit(X_train_tree, y_train)
valid_eval["rf_prediction"] = np.clip(rf.predict(X_valid_tree), 0, None)

metrics.append({
    "model": "random_forest",
    "mae": mean_absolute_error(y_valid, valid_eval["rf_prediction"]),
    "rmse": rmse(y_valid, valid_eval["rf_prediction"]),
    "actual_units": y_valid.sum(),
    "predicted_units": valid_eval["rf_prediction"].sum(),
    "bias_pct": (valid_eval["rf_prediction"].sum() / max(y_valid.sum(), 1e-9) - 1) * 100,
})

def make_xgb_model(use_gpu=True):
    params = dict(
        objective="reg:squarederror",
        eval_metric="rmse",
        n_estimators=700,
        learning_rate=0.05,
        max_depth=10,
        min_child_weight=8,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.05,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
    )
    if use_gpu:
        params["device"] = "cuda"
    return XGBRegressor(**params)

try:
    xgb = make_xgb_model(use_gpu=True)
    xgb.fit(X_train_tree, y_train, eval_set=[(X_valid_tree, y_valid)], verbose=False)
    xgb_model_name = "xgboost_gpu_hist"
except Exception as exc:
    print(f"GPU XGBoost training failed; falling back to CPU. Reason: {exc}")
    xgb = make_xgb_model(use_gpu=False)
    xgb.fit(X_train_tree, y_train, eval_set=[(X_valid_tree, y_valid)], verbose=False)
    xgb_model_name = "xgboost_hist"

valid_eval["xgb_prediction"] = np.clip(xgb.predict(X_valid_tree), 0, None)

metrics.append({
    "model": xgb_model_name,
    "mae": mean_absolute_error(y_valid, valid_eval["xgb_prediction"]),
    "rmse": rmse(y_valid, valid_eval["xgb_prediction"]),
    "actual_units": y_valid.sum(),
    "predicted_units": valid_eval["xgb_prediction"].sum(),
    "bias_pct": (valid_eval["xgb_prediction"].sum() / max(y_valid.sum(), 1e-9) - 1) * 100,
})

metrics_df = pd.DataFrame(metrics).sort_values("rmse").reset_index(drop=True)
metrics_df.to_csv(OUTPUT_DIR / "validation_metrics_with_rf_xgb.csv", index=False)
display(metrics_df)

metrics_df = pd.DataFrame(metrics).sort_values("rmse").reset_index(drop=True)
display(metrics_df)

example_id = valid_eval.groupby("id")["sales"].sum().sort_values(ascending=False).index[0]
example = valid_eval.loc[valid_eval["id"].eq(example_id)].sort_values("date")

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(example["date"], example["sales"], marker="o", linewidth=2, label="Actual")
ax.plot(example["date"], example["rolling_28_28"], marker="o", alpha=0.8, label="Rolling 28 Mean")
ax.plot(example["date"], example["lgbm_prediction"], marker="o", alpha=0.9, label="LightGBM")
ax.plot(example["date"], example["rf_prediction"], marker="o", alpha=0.9, label="Random Forest")
ax.plot(example["date"], example["xgb_prediction"], marker="o", alpha=0.9, label="XGBoost")

ax.set_title(f"Validation Forecast Comparison: {example_id}")
ax.set_xlabel("Date")
ax.set_ylabel("Units Sold")
ax.legend()
plt.xticks(rotation=30)
plt.grid(alpha=0.25)
plt.show()

from sklearn.utils.validation import check_is_fitted

models_to_check = {
    "lightgbm_validation_model": lgbm,
    "random_forest_validation_model": rf,
    "xgboost_validation_model": xgb,
}

for model_name, model_obj in models_to_check.items():
    try:
        check_is_fitted(model_obj)
        print(f"{model_name}: fitted and ready")
    except Exception as exc:
        print(f"{model_name}: not fitted -> {exc}")

# Save the already-fitted models to /kaggle/working and create download links

import joblib
from pathlib import Path
from IPython.display import FileLink, display
from sklearn.utils.validation import check_is_fitted

EXPORT_DIR = Path("/kaggle/working/trained_models")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

models_to_export = {
    "lightgbm_validation_model.pkl": lgbm,
    "random_forest_validation_model.pkl": rf,
    "xgboost_validation_model.pkl": xgb,
}

for file_name, model_obj in models_to_export.items():
    try:
        check_is_fitted(model_obj)
        joblib.dump(model_obj, EXPORT_DIR / file_name)
        print(f"Saved: {EXPORT_DIR / file_name}")
    except Exception as exc:
        print(f"Could not save {file_name}: {exc}")

print("\nDownload links:")
for file_name in models_to_export:
    file_path = EXPORT_DIR / file_name
    if file_path.exists():
        display(FileLink(file_path))



import math
import numpy as np
import pandas as pd
from pathlib import Path
from IPython.display import FileLink, display

EXPORT_DIR = Path("/kaggle/working/raw_etl_subset_250k")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_START_DAY = 1000
TARGET_LONG_ROWS = 250_000

# Assumes these are already loaded:
# calendar, prices, sales

calendar = calendar.copy()
prices = prices.copy()
sales = sales.copy()

calendar["date"] = pd.to_datetime(calendar["date"])

all_d_cols = [c for c in sales.columns if c.startswith("d_")]
available_days = sorted([int(c.split("_")[1]) for c in all_d_cols if int(c.split("_")[1]) >= TRAIN_START_DAY])

# Pick dimensions that multiply exactly to 250,000
# 1000 series x 250 days = 250,000
series_count = 1000
day_count = 250

if len(sales) < series_count:
    series_count = len(sales)
    day_count = TARGET_LONG_ROWS // series_count

selected_day_ints = available_days[:day_count]
selected_d_cols = [f"d_{d}" for d in selected_day_ints]

# Choose the most active series over the selected days
series_activity = sales[selected_d_cols].sum(axis=1)
selected_series_idx = series_activity.sort_values(ascending=False).head(series_count).index

sales_subset = sales.loc[
    selected_series_idx,
    ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"] + selected_d_cols
].reset_index(drop=True)

calendar_subset = calendar.loc[calendar["d"].isin(selected_d_cols)].copy().reset_index(drop=True)

valid_item_store = sales_subset[["store_id", "item_id"]].drop_duplicates()
valid_weeks = calendar_subset["wm_yr_wk"].drop_duplicates()

sell_prices_subset = prices.merge(valid_item_store, on=["store_id", "item_id"], how="inner")
sell_prices_subset = sell_prices_subset.loc[
    sell_prices_subset["wm_yr_wk"].isin(valid_weeks)
].reset_index(drop=True)

# Optional sanity check: exact long-row count before joins
expected_long_rows = len(sales_subset) * len(selected_d_cols)

sales_path = EXPORT_DIR / "sales_train_validation_subset.csv"
calendar_path = EXPORT_DIR / "calendar_subset.csv"
prices_path = EXPORT_DIR / "sell_prices_subset.csv"

sales_subset.to_csv(sales_path, index=False)
calendar_subset.to_csv(calendar_path, index=False)
sell_prices_subset.to_csv(prices_path, index=False)

print("Export complete.")
print(f"Selected series: {len(sales_subset)}")
print(f"Selected days: {len(selected_d_cols)}")
print(f"Expected long-format rows after melt: {expected_long_rows}")
print()
print(sales_path)
print(calendar_path)
print(prices_path)

display(FileLink(sales_path))
display(FileLink(calendar_path))
display(FileLink(prices_path))

