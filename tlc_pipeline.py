"""
tlc_pipeline.py
Week 1 - Data Collection and Cleaning Strategies in Logistics
Dataset: NYC TLC Yellow Taxi Trip Records, January 2021

Stages: 1 collect -> 2 load/preview -> 3 profile -> 4 clean -> 5 verify -> 6 export
Run:    python tlc_pipeline.py
"""
import hashlib, json, os, platform, sys, time, urllib.request
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# 0. CONFIGURATION (every threshold is an explicit, adjustable assumption)
# ----------------------------------------------------------------------------
DATA_DIR, OUT_DIR = "data", "results"
TRIP_URL = ("https://github.com/DataTalksClub/nyc-tlc-data/releases/download/"
            "yellow/yellow_tripdata_2021-01.csv.gz")      # mirror of official TLC file
ZONE_URL = ("https://github.com/DataTalksClub/nyc-tlc-data/releases/download/"
            "misc/taxi_zone_lookup.csv")
TRIP_FILE = os.path.join(DATA_DIR, "yellow_2021-01.csv.gz")
ZONE_FILE = os.path.join(DATA_DIR, "taxi_zone_lookup.csv")

PERIOD_START, PERIOD_END = pd.Timestamp("2021-01-01"), pd.Timestamp("2021-02-01")
MAX_DURATION_H, MAX_DISTANCE_MI, MAX_SPEED_MPH = 24, 200, 100
VALID_VENDOR = {1, 2}
VALID_RATECODE = {1, 2, 3, 4, 5, 6}
VALID_PAYMENT = {1, 2, 3, 4, 5, 6}
MONEY_COLS = ["fare_amount", "extra", "mta_tax", "tip_amount", "tolls_amount",
              "improvement_surcharge", "congestion_surcharge"]
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


# ----------------------------------------------------------------------------
# 1. COLLECTION: idempotent download + SHA-256 fingerprint
# ----------------------------------------------------------------------------
def download(url, path, retries=3):
    """Download once; reuse the local copy on later runs. Retries on failure."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research)"})
            with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
                f.write(r.read())
            return
        except Exception as exc:                       # network errors are expected
            print(f"  attempt {attempt} failed: {exc}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"could not download {url}")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# 2. LOADING: explicit dtypes avoid mixed-type warnings and wasted memory
# ----------------------------------------------------------------------------
def load_raw(path):
    dtypes = {"VendorID": "float64", "passenger_count": "float64", "RatecodeID": "float64",
              "payment_type": "float64", "store_and_fwd_flag": "object"}
    df = pd.read_csv(path, dtype=dtypes)
    df.columns = df.columns.str.strip()                # defensive: stray whitespace
    return df


# ----------------------------------------------------------------------------
# 3. RULES: ONE definition used for both profiling and cleaning
# ----------------------------------------------------------------------------
def derive(df):
    """Parse timestamps and derive duration / speed. Unparseable -> NaT."""
    out = df.copy()
    out["pickup"] = pd.to_datetime(out["tpep_pickup_datetime"], errors="coerce")
    out["dropoff"] = pd.to_datetime(out["tpep_dropoff_datetime"], errors="coerce")
    out["duration_min"] = (out["dropoff"] - out["pickup"]).dt.total_seconds() / 60
    with np.errstate(divide="ignore", invalid="ignore"):
        out["speed_mph"] = out["trip_distance"] / (out["duration_min"] / 60)
    return out


def hard_rules(d, zone_ids):
    """Return {rule_name: boolean Series (True = violation)}. Overlapping by design."""
    return {
        "unparseable_timestamp": d["pickup"].isna() | d["dropoff"].isna(),
        "pickup_outside_period": (d["pickup"] < PERIOD_START) | (d["pickup"] >= PERIOD_END),
        "duration_non_positive": d["duration_min"] <= 0,
        "duration_over_24h": d["duration_min"] > MAX_DURATION_H * 60,
        "distance_non_positive": d["trip_distance"] <= 0,
        "distance_over_200mi": d["trip_distance"] > MAX_DISTANCE_MI,
        "speed_over_100mph": d["speed_mph"] > MAX_SPEED_MPH,
        "fare_or_total_non_positive": (d["fare_amount"] <= 0) | (d["total_amount"] <= 0),
        "negative_charge": (d[MONEY_COLS] < 0).any(axis=1),
        "unknown_zone_id": ~d["PULocationID"].isin(zone_ids) | ~d["DOLocationID"].isin(zone_ids),
    }


def reconciliation(d):
    """Share of rows whose itemised charges sum to total_amount (+/- 1 cent)."""
    calc = d[MONEY_COLS].fillna(0).sum(axis=1)
    return ((calc - d["total_amount"]).abs() <= 0.011)


def reconciliation_class(d):
    """Classify each row by how total_amount relates to its itemised charges.
    full            : total == sum of all 7 itemised charges
    excl_congestion : total == sum WITHOUT congestion_surcharge (vendor convention)
    unreconciled    : neither holds (unitemised extra amount)"""
    full = d[MONEY_COLS].fillna(0).sum(axis=1)
    part = full - d["congestion_surcharge"].fillna(0)
    ok_full = (full - d["total_amount"]).abs() <= 0.011
    ok_part = (part - d["total_amount"]).abs() <= 0.011
    cls = np.where(ok_full, "full", np.where(ok_part, "excl_congestion", "unreconciled"))
    return pd.Series(cls, index=d.index)


# ----------------------------------------------------------------------------
# 4. CLEANING MODULE
# ----------------------------------------------------------------------------
def clean(raw, zone_ids):
    log = {}                                           # audit trail of every step
    df = raw.copy()
    n0 = len(df)

    # 4.1 duplicates (exact, all original columns)
    dup = df.duplicated(keep="first")
    log["exact_duplicates_removed"] = int(dup.sum())
    df = df[~dup]

    # 4.2 timestamps + derived fields
    d = derive(df)

    # 4.3 category normalisation (BEFORE flags so that repairs are recorded)
    d["vendor_was_null"] = d["VendorID"].isna()
    d["repaired_any_field"] = False

    # store_and_fwd_flag: trim, upper-case, anything else -> 'Unknown'
    flag = d["store_and_fwd_flag"].astype("string").str.strip().str.upper()
    bad_flag = ~flag.isin(["Y", "N"])
    log["store_and_fwd_set_unknown"] = int(bad_flag.sum())
    d["store_and_fwd_flag"] = flag.where(~bad_flag, "Unknown")

    # RatecodeID: invalid / missing -> 99 (unknown, per data dictionary convention)
    bad_rate = ~d["RatecodeID"].isin(VALID_RATECODE)
    log["ratecode_set_99"] = int(bad_rate.sum())
    d["RatecodeID"] = d["RatecodeID"].where(~bad_rate, 99)

    # payment_type: invalid / missing -> 5 (unknown)
    bad_pay = ~d["payment_type"].isin(VALID_PAYMENT)
    log["payment_set_5"] = int(bad_pay.sum())
    d["payment_type"] = d["payment_type"].where(~bad_pay, 5)

    # VendorID: invalid / missing -> <NA> (a source-system ID cannot be imputed)
    bad_vendor = ~d["VendorID"].isin(VALID_VENDOR)
    log["vendor_set_null"] = int(bad_vendor.sum())
    d["VendorID"] = d["VendorID"].where(~bad_vendor)

    # passenger_count: missing, <1 or >6 -> mode of valid values, flagged
    valid_pc = d["passenger_count"].between(1, 6)
    mode_pc = d.loc[valid_pc, "passenger_count"].mode().iloc[0]
    log["passenger_mode_used"] = float(mode_pc)
    log["passenger_repaired"] = int((~valid_pc).sum())
    d.loc[~valid_pc, "repaired_any_field"] = True
    d["passenger_count"] = d["passenger_count"].where(valid_pc, mode_pc)

    # congestion_surcharge nulls -> 0.0 (none occur here, kept for schema robustness)
    nulls_fee = d["congestion_surcharge"].isna()
    log["fee_nulls_filled"] = int(nulls_fee.sum())
    d["congestion_surcharge"] = d["congestion_surcharge"].fillna(0.0)
    d["repaired_any_field"] |= bad_rate | bad_pay | bad_flag | nulls_fee

    # 4.4 hard-rule removal (impossible records)
    rules = hard_rules(d, zone_ids)
    any_bad = pd.concat(rules.values(), axis=1).any(axis=1)
    log["hard_rule_rows_removed"] = int(any_bad.sum())
    d = d[~any_bad].copy()

    # 4.5 outlier FLAGS (Tukey fences on log1p), rows retained
    for col in ["trip_distance", "fare_amount", "duration_min", "speed_mph"]:
        x = np.log1p(d[col])
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        d[f"outlier_{col}"] = (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)
        log[f"outlier_flag_{col}"] = int(d[f"outlier_{col}"].sum())
    d["any_outlier"] = d.filter(like="outlier_").any(axis=1)

    # 4.55 charge harmonisation: vendor-specific totals -> one convention
    d["charge_class"] = reconciliation_class(d)
    itemised = d[MONEY_COLS].sum(axis=1).round(2)
    d["total_amount_harmonised"] = np.where(d["charge_class"] != "unreconciled",
                                            itemised, d["total_amount"])
    log["charge_class_full"] = int((d["charge_class"] == "full").sum())
    log["charge_class_excl_congestion"] = int((d["charge_class"] == "excl_congestion").sum())
    log["charge_class_unreconciled"] = int((d["charge_class"] == "unreconciled").sum())

    # 4.6 type normalisation: nullable ints for codes, float32 for distance
    for col, t in [("VendorID", "Int8"), ("RatecodeID", "Int8"), ("payment_type", "Int8"),
                   ("passenger_count", "Int8"), ("PULocationID", "Int16"), ("DOLocationID", "Int16")]:
        d[col] = d[col].astype("Int64").astype(t)
    d["trip_distance"] = d["trip_distance"].astype("float32")
    d["store_and_fwd_flag"] = d["store_and_fwd_flag"].astype("category")

    # 4.7 standardised time features (analysis-ready)
    d["pickup_date"] = d["pickup"].dt.date
    d["pickup_hour"] = d["pickup"].dt.hour.astype("int8")
    d["pickup_dow"] = d["pickup"].dt.day_name()

    log["rows_in"], log["rows_out"] = n0, len(d)
    return d, log, rules


# ----------------------------------------------------------------------------
# 5. QUALITY INDICATORS
# ----------------------------------------------------------------------------
ORIG = ["VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count",
        "trip_distance", "RatecodeID", "store_and_fwd_flag", "PULocationID", "DOLocationID",
        "payment_type", "fare_amount", "extra", "mta_tax", "tip_amount", "tolls_amount",
        "improvement_surcharge", "total_amount", "congestion_surcharge"]


def indicators(frame, zone_ids, is_clean):
    d = frame if is_clean else derive(frame)
    cols = ORIG if not is_clean else ["VendorID", "pickup", "dropoff", "passenger_count",
            "trip_distance", "RatecodeID", "store_and_fwd_flag", "PULocationID", "DOLocationID",
            "payment_type", "fare_amount", "extra", "mta_tax", "tip_amount", "tolls_amount",
            "improvement_surcharge", "total_amount", "congestion_surcharge"]
    cells = d[cols].size
    miss = int(d[cols].isna().sum().sum())
    viol = pd.concat(hard_rules(d, zone_ids).values(), axis=1).any(axis=1)
    rec = reconciliation(d)
    vaware = (reconciliation_class(d) != "unreconciled")
    return {
        "rows": int(len(d)),
        "missing_cells": miss,
        "completeness_pct": round(100 * (1 - miss / cells), 3),
        "exact_duplicates": int(frame[ORIG].duplicated().sum()) if not is_clean else 0,
        "validity_pct": round(100 * (1 - viol.mean()), 3),
        "rows_violating_any_rule": int(viol.sum()),
        "reconciliation_pct": round(100 * rec.mean(), 3),
        "reconciliation_vendor_aware_pct": round(100 * vaware.mean(), 3),
    }


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    t0 = time.time()
    print("[1] collecting"); download(TRIP_URL, TRIP_FILE); download(ZONE_URL, ZONE_FILE)
    meta = {"trip_file": TRIP_FILE, "trip_bytes": os.path.getsize(TRIP_FILE),
            "trip_sha256": sha256(TRIP_FILE), "zone_sha256": sha256(ZONE_FILE),
            "python": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__, "matplotlib": matplotlib.__version__,
            "source_url": TRIP_URL}

    print("[2] loading + preview")
    raw = load_raw(TRIP_FILE)
    zones = pd.read_csv(ZONE_FILE)
    zone_ids = set(zones["LocationID"])
    meta["rows"], meta["cols"] = raw.shape
    meta["raw_memory_mb"] = round(raw.memory_usage(deep=True).sum() / 1e6, 1)
    raw.head(5).to_csv(f"{OUT_DIR}/preview_head.csv", index=False)
    raw.dtypes.astype(str).to_csv(f"{OUT_DIR}/raw_dtypes.csv", header=["dtype"])

    print("[3] profiling")
    before = indicators(raw, zone_ids, False)
    draw = derive(raw)
    rules_raw = hard_rules(draw, zone_ids)
    rv = pd.Series({k: int(v.sum()) for k, v in rules_raw.items()})
    rv.to_csv(f"{OUT_DIR}/rule_violations_raw.csv", header=["rows"])
    miss_raw = raw.isna().sum()
    miss_raw.to_csv(f"{OUT_DIR}/missing_raw.csv", header=["missing"])
    raw.describe().T.to_csv(f"{OUT_DIR}/describe_raw.csv")
    # are nulls co-occurring? (all 4 categorical fields null on the same rows?)
    nullcols = ["VendorID", "passenger_count", "RatecodeID", "store_and_fwd_flag", "payment_type"]
    meta["null_cooccurrence_rows"] = int(raw[nullcols].isna().all(axis=1).sum())
    meta["any_null_rows"] = int(raw[nullcols].isna().any(axis=1).sum())
    # nulls vs payment/other behaviour
    nullrow = raw["VendorID"].isna()
    meta["null_group_mean_fare"] = round(float(raw.loc[nullrow, "fare_amount"].mean()), 3)
    meta["nonnull_group_mean_fare"] = round(float(raw.loc[~nullrow, "fare_amount"].mean()), 3)
    meta["null_group_mean_dist_median"] = round(float(raw.loc[nullrow, "trip_distance"].median()), 3)
    meta["nonnull_group_dist_median"] = round(float(raw.loc[~nullrow, "trip_distance"].median()), 3)
    meta["null_group_zero_dist_pct"] = round(100 * float((raw.loc[nullrow, "trip_distance"] <= 0).mean()), 2)
    meta["nonnull_zero_dist_pct"] = round(100 * float((raw.loc[~nullrow, "trip_distance"] <= 0).mean()), 2)
    pk = draw["pickup"]
    meta["pickup_min"], meta["pickup_max"] = str(pk.min()), str(pk.max())
    out_period = draw.loc[rules_raw["pickup_outside_period"], "pickup"].dt.strftime("%Y-%m").value_counts()
    out_period.to_csv(f"{OUT_DIR}/pickup_outside_by_month.csv", header=["rows"])
    # categorical value counts (raw)
    for c in ["VendorID", "RatecodeID", "payment_type", "store_and_fwd_flag", "passenger_count"]:
        raw[c].value_counts(dropna=False).rename_axis(c).to_csv(f"{OUT_DIR}/vc_raw_{c}.csv", header=["rows"])
    # duplicate check on a relaxed key (near-duplicates): same pickup time, PU, DO, total
    key = ["tpep_pickup_datetime", "PULocationID", "DOLocationID", "total_amount"]
    meta["near_duplicate_rows"] = int(raw.duplicated(subset=key, keep="first").sum())
    # long examples for the report
    ex = draw.loc[rules_raw["duration_non_positive"] | rules_raw["distance_over_200mi"]
                  | rules_raw["negative_charge"] | rules_raw["pickup_outside_period"]]
    ex = ex.sample(8, random_state=7)[["tpep_pickup_datetime", "tpep_dropoff_datetime",
         "trip_distance", "fare_amount", "total_amount", "PULocationID", "DOLocationID"]]
    ex.to_csv(f"{OUT_DIR}/bad_examples.csv", index=False)
    top = draw.sort_values("trip_distance", ascending=False).head(5)[
        ["tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance", "fare_amount", "total_amount"]]
    top.to_csv(f"{OUT_DIR}/top_distance.csv", index=False)

    print("[4] cleaning")
    cleaned, log, _ = clean(raw, zone_ids)
    after = indicators(cleaned, zone_ids, True)
    h = (cleaned[MONEY_COLS].sum(axis=1).round(2) - cleaned["total_amount_harmonised"]).abs() <= 0.011
    after["reconciliation_harmonised_pct"] = round(100 * h.mean(), 3)
    # vendor-level evidence for the report
    vend = raw.assign(cls=reconciliation_class(raw)).groupby(raw["VendorID"].fillna(-1).astype(int))["cls"] \
              .value_counts().unstack(fill_value=0)
    vend.to_csv(f"{OUT_DIR}/recon_by_vendor.csv")
    gaps = (raw["total_amount"] - raw[MONEY_COLS].sum(axis=1)).round(2)
    gaps[reconciliation_class(raw) == "unreconciled"].value_counts().head(6).to_csv(f"{OUT_DIR}/unreconciled_gaps.csv", header=["rows"])

    # ---- self-test: prove the duplicate-removal step works by injecting known duplicates
    inj = pd.concat([raw, raw.sample(1000, random_state=1)], ignore_index=True)
    _, tlog, _ = clean(inj, zone_ids)
    log["dedup_selftest_injected"] = 1000
    log["dedup_selftest_removed"] = tlog["exact_duplicates_removed"]
    json.dump({"before": before, "after": after, "log": log}, open(f"{OUT_DIR}/indicators.json", "w"), indent=2)

    # after-cleaning evidence
    cleaned_desc = cleaned[["trip_distance", "fare_amount", "total_amount", "duration_min", "speed_mph"]].describe().T
    cleaned_desc.to_csv(f"{OUT_DIR}/describe_clean.csv")
    cleaned[["VendorID", "passenger_count", "RatecodeID", "payment_type", "store_and_fwd_flag"]].apply(
        lambda s: s.value_counts(dropna=False)).to_csv(f"{OUT_DIR}/vc_clean.csv")
    for c in ["VendorID", "RatecodeID", "payment_type", "store_and_fwd_flag", "passenger_count"]:
        cleaned[c].value_counts(dropna=False).rename_axis(c).to_csv(f"{OUT_DIR}/vc_clean_{c}.csv", header=["rows"])
    cleaned["any_outlier"].mean()
    meta["any_outlier_rows"] = int(cleaned["any_outlier"].sum())
    meta["repaired_rows"] = int(cleaned["repaired_any_field"].sum())
    meta["clean_dtypes"] = {k: str(v) for k, v in cleaned.dtypes.items()}
    cleaned.head(5).to_csv(f"{OUT_DIR}/preview_clean.csv", index=False)
    hourly = cleaned.groupby("pickup_hour").agg(trips=("fare_amount", "size"),
                                                mean_speed=("speed_mph", "mean"),
                                                mean_fare=("fare_amount", "mean")).round(2)
    hourly.to_csv(f"{OUT_DIR}/hourly.csv")
    bor = cleaned.merge(zones, left_on="PULocationID", right_on="LocationID", how="left")
    bor.groupby("Borough").size().sort_values(ascending=False).to_csv(f"{OUT_DIR}/pickups_by_borough.csv", header=["trips"])
    # effect of cleaning on headline statistics
    eff = pd.DataFrame({
        "raw": [raw["trip_distance"].mean(), raw["trip_distance"].median(), raw["trip_distance"].max(),
                raw["fare_amount"].mean(), raw["fare_amount"].min(), raw["fare_amount"].max()],
        "clean": [cleaned["trip_distance"].mean(), cleaned["trip_distance"].median(), cleaned["trip_distance"].max(),
                  cleaned["fare_amount"].mean(), cleaned["fare_amount"].min(), cleaned["fare_amount"].max()]},
        index=["mean distance (mi)", "median distance (mi)", "max distance (mi)",
               "mean fare ($)", "min fare ($)", "max fare ($)"]).round(3)
    eff.to_csv(f"{OUT_DIR}/effect_on_stats.csv")

    # ---------------------------- figures ----------------------------
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    # Fig 1: missing values per column
    fig, ax = plt.subplots(figsize=(7, 4))
    m = miss_raw[miss_raw > 0].sort_values()
    ax.barh(m.index, m.values, color="#B5483A")
    for i, v in enumerate(m.values):
        ax.text(v, i, f" {v:,}", va="center")
    ax.set_xlabel("Missing values (raw data)"); ax.set_xlim(0, m.max() * 1.2)
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig1_missing.png", dpi=170); plt.close()
    # Fig 2: rule violations
    fig, ax = plt.subplots(figsize=(7, 4))
    r = rv[rv > 0].sort_values()
    ax.barh(r.index, r.values, color="#1F4E79")
    for i, v in enumerate(r.values):
        ax.text(v, i, f" {v:,}", va="center")
    ax.set_xscale("symlog"); ax.set_xlim(0, r.max() * 6)
    ax.set_xlabel("Rows violating rule (raw, symmetric-log axis)")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig2_rules.png", dpi=170); plt.close()
    # Fig 3: distance distribution before/after
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    axs[0].hist(np.log10(raw["trip_distance"].clip(lower=0.01)), bins=80, color="#B5483A")
    axs[0].set_title("Raw: log10(trip distance)"); axs[0].set_xlabel("log10(miles)"); axs[0].set_ylabel("Trips")
    axs[1].hist(np.log10(cleaned["trip_distance"].astype(float)), bins=80, color="#2E7D4F")
    axs[1].set_title("Cleaned: log10(trip distance)"); axs[1].set_xlabel("log10(miles)")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig3_distance.png", dpi=170); plt.close()
    # Fig 4: fare boxplot before/after
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.boxplot([raw["fare_amount"].clip(-100, 300), cleaned["fare_amount"].clip(-100, 300)],
               tick_labels=["Raw", "Cleaned"], showfliers=True, flierprops={"markersize": 2})
    ax.set_ylabel("fare_amount ($, clipped to [-100, 300])")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig4_fare.png", dpi=170); plt.close()
    # Fig 5: pickups by hour and mean speed
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(hourly.index, hourly["trips"], color="#1F4E79"); ax.set_xlabel("Pickup hour"); ax.set_ylabel("Trips")
    ax2 = ax.twinx(); ax2.plot(hourly.index, hourly["mean_speed"], color="#E07B00", marker="o", ms=3)
    ax2.set_ylabel("Mean speed (mph)", color="#E07B00"); ax2.spines["right"].set_visible(True)
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig5_hourly.png", dpi=170); plt.close()
    # Fig 6: before/after indicator bars
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labs = ["Completeness", "Validity", "Strict\nreconciliation", "Vendor-aware\nreconciliation"]
    b = [before["completeness_pct"], before["validity_pct"], before["reconciliation_pct"], before["reconciliation_vendor_aware_pct"]]
    a = [after["completeness_pct"], after["validity_pct"], after["reconciliation_pct"], after["reconciliation_vendor_aware_pct"]]
    x = np.arange(4)
    ax.bar(x - 0.2, b, 0.4, label="Raw", color="#B5483A"); ax.bar(x + 0.2, a, 0.4, label="Cleaned", color="#2E7D4F")
    for i in range(4):
        ax.text(x[i] - 0.2, b[i] + 0.2, f"{b[i]:.2f}", ha="center", fontsize=8)
        ax.text(x[i] + 0.2, a[i] + 0.2, f"{a[i]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_ylim(60, 106); ax.set_ylabel("%"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2)
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig6_indicators.png", dpi=170); plt.close()

    print("[5] export")
    out_cols = ["VendorID", "pickup", "dropoff", "duration_min", "passenger_count", "trip_distance",
                "speed_mph", "RatecodeID", "store_and_fwd_flag", "PULocationID", "DOLocationID",
                "payment_type", "fare_amount", "extra", "mta_tax", "tip_amount", "tolls_amount",
                "improvement_surcharge", "congestion_surcharge", "total_amount", "pickup_hour",
                "pickup_dow", "repaired_any_field", "any_outlier", "charge_class", "total_amount_harmonised"]
    cleaned[out_cols].to_csv(f"{OUT_DIR}/yellow_2021-01_clean.csv.gz", index=False, compression="gzip")
    meta["clean_csv_bytes"] = os.path.getsize(f"{OUT_DIR}/yellow_2021-01_clean.csv.gz")
    meta["runtime_s"] = round(time.time() - t0, 1)
    json.dump(meta, open(f"{OUT_DIR}/run_metadata.json", "w"), indent=2, default=str)
    print(json.dumps({"before": before, "after": after, "log": log}, indent=2))
    print("done in", meta["runtime_s"], "s")
