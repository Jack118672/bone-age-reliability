"""Data preparation and split-conformal statistics, usable without PyTorch."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

SPLITS = ("train", "val", "cal", "test")
BANDS = ("0-59", "60-119", "120-179", "180+")


def digest_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    # Infinity is stored as a string, never nonstandard JSON numeric syntax.
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.generic):
            return clean(x.item())
        if isinstance(x, float) and not math.isfinite(x):
            return "Infinity" if x > 0 else None
        return x
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(clean(data), indent=2, allow_nan=False) + "\n")


def parse_sex(value):
    s = str(value).strip().lower()
    mapping = {"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}
    if s not in mapping:
        raise ValueError(f"Unrecognized male value {value!r}; expected true/false or 0/1")
    return mapping[s]


def age_band(age):
    return np.asarray(BANDS, dtype=object)[np.digitize(np.asarray(age), [60, 120, 180])]


def read_grayscale(path):
    with Image.open(path) as image:
        # Keep the full source precision for both hashing and normalization.
        if image.mode in ("RGB", "RGBA", "P"):
            image = image.convert("L")
        a = np.asarray(image)
    if a.ndim != 2 or min(a.shape) < 2 or not np.isfinite(a).all():
        raise ValueError(f"Invalid grayscale image: {path}")
    return a


def pixel_digest(path):
    a = read_grayscale(path)
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    # Different PNG compression or metadata cannot hide exact pixel copies.
    h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()


def image_to_square(path, size=224):
    a = read_grayscale(path).astype(np.float32)
    # Fixed per-image min/max map supports 8- and 16-bit PNGs without clipping.
    lo, hi = float(a.min()), float(a.max())
    a = (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)
    h, w = a.shape
    padded = np.zeros((max(h, w), max(h, w)), dtype=np.float32)
    padded[(max(h,w)-h)//2:(max(h,w)-h)//2+h,
           (max(h,w)-w)//2:(max(h,w)-w)//2+w] = a
    gray = Image.fromarray(np.uint8(np.clip(padded * 255, 0, 255)))
    return gray.resize((size, size), Image.Resampling.BILINEAR).convert("RGB")


def training_stats(manifest):
    y = manifest.loc[manifest.split == "train", "boneage"].to_numpy(float)
    if not len(y) or not np.isfinite(y).all():
        raise ValueError("Missing or invalid training targets")
    std = float(y.std(ddof=0))
    if std <= 0:
        raise ValueError("Training targets have zero variation")
    return float(y.mean()), std


def _partition(df, seed):
    warnings = []
    def take(frame, frac, offset):
        strata = frame.male.astype(str) + ":" + age_band(frame.boneage)
        try:
            return train_test_split(frame, test_size=frac, random_state=seed+offset,
                                    stratify=strata)
        except ValueError:
            warnings.append(f"Unstratified group split at stage {offset}: sparse sex/age strata")
            return train_test_split(frame, test_size=frac, random_state=seed+offset)
    train, rest = take(df, .35, 0)
    val, rest = take(rest, 20/35, 1)
    cal, test = take(rest, .5, 2)
    pieces = []
    for name, frame in zip(SPLITS, (train, val, cal, test)):
        pieces.append(frame.assign(split=name))
    return pd.concat(pieces).sort_values("id").reset_index(drop=True), warnings


def prepare(csv_path, image_dir, output_dir, seed=2026):
    out = Path(output_dir)
    if (out / "manifest.csv").exists():
        raise ValueError("Manifest already exists. Reuse it; choose a new directory for a new protocol.")
    df = pd.read_csv(csv_path, dtype=str)
    if not {"id", "boneage", "male"}.issubset(df.columns):
        raise ValueError("CSV requires id, boneage, male columns")
    df = df.copy()
    df["id"] = df.id.str.strip()
    if df.id.isna().any() or not df.id.str.fullmatch(r"[A-Za-z0-9_-]+").all():
        raise ValueError("Missing or unsafe image IDs")
    df["boneage"] = pd.to_numeric(df.boneage, errors="raise")
    if not np.isfinite(df.boneage).all() or (df.boneage < 0).any():
        raise ValueError("Bone ages must be finite nonnegative months")
    df["male"] = df.male.map(parse_sex)
    has_patients = "patient_id" in df
    columns = ["boneage", "male"] + (["patient_id"] if has_patients else [])
    if (df.groupby("id")[columns].nunique(dropna=False) > 1).any().any():
        raise ValueError("Conflicting repeated image IDs; resolve before splitting")
    exact_rows_removed = len(df) - df.id.nunique()
    df = df.drop_duplicates("id").reset_index(drop=True)
    if has_patients:
        if df.patient_id.isna().any() or (df.patient_id.str.strip() == "").any():
            raise ValueError("patient_id must be complete when supplied")
        df["patient_id"] = df.patient_id.str.strip()
    df["path"] = [str((Path(image_dir) / f"{i}.png").resolve()) for i in df.id]
    missing = [p for p in df.path if not Path(p).is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} image files; first: {missing[:3]}")
    df["pixel_hash"] = [pixel_digest(p) for p in df.path]
    if (df.groupby("pixel_hash")[["boneage", "male"]].nunique() > 1).any().any():
        raise ValueError("Identical images have conflicting age/sex annotations")
    # Connected components join subject IDs and decoded-image duplicates.
    parent = list(range(len(df)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        parent[find(j)] = find(i)
    for col in ["pixel_hash"] + (["patient_id"] if has_patients else []):
        seen = {}
        for i, value in enumerate(df[col]):
            if value in seen:
                union(seen[value], i)
            else:
                seen[value] = i
    df["component"] = [find(i) for i in range(len(df))]
    if (df.groupby("component").male.nunique() > 1).any():
        raise ValueError("Known patient/duplicate component has inconsistent recorded sex")
    reps = df.sort_values("id").groupby("component", sort=False).head(1)
    rep_ids = dict(zip(reps.component, reps.id))
    df["group_id"] = df.component.map(rep_ids)
    excluded = df.loc[df.id != df.group_id].copy()
    excluded["reason"] = "Nonrepresentative record in known-patient or exact-image group"
    df = df.loc[df.id == df.group_id].drop(columns="component").copy()
    if len(df) < 40:
        raise ValueError("At least 40 unique analysis units required for the four-way split")
    manifest, warnings = _partition(df, seed)
    if manifest.groupby("group_id").split.nunique().max() != 1:
        raise AssertionError("Group leaked across partitions")
    mean, std = training_stats(manifest)
    out.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out / "manifest.csv", index=False)
    excluded.to_csv(out / "excluded_records.csv", index=False)
    summary = manifest.groupby(["split", "male", pd.Series(age_band(manifest.boneage), index=manifest.index, name="age_band")]).size().reset_index(name="n")
    summary.to_csv(out / "split_counts.csv", index=False)
    audit = dict(seed=seed, requested_fractions=dict(zip(SPLITS, [.65,.15,.10,.10])),
                 analysis_units=len(manifest), exact_repeated_id_rows_removed=exact_rows_removed,
                 grouped_records_excluded=len(excluded), known_patient_mapping_supplied=has_patients,
                 split_unit="known-patient/exact-image connected component" if has_patients else "deduplicated image",
                 subject_independence_verified=False,
                 subject_independence_note="Supplied patient IDs require source verification." if has_patients else "Standard CSV has no patient IDs; repeat subjects cannot be ruled out.",
                 target_mean_train=mean, target_std_train=std,
                 csv_sha256=digest_file(csv_path), manifest_sha256=digest_file(out/"manifest.csv"),
                 warnings=warnings)
    write_json(out / "audit.json", audit)
    return audit


def conformal_quantile(residuals, alpha=.10):
    a = np.asarray(residuals, dtype=float)
    if not 0 < alpha < 1 or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Invalid conformal residuals or alpha")
    n = len(a)
    k = math.ceil((n + 1) * (1 - alpha))
    return math.inf if n == 0 or k > n else float(np.partition(a, k-1)[k-1])


def validate_predictions(df, expected_split=None):
    required = {"id", "group_id", "male", "boneage", "prediction", "split", "manifest_sha256", "model_sha256", "shift"}
    if not required.issubset(df.columns):
        raise ValueError(f"Prediction columns missing: {sorted(required-set(df.columns))}")
    if df.empty or df.id.duplicated().any() or df.group_id.duplicated().any():
        raise ValueError("Predictions require one distinct representative per analysis group")
    for column in ["boneage", "prediction", "male"]:
        if not np.isfinite(df[column]).all():
            raise ValueError(f"Nonfinite values: {column}")
    if not df.male.isin([0,1]).all() or (df.boneage < 0).any() or (df.prediction < 0).any():
        raise ValueError("Invalid target/sex or negative predictions; clip predictions to zero before calibration")
    for col in ["manifest_sha256", "model_sha256", "split", "shift"]:
        if df[col].nunique(dropna=False) != 1 or df[col].isna().any():
            raise ValueError(f"Mixed/missing provenance: {col}")
    if expected_split and df.split.iloc[0] != expected_split:
        raise ValueError(f"Expected {expected_split} predictions")


def calibrate(df, alpha=.1, minimum_group=30):
    validate_predictions(df, "cal")
    if minimum_group < 1:
        raise ValueError("minimum_group must be positive")
    if df["shift"].iloc[0] != "none":
        raise ValueError("Use unshifted calibration data for the preregistered analysis")
    residual = np.abs(df.prediction - df.boneage)
    per_sex = {}
    for sex in [0,1]:
        selected = residual[df.male == sex].to_numpy()
        per_sex[str(sex)] = dict(n=len(selected), q=conformal_quantile(selected, alpha),
                                  stable_for_reporting=len(selected) >= minimum_group)
    return dict(alpha=alpha, n=len(df), global_q=conformal_quantile(residual, alpha),
                sex_q=per_sex, minimum_group=minimum_group,
                calibration_ids=df.id.astype(str).tolist(), calibration_groups=df.group_id.astype(str).tolist(),
                manifest_sha256=df.manifest_sha256.iloc[0], model_sha256=df.model_sha256.iloc[0],
                interval_center="point prediction clipped to nonnegative months before calibration",
                method="finite-sample split conformal with absolute residuals",
                interpretation="Coverage needs exchangeability of analysis units; patient independence is unverified without a verified patient map.")


def interval_columns(df, calibration):
    if df.manifest_sha256.iloc[0] != calibration["manifest_sha256"] or df.model_sha256.iloc[0] != calibration["model_sha256"]:
        raise ValueError("Calibration and evaluation must use the same frozen model and manifest")
    if set(df.id.astype(str)) & set(calibration["calibration_ids"]):
        raise ValueError("Calibration/evaluation image overlap")
    if set(df.group_id.astype(str)) & set(calibration["calibration_groups"]):
        raise ValueError("Calibration/evaluation analysis-group overlap")
    result = df.copy()
    for method in ["global", "sex"]:
        q = np.full(len(df), float(calibration["global_q"])) if method == "global" else np.array([float(calibration["sex_q"][str(int(s))]["q"]) for s in df.male])
        result[f"{method}_lower"] = np.maximum(0, df.prediction.to_numpy() - q)
        result[f"{method}_upper"] = df.prediction.to_numpy() + q
    return result


def subgroup_reports(df, minimum_group=30):
    d = df.assign(age_band=age_band(df.boneage))
    groups = [("overall", "all", d)]
    groups += [("sex", str(s), d[d.male==s]) for s in [0,1]]
    groups += [("bone_age_band", b, d[d.age_band==b]) for b in BANDS]
    groups += [("sex_by_bone_age_band", f"{s}:{b}", d[(d.male==s)&(d.age_band==b)]) for s in [0,1] for b in BANDS]
    rows = []
    for dimension, value, g in groups:
        row = dict(dimension=dimension, value=value, n=len(g), suppressed=len(g)<minimum_group)
        if len(g) >= minimum_group:
            error = g.prediction - g.boneage
            row.update(mae=float(abs(error).mean()), signed_error=float(error.mean()))
            for method in ["global", "sex"]:
                lo, hi = g[f"{method}_lower"], g[f"{method}_upper"]
                row[f"{method}_coverage"] = float(((g.boneage>=lo)&(g.boneage<=hi)).mean())
                row[f"{method}_mean_width"] = float((hi-lo).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def coverage_deviation_summary(df, target=.90, minimum_group=30):
    """Primary target-aware endpoint; between-group equality alone can mislead."""
    if not 0 < target < 1:
        raise ValueError("Coverage target must be between zero and one")
    counts = {str(s): int((df.male == s).sum()) for s in [0, 1]}
    result = dict(target=target, sex_counts=counts,
                  definition="maximum over recorded sex categories of abs(empirical coverage - target)",
                  suppressed=any(n < minimum_group for n in counts.values()))
    if result["suppressed"]:
        return result
    for method in ["global", "sex"]:
        cover = ((df.boneage >= df[f"{method}_lower"]) &
                 (df.boneage <= df[f"{method}_upper"]))
        group_coverage = [float(cover[df.male == s].mean()) for s in [0, 1]]
        result[f"{method}_max_sex_coverage_deviation"] = max(abs(c - target) for c in group_coverage)
        result[f"{method}_between_sex_coverage_gap"] = abs(group_coverage[1] - group_coverage[0])
    result["max_sex_coverage_deviation_difference_sex_minus_global"] = (
        result["sex_max_sex_coverage_deviation"] - result["global_max_sex_coverage_deviation"])
    return result


def bootstrap_summary(df, repeats=1000, seed=2026, minimum_group=30, target=.90):
    """Same resampled rows for both methods and both point baselines."""
    if repeats < 1 or not 0 < target < 1:
        raise ValueError("Bootstrap repeats must be positive and target between zero and one")
    rng = np.random.default_rng(seed)
    error = np.abs(df.prediction.to_numpy()-df.boneage.to_numpy())
    baselines = {col: np.abs(df[col].to_numpy()-df.boneage.to_numpy()) for col in ["baseline_median", "baseline_sex_median"] if col in df}
    cover = {m: ((df.boneage>=df[f"{m}_lower"])&(df.boneage<=df[f"{m}_upper"])).to_numpy(float) for m in ["global","sex"]}
    sexes = df.male.to_numpy()
    gap_ok = all(np.sum(sexes==s) >= minimum_group for s in [0,1])
    samples = {"mae": []}
    for col in baselines: samples[f"mae_difference_model_minus_{col}"] = []
    if gap_ok:
        samples.update(global_coverage_gap=[], sex_coverage_gap=[], coverage_gap_difference_sex_minus_global=[])
        samples.update(global_max_sex_coverage_deviation=[], sex_max_sex_coverage_deviation=[],
                       max_sex_coverage_deviation_difference_sex_minus_global=[])
    for _ in range(repeats):
        idx = rng.integers(0, len(df), len(df))
        samples["mae"].append(error[idx].mean())
        for col, values in baselines.items(): samples[f"mae_difference_model_minus_{col}"].append((error[idx]-values[idx]).mean())
        if gap_ok and all(np.any(sexes[idx]==s) for s in [0,1]):
            group_coverage = {m: [cover[m][idx][sexes[idx]==s].mean() for s in [0,1]] for m in cover}
            gaps = {m: abs(values[1]-values[0]) for m,values in group_coverage.items()}
            samples["global_coverage_gap"].append(gaps["global"])
            samples["sex_coverage_gap"].append(gaps["sex"])
            samples["coverage_gap_difference_sex_minus_global"].append(gaps["sex"]-gaps["global"])
            deviations = {m: max(abs(value-target) for value in values) for m,values in group_coverage.items()}
            samples["global_max_sex_coverage_deviation"].append(deviations["global"])
            samples["sex_max_sex_coverage_deviation"].append(deviations["sex"])
            samples["max_sex_coverage_deviation_difference_sex_minus_global"].append(deviations["sex"]-deviations["global"])
    return {name: {"ci95": np.quantile(values,[.025,.975]).tolist(), "valid_resamples":len(values)} for name,values in samples.items() if values}
