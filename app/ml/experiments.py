"""
Стенд експериментів з моделлю: варіанти алгоритму, фіч і режимів прогнозу,
кожен оцінений walk-forward по сезонах і порівняний парним bootstrap з
поточною моделлю та простими baseline. Запуск - scripts/experiments.py.

Чим відрізняється від app/ml/evaluate.py (оцінка саме продакшен-моделі):
  - модель збирається з конфігурації Cfg - можна міняти фічі, параметри,
    функцію підсилення LambdaRank, спосіб змішування ансамблю тощо;
    Cfg() за замовчуванням відтворює app.ml.train.fit_bundle() точно
    (перевіряє tests/test_ml_experiments.py);
  - метрики на гонку рахуються по ПРОГНОЗОВАНОМУ МІСЦЮ (ранг у гонці), а не
    по очікуваній позиції: так модель і baseline порівнюються однаково;
    MAE очікуваної позиції зберігається окремо (mae_expected);
  - є топ-10 і кілька baseline для режиму до кваліфікації.

DNF-класифікатор тут не тренується: у всіх сезонах 2014-2026 підбір на val
обирає use_dnf=False (P(DNF) у позицію не домішується), тож на прогноз
позиції він не впливає.
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

from app.ml import config
from app.ml.dataset import Dataset
from app.ml.train import ALPHA_GRID, QUALI_FEATURES

METRICS = ["mae", "spearman", "podium", "top10", "top1"]
LOWER_IS_BETTER = {"mae"}


# ---------------------------------------------------------------------------
# Конфігурація варіанта
# ---------------------------------------------------------------------------

@dataclass
class Cfg:
    description: str = ""
    group: str = ""
    # з чим порівнювати: інший варіант (поточна модель режиму) і baseline
    reference: str = "v0_current"
    baseline: str = "base_quali"
    use_cat: bool = True                  # категоріальні ID пілота/команди/траси
    min_train_year: int = config.MIN_YEAR
    recency_halflife: float | None = None  # вага рядка 0.5**(вік у сезонах / halflife)
    alpha_by: str = "mae"                 # як обирати вагу ранкера: mae | rankmae | spearman
    gain: str = "linear"                  # label_gain LambdaRank: linear | exp | pow
    train_on_dnf: bool = False            # ранкер і XGB вчаться й на рядках сходів
    blend: str = "pos"                    # pos: alpha*ранг + (1-alpha)*позиція XGB; rank: обидва ранги
    use_xgb: bool = True
    drop_features: frozenset = frozenset()
    drop_prefixes: tuple = ()
    mask_quali_in_eval: bool = False      # як сайт до появи pre_quali: фічі кваліфікації порожні
    feature_fns: tuple = ()               # (df_model, dataset) -> list[нових фіч]
    lgb_params: dict = field(default_factory=dict)
    xgb_params: dict = field(default_factory=dict)
    rk_eval_at: tuple = (3, 5, 10)
    rk_early_stopping: int | None = 80    # None - без early stopping
    seeds: tuple = ()                     # бегінг: усереднити прогноз моделей з цими seed


# ---------------------------------------------------------------------------
# Додаткові фічі (лише для експериментів; у продакшені їх немає)
# ---------------------------------------------------------------------------

REL_BASE = [
    "driver_avg_pos_5", "driver_avg_pos_10", "driver_avg_quali_5", "driver_pts_5",
    "driver_pts_10", "driver_quali_pace_3", "driver_quali_pace_5", "driver_cum_avg_pos",
    "con_avg_pos_5", "con_avg_pos_10", "con_avg_quali_5", "con_pts_5",
    "con_quali_pace_3", "con_quali_pace_5", "track_avg_pos", "champ_points",
    "early_pace_gap_5", "driver_gain_5", "driver_dnf_rate_10", "con_dnf_rate_5",
]


def add_relative_features(dm: pd.DataFrame, dataset: Dataset) -> list[str]:
    """Фічі відносно ЦЬОГО поля: процентиль у гонці (rk_) і відхилення від
    середнього по гонці (ct_). Усе з фіч, відомих до старту."""
    new = []
    g = dm.groupby("raceId")
    for c in REL_BASE + [c for c in dm.columns if c.startswith("pr_") and dm[c].dtype.kind == "f"]:
        if c not in dm.columns:
            continue
        dm[f"rk_{c}"] = g[c].rank(pct=True)
        new.append(f"rk_{c}")
        if c in REL_BASE:
            dm[f"ct_{c}"] = dm[c] - g[c].transform("mean")
            new.append(f"ct_{c}")
    return new


RACE_PACE_SC_FACTOR = 1.07   # коло, де медіана поля > 107% типового кола гонки - SC/VSC/дощ
RACE_PACE_OWN_FACTOR = 1.05  # коло пілота > 105% його медіани - трафік/інцидент
RACE_PACE_MIN_LAPS = 5


def race_pace_table() -> pd.DataFrame:
    """Гоночний темп пілота в кожній МИНУЛІЙ гонці (raceId, driverId,
    race_pace_pct): медіана по чистих колах відношення часу кола до медіани
    поля на тому самому колі, %. Нормування по колу прибирає вплив палива й
    еволюції траси. Без кола 1, кіл заїзду/виїзду з піт-лейну і кіл під SC."""
    lt = pd.read_csv(os.path.join(config.DATA_DIR, "lap_times.csv"),
                     usecols=["raceId", "driverId", "lap", "milliseconds"])
    ps = pd.read_csv(os.path.join(config.DATA_DIR, "pit_stops.csv"), usecols=["raceId", "driverId", "lap"])
    lt["milliseconds"] = pd.to_numeric(lt["milliseconds"], errors="coerce")
    lt = lt[lt["lap"] >= 2].dropna(subset=["milliseconds"])

    pit = pd.concat([ps, ps.assign(lap=ps["lap"] + 1)]).drop_duplicates()
    lt = lt.merge(pit.assign(_pit=True), on=["raceId", "driverId", "lap"], how="left")
    lt = lt[lt["_pit"].isna()].drop(columns="_pit")

    lap_med = lt.groupby(["raceId", "lap"])["milliseconds"].transform("median")
    typical = lap_med.groupby(lt["raceId"]).transform("median")
    keep = lap_med <= RACE_PACE_SC_FACTOR * typical
    lt, lap_med = lt[keep].copy(), lap_med[keep]
    lt["rel"] = lt["milliseconds"] / lap_med - 1.0
    own = lt.groupby(["raceId", "driverId"])["milliseconds"].transform("median")
    lt = lt[lt["milliseconds"] <= RACE_PACE_OWN_FACTOR * own]

    agg = lt.groupby(["raceId", "driverId"]).agg(race_pace_pct=("rel", "median"), n=("rel", "size"))
    agg = agg[agg["n"] >= RACE_PACE_MIN_LAPS].drop(columns="n").reset_index()
    agg["race_pace_pct"] *= 100
    return agg


def add_race_pace_features(dm: pd.DataFrame, dataset: Dataset) -> list[str]:
    """Ковзні середні гоночного темпу за ПОПЕРЕДНІ гонки (shift) - пілота і
    команди (по гонках команди), плюс "гонка проти кваліфікації": темп у
    гонці мінус відставання в кваліфікації від медіани поля, %."""
    raw = dataset.raw[["raceId", "driverId", "constructorId", "date", "delta_to_pole_pct"]]
    raw = raw.drop_duplicates(["raceId", "driverId"]).merge(race_pace_table(), on=["raceId", "driverId"], how="left")
    q_med = raw.groupby("raceId")["delta_to_pole_pct"].transform("median")
    raw["race_vs_quali"] = raw["race_pace_pct"] - (raw["delta_to_pole_pct"] - q_med)

    def roll(s, w):
        return s.shift(1).rolling(w, min_periods=2).mean()

    raw = raw.sort_values(["driverId", "date"])
    g = raw.groupby("driverId")
    raw["drv_race_pace_3"] = g["race_pace_pct"].transform(lambda x: roll(x, 3))
    raw["drv_race_pace_5"] = g["race_pace_pct"].transform(lambda x: roll(x, 5))
    raw["drv_race_vs_quali_5"] = g["race_vs_quali"].transform(lambda x: roll(x, 5))

    ct = (raw.groupby(["constructorId", "raceId"], as_index=False)
          .agg(date=("date", "first"), cp=("race_pace_pct", "mean"), cvq=("race_vs_quali", "mean"))
          .sort_values(["constructorId", "date"]))
    cg = ct.groupby("constructorId")
    ct["con_race_pace_3"] = cg["cp"].transform(lambda x: roll(x, 3))
    ct["con_race_pace_5"] = cg["cp"].transform(lambda x: roll(x, 5))
    ct["con_race_vs_quali_5"] = cg["cvq"].transform(lambda x: roll(x, 5))
    new = ["drv_race_pace_3", "drv_race_pace_5", "drv_race_vs_quali_5",
           "con_race_pace_3", "con_race_pace_5", "con_race_vs_quali_5"]
    raw = raw.merge(ct[["constructorId", "raceId", *new[3:]]], on=["constructorId", "raceId"], how="left")
    m = dm[["raceId", "driverId"]].merge(raw[["raceId", "driverId", *new]], on=["raceId", "driverId"], how="left")
    for c in new:
        dm[c] = m[c].to_numpy()
    return new


# ---------------------------------------------------------------------------
# Модель
# ---------------------------------------------------------------------------

def _label_gain(kind: str, n: int = config.MAX_REL + 1) -> list:
    if kind == "linear":
        return list(range(n))
    if kind == "exp":
        return [float(2 ** (i / 4) - 1) for i in range(n)]
    if kind == "pow":
        return [float(i ** 1.5) for i in range(n)]
    raise ValueError(kind)


def mask_quali(df: pd.DataFrame) -> pd.DataFrame:
    """Рядки так, як їх бачить модель до кваліфікації в app/ml/live.py."""
    df = df.copy()
    for c in QUALI_FEATURES - {"progressed_to_q3", "grid_penalty"}:
        if c in df.columns:
            df[c] = np.nan
    df["progressed_to_q3"] = 0
    df["grid_penalty"] = 0.0
    return df


def per_race(df: pd.DataFrame, score: str) -> pd.DataFrame:
    """Метрики на гонку: прогнозоване місце = ранг score у гонці."""
    rows = []
    for race_id, g in df.groupby("raceId"):
        rank = g[score].rank(method="first")
        a = g["positionOrder"]
        rows.append({
            "raceId": race_id,
            "year": int(g["year"].iloc[0]),
            "mae": float((a - rank).abs().mean()),
            "spearman": spearmanr(a, rank)[0] if len(g) >= 5 else np.nan,
            "podium": len(set(g.loc[a <= 3, "driverId"]) & set(g.loc[rank <= 3, "driverId"])) / 3,
            "top10": len(set(g.loc[a <= 10, "driverId"]) & set(g.loc[rank <= 10, "driverId"])) / 10,
            "top1": float(((a == 1) & (rank == 1)).any()),
        })
    return pd.DataFrame(rows)


def _fit_once(features, categorical, train, val, test, cfg: Cfg, seed: int | None):
    num = [f for f in features if f not in categorical]
    lgb_feats = features if cfg.use_cat else num
    cats = [c for c in categorical if c in lgb_feats]

    def rows(d):
        d = d if cfg.train_on_dnf else d[d["dnf"] == 0]
        # той самий порядок, що в app.ml.train.fit_bundle - від нього
        # залежить випадкова підвибірка рядків XGBoost
        return d.sort_values(["raceId"]).copy()

    def xmat(d):
        X = d[num].copy()
        if cfg.use_cat:
            for c in categorical:
                X[c] = d[c].cat.codes
        return X

    def weights(d):
        if cfg.recency_halflife is None:
            return None
        return (0.5 ** ((d["year"].max() - d["year"]) / cfg.recency_halflife)).to_numpy()

    tr, va = rows(train), rows(val)
    for d in (tr, va):
        d["rel"] = (21 - d["positionOrder"]).clip(lower=0, upper=config.MAX_REL).astype(int)

    lp = dict(n_estimators=1500, max_depth=6, learning_rate=0.03, subsample=0.85,
              colsample_bytree=0.8, min_child_samples=20, reg_alpha=0.1, reg_lambda=1.0,
              random_state=42, n_jobs=-1, verbose=-1)
    lp.update(cfg.lgb_params)
    if seed is not None:
        lp.update(random_state=seed, subsample_freq=1)
    ranker = lgb.LGBMRanker(objective="lambdarank", label_gain=_label_gain(cfg.gain), **lp)
    callbacks = ([] if cfg.rk_early_stopping is None
                 else [lgb.early_stopping(cfg.rk_early_stopping, verbose=False)])
    ranker.fit(tr[lgb_feats], tr["rel"], group=tr.groupby("raceId").size().values,
               sample_weight=weights(tr),
               eval_set=[(va[lgb_feats], va["rel"])], eval_group=[va.groupby("raceId").size().values],
               eval_at=list(cfg.rk_eval_at), categorical_feature=cats or "auto", callbacks=callbacks)

    reg = None
    if cfg.use_xgb:
        xp = dict(n_estimators=1500, max_depth=6, learning_rate=0.03, subsample=0.85,
                  colsample_bytree=0.8, min_child_weight=10, reg_alpha=0.1, reg_lambda=1.0,
                  random_state=42, n_jobs=-1, verbosity=0, eval_metric="mae", early_stopping_rounds=80)
        xp.update(cfg.xgb_params)
        if seed is not None:
            xp.update(random_state=seed)
        reg = xgb.XGBRegressor(**xp)
        reg.fit(xmat(tr), tr["positionOrder"], sample_weight=weights(tr),
                eval_set=[(xmat(va), va["positionOrder"])], verbose=False)

    def combine(d, alpha):
        out = d[["raceId", "driverId", "year", "positionOrder", "dnf"]].copy()
        out["score"] = ranker.predict(d[lgb_feats])
        out["pseudo"] = out.groupby("raceId")["score"].rank(ascending=False, method="first")
        if reg is None:
            out["expected"] = out["pseudo"]
            return out
        xpos = reg.predict(xmat(d))
        if cfg.blend == "rank":
            xpos = pd.Series(xpos, index=out.index).groupby(out["raceId"]).rank(method="first")
        out["expected"] = alpha * out["pseudo"] + (1 - alpha) * xpos
        return out

    best, best_alpha = None, 1.0
    for a in (ALPHA_GRID if reg is not None else [1.0]):
        p = combine(val, a)
        if cfg.alpha_by == "mae":
            s = mean_absolute_error(p["positionOrder"], p["expected"])
        else:
            m = per_race(p, "expected")
            s = m["mae"].mean() if cfg.alpha_by == "rankmae" else -m["spearman"].mean()
        if best is None or s < best:
            best, best_alpha = s, a
    return combine(test, best_alpha), best_alpha


def fit_predict(features, categorical, train, val, test, cfg: Cfg):
    if not cfg.seeds:
        return _fit_once(features, categorical, train, val, test, cfg, None)
    preds, alphas = [], []
    for s in cfg.seeds:
        p, a = _fit_once(features, categorical, train, val, test, cfg, s)
        preds.append(p["expected"].to_numpy())
        alphas.append(a)
    p["expected"] = np.mean(preds, axis=0)
    return p, float(np.mean(alphas))


def prepare(dataset: Dataset, cfg: Cfg) -> tuple[pd.DataFrame, list[str]]:
    dm = dataset.df_model.copy()
    features = [f for f in dataset.features
                if f not in cfg.drop_features and not (cfg.drop_prefixes and f.startswith(cfg.drop_prefixes))]
    for fn in cfg.feature_fns:
        features += fn(dm, dataset)
    return dm, features


def run_variant(dataset: Dataset, cfg: Cfg, years: list[int], log: Callable = print) -> pd.DataFrame:
    """Walk-forward: для кожного сезону Y train <= Y-2, val = Y-1, test = Y.
    -> метрики на гонку (+ mae_expected і обрана alpha)."""
    dm, features = prepare(dataset, cfg)
    parts = []
    for year in years:
        train = dm[(dm["year"] <= year - 2) & (dm["year"] >= cfg.min_train_year)]
        val, test = dm[dm["year"] == year - 1], dm[dm["year"] == year]
        if train.empty or val.empty or test.empty:
            continue
        if cfg.mask_quali_in_eval:
            val, test = mask_quali(val), mask_quali(test)
        pred, alpha = fit_predict(features, list(dataset.categorical), train, val, test, cfg)
        m = per_race(pred, "expected")
        err = (pred["positionOrder"] - pred["expected"]).abs().groupby(pred["raceId"]).mean()
        m["mae_expected"] = m["raceId"].map(err).to_numpy()
        m["alpha"] = alpha
        parts.append(m)
    return pd.concat(parts, ignore_index=True)


# Прості правила "фініш = порядок за колонкою" (NaN - у хвіст поля).
BASELINES = {
    "base_quali": ("quali_position", "Фініш = позиція в кваліфікації"),
    "base_grid": ("grid", "Фініш = стартова позиція (0 = піт-лейн - у хвіст)"),
    "base_champ": ("champ_position", "Порядок у чемпіонаті перед етапом"),
    "base_driver_form": ("driver_avg_pos_5", "Середній фініш пілота за 5 етапів"),
    "base_team_form": ("con_avg_pos_5", "Середній фініш команди за 5 етапів"),
}


def run_baseline(dataset: Dataset, name: str, years: list[int]) -> pd.DataFrame:
    col = BASELINES[name][0]
    t = dataset.df_model[dataset.df_model["year"].isin(years)].copy()
    score = t[col].where(t[col] > 0) if col == "grid" else t[col]
    t["_score"] = score.fillna(99)
    m = per_race(t, "_score")
    m["mae_expected"] = m["mae"]
    m["alpha"] = np.nan
    return m


# ---------------------------------------------------------------------------
# Порівняння
# ---------------------------------------------------------------------------

def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 4000, seed: int = 0) -> dict:
    """Різниця a - b по тих самих гонках: {metric: (diff, ci_low, ci_high, significant)}."""
    m = a.merge(b, on="raceId", suffixes=("_a", "_b"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(m), size=(n_boot, len(m)))
    out = {}
    for k in METRICS:
        d = (m[f"{k}_a"] - m[f"{k}_b"]).to_numpy(dtype=float)
        boot = np.nanmean(d[idx], axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[k] = (float(np.nanmean(d)), float(lo), float(hi), bool(lo > 0 or hi < 0))
    return out


def with_overrides(cfg: Cfg, **kw) -> Cfg:
    return dataclasses.replace(cfg, **kw)
