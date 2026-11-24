"""
Експерименти з моделлю прогнозу (app/ml/experiments.py): усі варіанти,
перевірені під час роботи над моделлю, з результатами walk-forward і
парним bootstrap проти поточної моделі та baseline.

    python scripts/experiments.py                     # усе (~15 хв), 2014-2026
    python scripts/experiments.py --only nocat,gain_exp
    python scripts/experiments.py --list              # перелік варіантів
    python scripts/experiments.py --summary-only      # лише перезібрати таблицю

Результати - у reports/experiments/:
  <variant>.csv  - метрики на кожну гонку;
  summary.csv    - середні + різниця з поточною моделлю й baseline, 95% CI;
  summary.md     - та сама таблиця для читання (і для диплома).
Уже пораховані варіанти не перераховуються без --force.
"""
import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from app.ml.dataset import get_dataset  # noqa: E402
from app.ml.experiments import (BASELINES, METRICS, Cfg, add_race_pace_features,  # noqa: E402
                                add_relative_features, paired_bootstrap, run_baseline, run_variant)
from app.ml.train import QUALI_FEATURES  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", "experiments")

SHALLOW_L = dict(max_depth=4, num_leaves=15, min_child_samples=50, learning_rate=0.02,
                 colsample_bytree=0.6, reg_lambda=5.0)
SHALLOW_X = dict(max_depth=4, min_child_weight=30, learning_rate=0.02, colsample_bytree=0.6, reg_lambda=5.0)
SEEDS = (1, 2, 3, 4, 5)

A, F, R, ABL, PRE = "алгоритм", "фічі", "регуляризація", "абляція", "до кваліфікації"
PRE_REF = dict(group=PRE, reference="pre_current", baseline="base_champ")

VARIANTS = {
    "v0_current": Cfg("Поточна модель (як app.ml.train.fit_bundle)", "поточна"),
    # --- алгоритм ---
    "nocat": Cfg("Без категоріальних ID пілота/команди/траси", A, use_cat=False),
    "alpha_rho": Cfg("Вага ранкера alpha - за Spearman на val, а не MAE", A, alpha_by="spearman"),
    "alpha_rankmae": Cfg("Вага ранкера alpha - за MAE місця на val", A, alpha_by="rankmae"),
    "gain_exp": Cfg("LambdaRank: експоненційне підсилення верхніх місць", A, gain="exp"),
    "gain_pow": Cfg("LambdaRank: степеневе підсилення (i^1.5)", A, gain="pow"),
    "train_on_dnf": Cfg("Ранкер і XGBoost вчаться й на гонках зі сходом", A, train_on_dnf=True),
    "from2006": Cfg("Навчання лише з 2006 року", A, min_train_year=2006),
    "recency4": Cfg("Вага сезону спадає вдвічі кожні 4 роки", A, recency_halflife=4.0),
    "blend_rank": Cfg("Ансамбль рангів замість ранг + позиція XGB", A, blend="rank"),
    "ranker_only": Cfg("Лише LambdaRank, без XGBoost", A, use_xgb=False),
    "rk_es10": Cfg("Early stopping ранкера лише за NDCG@10", A, rk_eval_at=(10,)),
    "rk_es5": Cfg("Early stopping ранкера лише за NDCG@5", A, rk_eval_at=(5,)),
    "rk_fixed300": Cfg("Ранкер: 300 дерев без early stopping", A,
                       lgb_params={"n_estimators": 300}, rk_early_stopping=None),
    "rk_fixed500": Cfg("Ранкер: 500 дерев без early stopping", A,
                       lgb_params={"n_estimators": 500}, rk_early_stopping=None),
    # --- нові фічі ---
    "relative": Cfg("Фічі відносно поля гонки (процентиль, відхилення від середнього)", F,
                    feature_fns=(add_relative_features,)),
    "race_pace": Cfg("Гоночний темп за попередні гонки (пілот, команда, гонка - кваліфікація)", F,
                     feature_fns=(add_race_pace_features,)),
    "race_pace_nocat": Cfg("Гоночний темп, без категоріальних ID", F, use_cat=False,
                           feature_fns=(add_race_pace_features,)),
    # --- регуляризація / бегінг ---
    "shallow": Cfg("Неглибокі дерева (глибина 4), сильніша регуляризація", R,
                   lgb_params=SHALLOW_L, xgb_params=SHALLOW_X),
    "shallow_nocat": Cfg("Неглибокі дерева, без категоріальних ID", R, use_cat=False,
                         lgb_params=SHALLOW_L, xgb_params=SHALLOW_X),
    "depth3": Cfg("Дерева глибини 3", R,
                  lgb_params=dict(max_depth=3, num_leaves=7, min_child_samples=80, learning_rate=0.02,
                                  colsample_bytree=0.5),
                  xgb_params=dict(max_depth=3, min_child_weight=50, learning_rate=0.02, colsample_bytree=0.5)),
    "bag5": Cfg("Бегінг: середнє 5 моделей з різними seed", R, seeds=SEEDS),
    "bag5_shallow_nocat": Cfg("Бегінг 5 неглибоких моделей без категоріальних ID", R, use_cat=False,
                              lgb_params=SHALLOW_L, xgb_params=SHALLOW_X, seeds=SEEDS),
    # --- абляція: модель без групи фіч ---
    "abl_quali_detail": Cfg("Без деталей кваліфікації (час, відставання в с, Q1-Q3)", ABL,
                            drop_prefixes=("q1_q2", "q2_q3", "best_quali_sec", "delta_to_pole_sec")),
    "abl_teammate": Cfg("Без порівняння з напарником", ABL, drop_prefixes=("teammate_",)),
    "abl_track": Cfg("Без фіч траси", ABL, drop_prefixes=("track_", "circuit_")),
    "abl_weekend": Cfg("Без практик і погоди вікенду (FastF1)", ABL, drop_prefixes=("pr_", "wx_")),
    "abl_early": Cfg("Без темпу на ранніх колах попередніх гонок", ABL, drop_prefixes=("early_pace",)),
    "abl_misc": Cfg("Без дощу, відігрування, віку, раунду, новачка, нової команди", ABL,
                    drop_prefixes=("wet_skill", "comeback", "driver_age", "round", "is_rookie", "new_team")),
    # --- режим до кваліфікації ---
    "pre_current": Cfg("До кваліфікації: основна модель на порожніх фічах кваліфікації (як було)",
                       mask_quali_in_eval=True, **{**PRE_REF, "reference": "pre_current"}),
    "pre_dedicated": Cfg("До кваліфікації: окрема модель без фіч кваліфікації (продакшен)",
                         drop_features=QUALI_FEATURES, **PRE_REF),
}

BASELINE_GROUP = "baseline"


def _path(name):
    return os.path.join(OUT, f"{name}.csv")


def _years(value):
    start, _, end = value.partition("-")
    return list(range(int(start), int(end or start) + 1))


def summarize(names, n_boot):
    res = {n: pd.read_csv(_path(n)) for n in names if os.path.exists(_path(n))}
    rows = []
    for n, r in res.items():
        cfg = VARIANTS.get(n)
        row = {"variant": n,
               "group": cfg.group if cfg else BASELINE_GROUP,
               "description": cfg.description if cfg else BASELINES[n][1],
               "races": len(r),
               **{k: r[k].mean() for k in METRICS},
               "mae_expected": r["mae_expected"].mean()}
        for label, other in (("ref", cfg.reference if cfg else None), ("base", cfg.baseline if cfg else None)):
            if other and other != n and other in res:
                row[f"vs_{label}"] = other
                for k, (d, lo, hi, sig) in paired_bootstrap(r, res[other], n_boot).items():
                    row[f"{k}_diff_{label}"] = d
                    row[f"{k}_ci_{label}"] = f"[{lo:+.4f}, {hi:+.4f}]"
                    row[f"{k}_sig_{label}"] = sig
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, "summary.csv"), index=False)

    def cell(r, k, label):
        d = r.get(f"{k}_diff_{label}")
        if pd.isna(d):
            return ""
        return f"{d:+.3f}{'*' if r.get(f'{k}_sig_{label}') else ''}"

    lines = ["# Експерименти з моделлю прогнозу", "",
             "Walk-forward по сезонах (train <= Y-2, val = Y-1, test = Y), метрики на гонку по прогнозованому "
             "місцю; різниця з поточною моделлю свого режиму (Δ) і з baseline (Δb), * - 95% bootstrap CI "
             "не містить 0. MAE - менше краще, решта - більше краще.", "",
             "| Група | Варіант | Опис | MAE | ρ | Подіум | Топ-10 | P1 | ΔMAE | Δρ | ΔПодіум | ΔТоп-10 | ΔP1 "
             "| ΔbMAE | Δbρ | ΔbПодіум | ΔbТоп-10 | ΔbP1 |",
             "|" + "---|" * 18]
    order = {g: i for i, g in enumerate(["поточна", A, F, R, ABL, PRE, BASELINE_GROUP])}
    for _, r in table.sort_values(["group", "variant"], key=lambda s: s.map(order) if s.name == "group" else s).iterrows():
        lines.append("| " + " | ".join([
            r["group"], f"`{r['variant']}`", r["description"],
            f"{r['mae']:.3f}", f"{r['spearman']:.3f}", f"{r['podium']:.3f}", f"{r['top10']:.3f}", f"{r['top1']:.3f}",
            *[cell(r, k, "ref") for k in METRICS], *[cell(r, k, "base") for k in METRICS]]) + " |")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--years", type=_years, default=_years("2014-2026"))
    p.add_argument("--only", default=None, help="варіанти через кому")
    p.add_argument("--force", action="store_true", help="перерахувати вже пораховані")
    p.add_argument("--boot", type=int, default=4000)
    p.add_argument("--list", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()

    if args.list:
        for n, c in VARIANTS.items():
            print(f"{n:22s} [{c.group}] {c.description}")
        for n, (_, d) in BASELINES.items():
            print(f"{n:22s} [{BASELINE_GROUP}] {d}")
        return

    os.makedirs(OUT, exist_ok=True)
    names = args.only.split(",") if args.only else list(VARIANTS) + list(BASELINES)
    if not args.summary_only:
        dataset = get_dataset()
        for n in names:
            if os.path.exists(_path(n)) and not args.force:
                continue
            t0 = time.time()
            r = (run_baseline(dataset, n, args.years) if n in BASELINES
                 else run_variant(dataset, VARIANTS[n], args.years))
            r.to_csv(_path(n), index=False)
            print(f"{n:22s} {time.time() - t0:5.0f} с  MAE {r['mae'].mean():.3f}  ρ {r['spearman'].mean():.4f}  "
                  f"подіум {r['podium'].mean():.3f}  топ-10 {r['top10'].mean():.3f}  P1 {r['top1'].mean():.3f}",
                  flush=True)

    summarize(list(VARIANTS) + list(BASELINES), args.boot)
    print(f"\nТаблиця: {os.path.join(OUT, 'summary.md')}")


if __name__ == "__main__":
    main()
