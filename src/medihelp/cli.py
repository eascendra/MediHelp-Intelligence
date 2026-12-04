"""Medihelp command line interface.

Examples (PowerShell, from the project root):
    medihelp generate --config configs/demo.yaml
    medihelp validate --data-dir data
    medihelp train --data-dir data
    medihelp simulate --data-dir data
    medihelp scenario --name demanda_mas_20 --set temporal.season_intensity=1.5 --demand-factor 1.2
    medihelp reports
    medihelp app
    medihelp all
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .config import PROJECT_ROOT, load_config, parse_value, resolve_output_dir

DOCS = PROJECT_ROOT / "docs"
REPORTS = PROJECT_ROOT / "reports"
MODELS = PROJECT_ROOT / "models"


def _overrides(pairs) -> dict:
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        out[k.strip()] = parse_value(v)
    return out


def _dir_size_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def cmd_generate(args) -> dict:
    from .synth.engine import generate
    ov = _overrides(args.set)
    if args.output_dir:
        ov["project.output_dir"] = args.output_dir
    cfg = load_config(args.config, ov)
    out = resolve_output_dir(cfg)
    if out.exists() and not args.keep:
        for sub in ("raw", "observed", "ground_truth", "consolidated", "longitudinal", "metadata"):
            shutil.rmtree(out / sub, ignore_errors=True)
    print(f"Generando '{cfg['project']['name']}' -> {out}  (pacientes={cfg['scale']['n_patients']:,}, "
          f"atenciones={cfg['scale']['n_admissions']:,}, lote={cfg['scale']['batch_size']:,})", flush=True)
    t0 = time.time()
    meta = generate(cfg, out, verbose=True)
    secs = time.time() - t0
    print(f"Listo en {secs:.1f} s: {meta['rows']['patients']:,} pacientes, {meta['rows']['admissions']:,} atenciones, "
          f"{meta['rows']['vitals']:,} signos vitales, {meta['rows']['stay_snapshots']:,} fotografías.")
    bench_p = REPORTS / "scale_benchmarks.json"
    REPORTS.mkdir(exist_ok=True)
    bench = json.loads(bench_p.read_text(encoding="utf-8")) if bench_p.exists() else {}
    bench[Path(args.config).stem] = {"admissions": meta["rows"]["admissions"], "patients": meta["rows"]["patients"],
                                     "seconds": secs, "disk_mb": _dir_size_mb(out), "output_dir": str(out)}
    bench_p.write_text(json.dumps(bench, indent=2), encoding="utf-8")
    return meta


def cmd_validate(args) -> int:
    from .validation import run_validation, write_validation_report
    data = Path(args.data_dir)
    res = run_validation(data)
    out_md = Path(args.report) if args.report else DOCS / "validation_report.md"
    payload = write_validation_report(res, data, out_md, REPORTS / "validation_results.json")
    for r in res:
        if not r.passed:
            print(f"  FALLA [{r.category}] {r.name}: {r.detail}")
    print(f"Validación: {payload['passed']}/{payload['total']} verificaciones OK -> {out_md}")
    return 0 if payload["passed"] == payload["total"] else 1


def cmd_train(args) -> dict:
    from .ml.train import train_all
    from .reports import write_model_report
    models = Path(args.models_dir)
    if models.exists() and not args.keep_registry:
        shutil.rmtree(models)
    res = train_all(args.data_dir, models, REPORTS, verbose=True, fast=args.fast)
    write_model_report(REPORTS, DOCS / "model_evaluation_report.md")
    print(f"Entrenamiento terminado en {res['total_seconds']} s -> {DOCS / 'model_evaluation_report.md'}")
    return res


def cmd_simulate(args) -> dict:
    from .ml.retraining import simulate_continuous_learning
    from .reports import write_model_report
    out = REPORTS / "continuous_learning"
    s = simulate_continuous_learning(args.data_dir, out, task=args.task, initial_periods=args.initial_periods)
    for row in s["timeline"]:
        print(f"  {row['period']}: n={row['n_live']} AUC_vivo={row.get('live_roc_auc')} PSI_max={row.get('drift_max_psi')} "
              f"reentrena={row['retrain_triggered']} promovido={row.get('promoted')}")
    if (REPORTS / "model_metrics.json").exists():
        write_model_report(REPORTS, DOCS / "model_evaluation_report.md")
    print(f"Simulación de aprendizaje continuo -> {out}")
    return s


def cmd_scenario(args) -> dict:
    """What-if operational scenario: re-runs the simulator with modified parameters and compares KPIs."""
    import pandas as pd
    from .synth.engine import generate
    ov = _overrides(args.set)
    base_cfg = load_config(args.config)
    if args.demand_factor != 1.0:
        ov["scale.n_admissions"] = int(base_cfg["scale"]["n_admissions"] * args.demand_factor)
        ov["scale.n_patients"] = int(base_cfg["scale"]["n_patients"] * args.demand_factor)
    if args.cleaning_factor != 1.0:
        cm = dict(base_cfg["operations"]["cleaning_minutes_median"])
        ov["operations.cleaning_minutes_median"] = {k: v * args.cleaning_factor for k, v in cm.items()}
    out = PROJECT_ROOT / "data_scenarios" / args.name
    ov["project.output_dir"] = str(out)
    ov["scale.write_parquet"] = False
    cfg = load_config(args.config, ov)
    generate(cfg, out, verbose=False)
    base_dir = resolve_output_dir(base_cfg)

    def kpis(d):
        occ = pd.read_csv(Path(d) / "raw" / "bed_occupancy.csv")
        a = pd.read_csv(Path(d) / "raw" / "admissions.csv")
        h = a[a["was_hospitalized"]]
        inp = occ[occ["unit"] != "Observación"]
        return {"admissions": int(len(a)), "mean_inpatient_occupancy": float(inp["beds_occupied"].sum() / inp["beds_total"].sum()),
                "max_patients_waiting": int(occ.groupby("snapshot_time")["patients_waiting"].sum().max()),
                "wait_for_bed_median_h": float(h["wait_for_bed_hours"].median()),
                "wait_for_bed_p90_h": float(h["wait_for_bed_hours"].quantile(0.9)),
                "los_median_h": float(h["los_hours"].median()),
                "overflow_share": float(pd.read_csv(Path(d) / "raw" / "hospital_stays.csv")["is_overflow"].mean())}

    res = {"scenario": args.name, "overrides": {k: str(v) for k, v in ov.items()}, "baseline": kpis(base_dir), "scenario_kpis": kpis(out)}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"scenario_{args.name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def cmd_audit(args) -> dict:
    """Auditoría e experimentación independiente (no promueve modelos ni altera métricas originales)."""
    from .ml.audit import run_audit
    out = run_audit(args.data_dir, REPORTS, verbose=True, n_iter=args.n_iter,
                    tasks=args.tasks.split(",") if args.tasks else None)
    print(f"Auditoría -> {out['output_dir']}  (promotions={out['models_promoted']})")
    return out


def cmd_reports(args) -> None:
    from .reports import write_data_dictionary, write_generation_report, write_model_report
    DOCS.mkdir(exist_ok=True)
    write_data_dictionary(DOCS / "data_dictionary.md")
    bench_p = REPORTS / "scale_benchmarks.json"
    bench = json.loads(bench_p.read_text(encoding="utf-8")) if bench_p.exists() else None
    write_generation_report(args.data_dir, DOCS / "generation_report.md", bench)
    if (REPORTS / "model_metrics.json").exists():
        write_model_report(REPORTS, DOCS / "model_evaluation_report.md")
    print(f"Reportes escritos en {DOCS}")


def cmd_app(args) -> int:
    app = PROJECT_ROOT / "app" / "streamlit_app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(args.port), "--server.address", args.address]
    if args.headless:
        cmd += ["--server.headless", "true"]
    print("Ejecutando:", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(PROJECT_ROOT))


def cmd_all(args) -> None:
    ns = argparse.Namespace
    cmd_generate(ns(config=args.config, output_dir=None, set=[], keep=False))
    data = str(resolve_output_dir(load_config(args.config)))
    cmd_validate(ns(data_dir=data, report=None))
    cmd_train(ns(data_dir=data, models_dir=str(MODELS), fast=args.fast, keep_registry=False))
    cmd_simulate(ns(data_dir=data, task="hospitalization_required", initial_periods=2))
    cmd_reports(ns(data_dir=data))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="medihelp", description="Medihelp: datos sintéticos + prototipo de IA hospitalaria")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="Generar dataset sintético desde YAML")
    g.add_argument("--config", default="configs/demo.yaml")
    g.add_argument("--output-dir", default=None)
    g.add_argument("--set", nargs="*", help="Sobrescrituras clave=valor, p. ej. scale.n_admissions=2000")
    g.add_argument("--keep", action="store_true", help="No borrar el directorio de salida previo")
    v = sub.add_parser("validate", help="Validar dataset y escribir docs/validation_report.md")
    v.add_argument("--data-dir", default="data")
    v.add_argument("--report", default=None)
    t = sub.add_parser("train", help="Entrenar y evaluar los 10 objetivos")
    t.add_argument("--data-dir", default="data")
    t.add_argument("--models-dir", default=str(MODELS))
    t.add_argument("--fast", action="store_true", help="Menos candidatos, sin ensambles ni importancias")
    t.add_argument("--keep-registry", action="store_true")
    s = sub.add_parser("simulate", help="Simulación de aprendizaje continuo (deriva + reentrenamiento)")
    s.add_argument("--data-dir", default="data")
    s.add_argument("--task", default="hospitalization_required")
    s.add_argument("--initial-periods", type=int, default=2)
    sc = sub.add_parser("scenario", help="Escenario operativo hipotético (what-if)")
    sc.add_argument("--name", required=True)
    sc.add_argument("--config", default="configs/demo.yaml")
    sc.add_argument("--demand-factor", type=float, default=1.0)
    sc.add_argument("--cleaning-factor", type=float, default=1.0)
    sc.add_argument("--set", nargs="*")
    r = sub.add_parser("reports", help="Regenerar diccionario y reportes")
    r.add_argument("--data-dir", default="data")
    au = sub.add_parser("audit", help="Auditoría/optimización de modelos (versión experimental independiente)")
    au.add_argument("--data-dir", default="data")
    au.add_argument("--n-iter", type=int, default=8, help="Iteraciones RandomizedSearchCV por algoritmo")
    au.add_argument("--tasks", default=None, help="Lista separada por comas; default=todas salvo series")
    a = sub.add_parser("app", help="Iniciar la interfaz Streamlit")
    a.add_argument("--port", type=int, default=8501)
    a.add_argument("--address", default="localhost")
    a.add_argument("--headless", action="store_true")
    al = sub.add_parser("all", help="generate + validate + train + simulate + reports")
    al.add_argument("--config", default="configs/demo.yaml")
    al.add_argument("--fast", action="store_true")
    args = p.parse_args(argv)
    fn = {"generate": cmd_generate, "validate": cmd_validate, "train": cmd_train, "simulate": cmd_simulate,
          "scenario": cmd_scenario, "reports": cmd_reports, "audit": cmd_audit, "app": cmd_app,
          "all": cmd_all}[args.cmd]
    out = fn(args)
    return out if isinstance(out, int) else 0


if __name__ == "__main__":
    sys.exit(main())
