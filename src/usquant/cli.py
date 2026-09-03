"""Command line entry points.

Every command here is a path to something the system can actually do. That is
worth stating because for a while it was not true in the other direction: the
data mirror, the factor study and the backtest in `docs/RESEARCH_LOG.md` were
all produced by scripts that were never committed, so the repository carried
conclusions it could not regenerate. These commands are the fix.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from usquant import config as cfg


def _load_env() -> None:
    """Read `.env`, which is where `.env.example` tells the user to put things.

    Without this `SEC_USER_AGENT` is only ever read from the real environment,
    so following the documented instructions has no effect and every SEC
    request goes out under the placeholder agent -- which the SEC throttles.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - declared dependency
        return
    load_dotenv()


# ─── Configuration ────────────────────────────────────────────────────────────


def cmd_config(_: argparse.Namespace) -> int:
    """Load and print the configuration. Fails loudly if it is inconsistent."""
    loaded = cfg.load()
    strategy, universe = loaded.strategy, loaded.universe

    print("Strategy")
    print(
        f"  rebalance          {strategy.rebalance.frequency}, "
        f"executed T+{strategy.rebalance.execution_lag_days}"
    )
    print(f"  holdings           {strategy.portfolio.n_holdings}")
    print(f"  max weight/name    {strategy.risk.max_weight_per_name:.1%}")
    print(f"  max weight/sector  {strategy.risk.max_weight_per_sector:.1%}")
    print(f"  train / purge      {strategy.model.train_months}m / {strategy.model.purge_months}m")
    print(
        f"  label              {strategy.labels.horizon_months}m excess vs "
        f"{strategy.labels.baseline}"
    )
    print(f"  benchmarks         {', '.join(strategy.reporting.benchmarks)}")
    print("Universe")
    print(f"  exchanges          {', '.join(universe.exchanges)}")
    print(f"  min price          ${universe.min_price:,.2f} (raw close)")
    print(f"  min market cap     ${universe.min_market_cap:,.0f}")
    print(
        f"  min dollar volume  ${universe.min_dollar_volume:,.0f} "
        f"({universe.dollar_volume_window_days}d median)"
    )
    return 0


# ─── The quality gate, in one place ───────────────────────────────────────────


def _run_quality_gate(store, keys: list[str]) -> bool:
    """Check the stored tables. Returns True if everything passed.

    Shared by `check` and `sync` rather than written twice. Two copies of a
    gate is how the previous project ended up with three different strategies:
    they do not stay identical, and the one that matters is whichever ran last.
    """
    from usquant.data import quality, schema

    reports = []
    if "prices" in keys and store.exists(schema.PRICES):
        reports.append(
            quality.check_prices(
                store.read(schema.PRICES),
                actions=store.read(schema.ACTIONS) if store.exists(schema.ACTIONS) else None,
            )
        )
    if "fundamentals" in keys and store.exists(schema.FUNDAMENTALS):
        reports.append(quality.check_fundamentals(store.read(schema.FUNDAMENTALS)))
    if "listings" in keys and store.exists(schema.LISTINGS):
        reports.append(quality.check_listings(store.read(schema.LISTINGS)))

    ok = True
    for report in reports:
        print(report.summary())
        ok = ok and report.ok
    return ok


def cmd_check(args: argparse.Namespace) -> int:
    """Run the quality gate over the stored tables."""
    from usquant.data import schema
    from usquant.data.store import Store

    store = Store(cfg.load().paths.raw)
    keys = args.tables or list(schema.ALL_TABLES)

    print("running quality gate ...")
    if not _run_quality_gate(store, keys):
        print("\nquality gate FAILED; downstream steps must not run", file=sys.stderr)
        return 1
    return 0


# ─── Sync ─────────────────────────────────────────────────────────────────────


def cmd_sync(args: argparse.Namespace) -> int:
    """Mirror the source tables locally, then run the quality gate."""
    from usquant.data import sync as sync_mod
    from usquant.data.source import SourceError
    from usquant.data.store import Store

    loaded = cfg.load()
    store = Store(loaded.paths.raw)
    keys = args.tables or list(sync_mod.TABLE_ORDER)

    try:
        sources = sync_mod.default_sources(store, loaded, start=args.start, end=args.end)
        outcome = sync_mod.run(store, keys, sources, full=args.full)
    except SourceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print("synced")
    print(outcome.summary())

    if outcome.unavailable:
        path = loaded.paths.artifacts / "sync" / "unavailable.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(sorted(set(outcome.unavailable))) + "\n")
        print(f"  written to {path}")

    print("\nrunning quality gate ...")
    if not _run_quality_gate(store, keys):
        print("\nquality gate FAILED; downstream steps must not run", file=sys.stderr)
        return 1
    return 0


# ─── Research ─────────────────────────────────────────────────────────────────


def _panel(loaded, start: str, end: str):
    """Factors and labels over the requested window, with the universe applied."""
    from usquant import pipeline
    from usquant.data.store import Store

    store = Store(loaded.paths.raw)
    panels = pipeline.load(store, start, end)
    members = pipeline.investable(panels, loaded)
    X, y = pipeline.features_and_labels(panels, loaded, members)
    return panels, members, X, y


def cmd_research(args: argparse.Namespace) -> int:
    """Measure every factor, and test whether the measurement survives a split."""
    from usquant import pipeline
    from usquant.data import coverage as coverage_mod
    from usquant.research import ic as ic_mod

    loaded = cfg.load()
    print(f"loading panel {args.start} to {args.end} ...")
    panels, _, X, y = _panel(loaded, args.start, args.end)

    if args.factors:
        missing = sorted(set(args.factors) - set(X.columns))
        if missing:
            print(f"error: unknown factors {missing}", file=sys.stderr)
            return 2
        X = X[list(args.factors)]

    # The survivorship caveat qualifies every number below it, so it goes first.
    cover = pipeline.coverage_for(panels, loaded)
    print()
    print(coverage_mod.summarise(cover))

    # Then the controls, because nothing after them means anything if they fail.
    print()
    control = ic_mod.controls(X, y)
    print(control.summary())
    control.check()

    table = ic_mod.ic_table(X, y)
    print()
    print(f"Full-sample IC, {len(table)} factors")
    print(ic_mod.format_ic_table(table))

    split = ic_mod.split_half(X, y)
    print()
    print(split.summary())

    out = loaded.paths.artifacts / "research"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "ic_full_sample.csv", index=False)
    split.factors.to_csv(out / "ic_split_half.csv", index=False)
    cover.to_csv(out / "coverage.csv", index=False)
    print(f"\nwritten to {out}")
    return 0


# ─── Noise floor ──────────────────────────────────────────────────────────────


def cmd_noise(args: argparse.Namespace) -> int:
    """Measure how much the backtest moves when nothing real changes."""
    from usquant.model import splits
    from usquant.research import noise as noise_mod

    loaded = cfg.load()
    print(f"loading panel {args.start} to {args.end} ...")
    panels, members, X, y = _panel(loaded, args.start, args.end)
    folds = splits.from_config(panels.dates, loaded.strategy)
    print(f"{len(X.columns)} factors, {len(folds)} folds\n")

    shared = {"panels": panels, "members": members, "initial_capital": args.capital}

    def composite_stats(features, label):
        """The no-fitting rung: same fold-selected factors, averaged."""
        equity = noise_mod.backtest_scores(
            noise_mod.equal_weight_scores(features, y, folds, loaded),
            panels=panels,
            members=members,
            config=loaded,
            initial_capital=args.capital,
        )
        return None if equity is None else noise_mod.RunStats.of(label, equity)

    reference = noise_mod.replicate(
        X, y, folds, loaded, label="ridge (unperturbed)", kind="ridge", **shared
    )
    if reference is None:
        print("error: the reference run produced no predictions", file=sys.stderr)
        return 1
    baseline = composite_stats(X, "composite (unperturbed)")

    print(f"reference   CAGR {reference.cagr:6.1%}  Sharpe {reference.sharpe:5.2f}")
    if baseline is not None:
        print(f"composite   CAGR {baseline.cagr:6.1%}  Sharpe {baseline.sharpe:5.2f}")
    print()

    # Both methods see the same perturbation, so the comparison can be paired
    # and the shared component cancels.
    # Each replicate is written as it completes. These runs take long enough to
    # be interrupted, and a measurement that only exists once every replicate
    # has finished is a measurement that never survives one.
    destination = loaded.paths.artifacts / "research"
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / "noise_floor.csv"

    runs: list = []
    paired: list[float] = []
    rows: list[dict] = []
    for i in range(args.replicates):
        seed = args.seed + i
        perturbed = noise_mod.add_noise_factors(X, args.noise_factors, seed=seed)
        model = noise_mod.replicate(
            perturbed, y, folds, loaded, label=f"replicate {i}", kind="ridge", **shared
        )
        if model is None:
            continue
        runs.append(model)
        other = composite_stats(perturbed, f"composite {i}")

        row = {"seed": seed, **dataclasses.asdict(model)}
        line = f"  seed {seed}  ridge {model.cagr:6.1%}"
        if other is not None:
            difference = model.cagr - other.cagr
            paired.append(difference)
            row |= {"composite_cagr": other.cagr, "difference": difference}
            line += f"   composite {other.cagr:6.1%}   diff {difference:+.1%}"
        rows.append(row)
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        print(line)

    floor = noise_mod.NoiseFloor(runs)
    print()
    print(floor.summarise())

    if paired:
        print()
        print("Does fitting a model beat averaging the same factors?")
        print(
            noise_mod.PairedComparison(
                label_a="ridge", label_b="equal-weight composite", differences=paired
            ).summarise()
        )

    print(f"\nwritten to {csv_path}")
    return 0


# ─── Horizons ─────────────────────────────────────────────────────────────────


def cmd_horizons(args: argparse.Namespace) -> int:
    """Measure the factor library against several forward-return horizons."""
    from usquant import pipeline
    from usquant.research import horizons as horizons_mod

    loaded = cfg.load()
    print(f"loading panel {args.start} to {args.end} ...")
    panels, members, X, _ = _panel(loaded, args.start, args.end)

    print(f"{len(X.columns)} factors x {len(args.horizons)} horizons\n")
    summary, tables = horizons_mod.sweep(
        X,
        # The same prices the pipeline labels against. Passing the unmasked
        # panel changes what the sector baseline is computed over, and so
        # changes the label itself.
        pipeline.label_prices(panels, members),
        panels.dates,
        loaded.strategy.labels,
        args.horizons,
        sectors=panels.sectors,
    )

    # A broken panel makes every horizon look equally dead, which is the same
    # answer a real negative gives.
    bad = summary.loc[summary["oracle_ic"] < 0.99]
    if not bad.empty:
        print(
            f"error: the oracle control failed at horizon(s) "
            f"{list(bad['horizon_months'])}; nothing here is measurable",
            file=sys.stderr,
        )
        return 1

    print(horizons_mod.format_summary(summary))

    destination = loaded.paths.artifacts / "research"
    destination.mkdir(parents=True, exist_ok=True)
    summary.to_csv(destination / "horizons.csv", index=False)
    for horizon, table in tables.items():
        table.to_csv(destination / f"ic_horizon_{horizon}m.csv", index=False)
    print(f"\nwritten to {destination}")
    return 0


# ─── Backtest ─────────────────────────────────────────────────────────────────


def cmd_backtest(args: argparse.Namespace) -> int:
    """Run the walk-forward backtest and write everything it produced."""
    from usquant import pipeline
    from usquant.data.store import Store

    loaded = cfg.load()
    store = Store(loaded.paths.raw)

    print(f"running {args.start} to {args.end} ...")
    outcome = pipeline.run(
        store, loaded, start=args.start, end=args.end, initial_capital=args.capital
    )
    print()
    print(pipeline.report(outcome, loaded))

    stamp = pd.Timestamp.now().strftime("%Y%m%dT%H%M%S")
    out = loaded.paths.artifacts / "backtest" / stamp
    out.mkdir(parents=True, exist_ok=True)
    outcome["coverage"].to_parquet(out / "coverage.parquet", index=False)
    for kind, payload in outcome["results"].items():
        payload["weights"].to_parquet(out / f"weights_{kind}.parquet")
        payload["backtest"].equity.rename("equity").to_frame().to_parquet(
            out / f"equity_{kind}.parquet"
        )
        payload["model"].predictions.rename("prediction").to_frame().to_parquet(
            out / f"predictions_{kind}.parquet"
        )
    for name, curve in (outcome.get("benchmarks") or {}).items():
        curve.rename("equity").to_frame().to_parquet(out / f"equity_benchmark_{name}.parquet")
    print(f"\nwritten to {out}")
    return 0


def _latest_run(root: Path) -> Path | None:
    """The most recent backtest artifact directory, or None."""
    if not root.exists():
        return None
    runs = sorted(d for d in root.iterdir() if d.is_dir() and (d / "coverage.parquet").exists())
    return runs[-1] if runs else None


def _curve(path: Path) -> pd.Series:
    return pd.read_parquet(path).squeeze("columns")


def cmd_attribution(args: argparse.Namespace) -> int:
    """Split a stored backtest's return into market exposure and the rest.

    Reads what `usquant backtest` already wrote rather than re-running it, so
    the attribution can be re-derived from any past run without spending
    minutes on a walk-forward that produced the same curves.
    """
    from usquant.backtest import metrics
    from usquant.research import attribution

    loaded = cfg.load()
    root = loaded.paths.artifacts / "backtest"
    run = Path(args.run) if args.run else _latest_run(root)
    if run is None:
        print(f"no backtest artifacts under {root}; run `usquant backtest` first", file=sys.stderr)
        return 2
    if not run.exists():
        print(f"no such run: {run}", file=sys.stderr)
        return 2

    benchmark_files = sorted(run.glob("equity_benchmark_*.parquet"))
    if not benchmark_files:
        print(f"{run} has no benchmark curves; nothing to attribute against", file=sys.stderr)
        return 2
    wanted = args.benchmark or loaded.strategy.reporting.benchmarks[0]
    chosen = run / f"equity_benchmark_{wanted}.parquet"
    if not chosen.exists():
        available = ", ".join(f.stem.removeprefix("equity_benchmark_") for f in benchmark_files)
        print(f"no {wanted} curve in {run}; available: {available}", file=sys.stderr)
        return 2

    market = _curve(chosen)

    # The stored equity curve spans the whole panel, and everything before the
    # first rebalance is the book sitting in cash. Regressing across it would
    # pull beta and alpha toward zero by an amount that depends only on how
    # much history the backtest was asked to load. The weights file records
    # when trading actually began, so it is what defines the window.
    curves: dict[str, pd.Series] = {}
    starts: list[pd.Timestamp] = []
    for equity_path in sorted(run.glob("equity_*.parquet")):
        kind = equity_path.stem.removeprefix("equity_")
        if kind.startswith("benchmark_"):
            continue
        weights_path = run / f"weights_{kind}.parquet"
        if weights_path.exists():
            weights = pd.read_parquet(weights_path)
            if not weights.empty:
                starts.append(pd.Timestamp(weights.index.min()))
        curves[kind] = _curve(equity_path)

    if not curves:
        print(f"{run} has no strategy curves", file=sys.stderr)
        return 2
    if starts:
        first_trade = min(starts)
        curves = {k: v.loc[v.index >= first_trade] for k, v in curves.items()}
        market = market.loc[market.index >= first_trade]

    print(f"attributing {run.name} against {wanted}")
    print()
    try:
        results = attribution.attribute(curves, market, benchmark_name=wanted)
    except attribution.ControlError as exc:
        print(f"control failed: {exc}", file=sys.stderr)
        return 1

    print(attribution.format_table(results))
    print()
    print(f"{wanted} held at each model's own beta, for comparison")
    print(f"  {'curve':<16} {'CAGR':>8} {'vol':>8} {'Sharpe':>8} {'maxDD':>8}")
    market_stats = metrics.performance(market, float(market.iloc[0]))
    print(
        f"  {wanted:<16} {market_stats.cagr:>7.1%} {market_stats.volatility:>8.1%} "
        f"{market_stats.sharpe:>8.2f} {market_stats.max_drawdown:>8.1%}"
    )
    for result in results:
        curve = curves[result.name]
        stats = metrics.performance(curve, float(curve.iloc[0]))
        print(
            f"  {result.name:<16} {stats.cagr:>7.1%} {stats.volatility:>8.1%} "
            f"{stats.sharpe:>8.2f} {stats.max_drawdown:>8.1%}"
        )
        if pd.isna(result.beta):
            continue
        levered_curve = attribution.levered(market, result.beta)
        levered_stats = metrics.performance(levered_curve, float(levered_curve.iloc[0]))
        label = f"{wanted} x{result.beta:.2f}"
        print(
            f"  {label:<16} {levered_stats.cagr:>7.1%} {levered_stats.volatility:>8.1%} "
            f"{levered_stats.sharpe:>8.2f} {levered_stats.max_drawdown:>8.1%}"
        )
    print("  Borrowing costs are not charged on the levered rows, which favours them.")

    out = loaded.paths.artifacts / "research"
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([dataclasses.asdict(r) for r in results])
    frame.to_csv(out / "attribution.csv", index=False)
    print(f"\nwritten to {out / 'attribution.csv'}")
    return 0


# ─── Parser ───────────────────────────────────────────────────────────────────


def _add_window(parser: argparse.ArgumentParser, *, default_start: str) -> None:
    """Date bounds.

    Deliberately arguments rather than YAML: these bound the local mirror or a
    single study, and neither changes what the strategy does. Anything that
    does belongs in config/strategy.yaml.
    """
    parser.add_argument(
        "--start", default=default_start, help=f"first date (default {default_start})"
    )
    parser.add_argument(
        "--end",
        default=date.today().isoformat(),
        help="last date (default today)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="usquant", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_config = sub.add_parser("config", help="show the loaded configuration")
    p_config.set_defaults(func=cmd_config)

    table_help = (
        "tables (default: all); one or more of prices, fundamentals, listings, actions, market_cap"
    )

    p_sync = sub.add_parser(
        "sync",
        help="mirror source tables locally",
        description=(
            "Fetch from SEC EDGAR (fundamentals, listings) and yfinance (prices) into the "
            "local parquet mirror, then run the quality gate. Tables sync in dependency "
            "order regardless of the order given: prices need the symbol list that listings "
            "produces. A --full price sync over several thousand symbols is an hours-long "
            "run; an incremental top-up from the stored sync state is minutes."
        ),
    )
    p_sync.add_argument("tables", nargs="*", help=table_help)
    p_sync.add_argument(
        "--full",
        action="store_true",
        help="refetch everything, ignoring stored sync state",
    )
    _add_window(p_sync, default_start="2015-01-01")
    p_sync.set_defaults(func=cmd_sync)

    p_check = sub.add_parser("check", help="run the quality gate over the stored tables")
    p_check.add_argument("tables", nargs="*", help=table_help)
    p_check.set_defaults(func=cmd_check)

    p_research = sub.add_parser(
        "research",
        help="factor ICs, multiple-testing correction, and the split-half test",
        description=(
            "Measure every registered factor over the whole sample, then test whether the "
            "measurement survives being split in half. Runs an oracle and a noise control "
            "first and refuses to report anything if either fails."
        ),
    )
    _add_window(p_research, default_start="2015-01-01")
    p_research.add_argument(
        "--factors", nargs="*", help="restrict to these factors (default: the whole registry)"
    )
    p_research.set_defaults(func=cmd_research)

    p_backtest = sub.add_parser(
        "backtest",
        help="run the walk-forward backtest",
        description=(
            "Load, model, allocate and simulate, then report against the configured "
            "benchmarks. Coverage of the listed universe is printed first because it "
            "qualifies every number after it."
        ),
    )
    _add_window(p_backtest, default_start="2020-04-01")
    p_backtest.add_argument(
        "--capital", type=float, default=100_000.0, help="initial capital (default 100,000)"
    )
    p_backtest.set_defaults(func=cmd_backtest)

    p_noise = sub.add_parser(
        "noise",
        help="measure the backtest's noise floor and the no-fitting baseline",
        description=(
            "Run the same strategy repeatedly, perturbed only by factors that carry no "
            "information, and report the spread. Any future improvement smaller than that "
            "spread is not evidence. Each perturbation also runs an equal-weight composite "
            "of the same fold-selected factors, paired against the model, to show what "
            "fitting earns over not fitting."
        ),
    )
    _add_window(p_noise, default_start="2015-01-01")
    p_noise.add_argument("--replicates", type=int, default=12, help="perturbed runs (default 12)")
    p_noise.add_argument(
        "--noise-factors",
        type=int,
        default=3,
        help="noise columns added per replicate (default 3, matching the observed case)",
    )
    p_noise.add_argument(
        "--seed",
        type=int,
        default=1000,
        help="first noise seed (default 1000); shift it to add replicates to a prior run",
    )
    p_noise.add_argument("--capital", type=float, default=100_000.0)
    p_noise.set_defaults(func=cmd_noise)

    p_horizons = sub.add_parser(
        "horizons",
        help="measure the factor library at several forward-return horizons",
        description=(
            "Grade every factor against 1, 3, 6 and 12 month forward returns rather than "
            "only the one month the strategy trades. Longer labels overlap, so the "
            "t-statistics are deflated by the square root of the overlap; without that "
            "correction a longer horizon looks more significant for mechanical reasons. "
            "The Bonferroni threshold corrects for every factor at every horizon."
        ),
    )
    _add_window(p_horizons, default_start="2015-01-01")
    p_horizons.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[1, 3, 6, 12],
        help="forward-return horizons in months (default 1 3 6 12)",
    )
    p_horizons.set_defaults(func=cmd_horizons)

    p_attribution = sub.add_parser(
        "attribution",
        help="split a stored backtest's return into market exposure and alpha",
        description=(
            "Regress a backtest's daily returns on a benchmark's over the traded window. "
            "The side-by-side table in `usquant backtest` can say which numbers are "
            "bigger but not why: a book holding more market than the index out-returns "
            "it in a rising market on that alone. This separates the two, and shows what "
            "the same benchmark held at the strategy's own beta would have done."
        ),
    )
    p_attribution.add_argument(
        "--run",
        default=None,
        help="backtest artifact directory (default: the most recent)",
    )
    p_attribution.add_argument(
        "--benchmark",
        default=None,
        help="which mirrored benchmark to attribute against (default: the first configured)",
    )
    p_attribution.set_defaults(func=cmd_attribution)

    return parser


def main(argv: list[str] | None = None) -> int:
    _load_env()
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
