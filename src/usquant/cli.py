"""Command line entry points.

Only what exists is wired up. Commands for later phases are absent rather than
stubbed, so `usquant --help` always reflects what the system can actually do.
"""

from __future__ import annotations

import argparse
import sys

from usquant import config as cfg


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
    print("Universe")
    print(f"  exchanges          {', '.join(universe.exchanges)}")
    print(f"  min price          ${universe.min_price:,.2f} (raw close)")
    print(f"  min market cap     ${universe.min_market_cap:,.0f}")
    print(
        f"  min dollar volume  ${universe.min_dollar_volume:,.0f} "
        f"({universe.dollar_volume_window_days}d median)"
    )
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    """Mirror the source tables locally, then run the quality gate."""
    print(
        "error: no source adapters are implemented yet.\n"
        "  Fundamentals will come from SEC EDGAR (free, filing-dated, includes\n"
        "  companies that later delisted). Prices will come from a Stooq bulk\n"
        "  download with yfinance as a fallback.\n"
        "  Until then `usquant check` runs the quality gate over whatever is\n"
        "  already in the store.",
        file=sys.stderr,
    )
    return 2


def cmd_check(args: argparse.Namespace) -> int:
    """Run the quality gate over the stored tables."""
    from usquant.data import quality, schema
    from usquant.data.store import Store

    store = Store(cfg.load().paths.raw)
    keys = args.tables or list(schema.ALL_TABLES)

    previous: dict[str, int | None] = {}
    for key in keys:
        table = schema.get(key)
        previous[key] = len(store.read(table)) if store.exists(table) else None

    print("running quality gate ...")
    reports = []
    if "prices" in keys:
        reports.append(
            quality.check_prices(
                store.read(schema.PRICES),
                actions=store.read(schema.ACTIONS) if store.exists(schema.ACTIONS) else None,
                previous_rows=previous.get("prices"),
            )
        )
    if "fundamentals" in keys:
        reports.append(
            quality.check_fundamentals(
                store.read(schema.FUNDAMENTALS), previous_rows=previous.get("fundamentals")
            )
        )

    failed = False
    for report in reports:
        print(report.summary())
        failed = failed or not report.ok

    if failed:
        print("\nquality gate FAILED; downstream steps must not run", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="usquant", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_config = sub.add_parser("config", help="show the loaded configuration")
    p_config.set_defaults(func=cmd_config)

    table_help = (
        "tables (default: all); one or more of prices, fundamentals, listings, actions, market_cap"
    )

    p_sync = sub.add_parser("sync", help="mirror source tables locally (adapters pending)")
    p_sync.add_argument("tables", nargs="*", help=table_help)
    p_sync.add_argument(
        "--full",
        action="store_true",
        help="refetch everything, ignoring stored sync state",
    )
    p_sync.set_defaults(func=cmd_sync)

    p_check = sub.add_parser("check", help="run the quality gate over the stored tables")
    p_check.add_argument("tables", nargs="*", help=table_help)
    p_check.set_defaults(func=cmd_check)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
