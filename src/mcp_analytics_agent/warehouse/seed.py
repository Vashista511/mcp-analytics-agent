import csv
import logging
import random
import tempfile
import time
from collections.abc import Iterable, Sequence
from datetime import date, timedelta
from pathlib import Path

import duckdb

from mcp_analytics_agent.config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CAMPAIGNS = [
    ("CMP-001", "Paid Search", "Apex Brand Search", "Apex Luxury", "2025-11-01", 4.5),
    ("CMP-002", "Paid Search", "Metro Non-Brand Search", "Metro Home", "2025-11-15", 3.2),
    ("CMP-003", "Paid Social", "Apex Meta Prospecting", "Apex Luxury", "2026-01-01", 2.8),
    ("CMP-004", "Paid Social", "Urban TikTok Reels", "Urban Style", "2026-01-10", 2.5),
    ("CMP-005", "Display", "Metro Retargeting Display", "Metro Home", "2025-12-01", 3.0),
    ("CMP-006", "Display", "Apex Programmatic Luxury", "Apex Luxury", "2026-01-01", 2.4),
    ("CMP-007", "Affiliate", "Urban Creator Affiliates", "Urban Style", "2025-10-15", 5.0),
    ("CMP-008", "Affiliate", "Apex Editorial Partners", "Apex Luxury", "2025-10-01", 5.5),
    ("CMP-009", "Email", "VIP Loyalty Lifecycle", "Apex Luxury", "2025-09-01", 12.0),
    ("CMP-010", "Email", "Metro Seasonal Newsletter", "Metro Home", "2025-09-01", 10.0),
]

CHANNEL_BASE_DAILY_SPEND = {
    "Paid Search": 2400.0,
    "Paid Social": 1900.0,
    "Display": 1400.0,
    "Affiliate": 950.0,
    "Email": 180.0,
}

BRAND_BASE_AOV = {
    "Apex Luxury": 420.0,
    "Metro Home": 195.0,
    "Urban Style": 110.0,
}

REGIONS = ["North America", "Europe", "APAC"]
SEGMENTS = ["VIP", "Returning", "New"]


def _bulk_load(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    rows: Iterable[Sequence[object]],
    tmp_dir: Path,
) -> None:
    """Write rows to a temp CSV and bulk-load via DuckDB's vectorized COPY engine."""
    csv_path = tmp_dir / f"{table_name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    posix_path = csv_path.as_posix().replace("'", "''")
    con.execute(f"COPY {table_name} FROM '{posix_path}' (HEADER false);")


def seed_warehouse(db_path: Path = settings.duckdb_path, seed: int = 42) -> dict[str, int]:
    """Create and deterministically populate the DuckDB analytics warehouse."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Generate 3,000 dim_customers
    channels = list(CHANNEL_BASE_DAILY_SPEND.keys())
    customer_rows = []
    base_signup = date(2024, 1, 1)
    for idx in range(1, 3001):
        cust_id = f"CUST-{idx:05d}"
        signup = base_signup + timedelta(days=rng.randint(0, 950))
        region = rng.choices(REGIONS, weights=[0.60, 0.25, 0.15], k=1)[0]
        segment = rng.choices(SEGMENTS, weights=[0.18, 0.42, 0.40], k=1)[0]
        acq_channel = rng.choice(channels)
        customer_rows.append((cust_id, signup, region, segment, acq_channel))

    vip_ids = [r[0] for r in customer_rows if r[3] == "VIP"]
    all_cust_ids = [r[0] for r in customer_rows]

    # 2. Generate daily marketing spend & orders for 2026-01-01 .. 2026-12-15
    start_day = date(2026, 1, 1)
    end_day = date(2026, 12, 15)
    num_days = (end_day - start_day).days + 1

    spend_rows = []
    order_rows = []
    order_counter = 0

    for day_offset in range(num_days):
        cur_day = start_day + timedelta(days=day_offset)
        season_mult = 1.25 if cur_day.month in (11, 12) else 1.0
        weekend_mult = 1.12 if cur_day.weekday() >= 5 else 1.0

        for cmp_id, channel, _, brand, _, target_roas in CAMPAIGNS:
            base_spend = CHANNEL_BASE_DAILY_SPEND[channel] * season_mult * weekend_mult
            spend = round(base_spend * rng.uniform(0.88, 1.12), 2)

            # Planted Anomaly #1: Paid Search CPC blowout on CMP-001 (Oct 10 - Oct 24)
            is_cpc_spike = cmp_id == "CMP-001" and date(2026, 10, 10) <= cur_day <= date(2026, 10, 24)
            if is_cpc_spike:
                spend = round(spend * rng.uniform(2.6, 3.0), 2)

            cpm = {"Paid Search": 28.0, "Paid Social": 14.0, "Display": 8.0, "Affiliate": 18.0, "Email": 3.0}[channel]
            effective_spend_for_traffic = base_spend if is_cpc_spike else spend
            impressions = max(500, int((effective_spend_for_traffic / cpm) * 1000 * rng.uniform(0.9, 1.1)))
            ctr = {"Paid Search": 0.045, "Paid Social": 0.018, "Display": 0.007, "Affiliate": 0.032, "Email": 0.065}[channel]
            clicks = max(20, int(impressions * ctr * rng.uniform(0.85, 1.15)))

            spend_rows.append((cur_day, cmp_id, impressions, clicks, spend))

            expected_rev = effective_spend_for_traffic * target_roas * rng.uniform(0.85, 1.15)
            base_aov = BRAND_BASE_AOV[brand]
            expected_orders = max(1, int(round(expected_rev / base_aov)))

            # Planted Anomaly #2: Display conversion outage on CMP-005 (Nov 5 - Nov 18)
            is_display_drop = cmp_id == "CMP-005" and date(2026, 11, 5) <= cur_day <= date(2026, 11, 18)
            if is_display_drop:
                expected_orders = max(1, int(round(expected_orders * 0.35)))

            for _ in range(expected_orders):
                order_counter += 1
                order_id = f"ORD-{order_counter:06d}"
                cust_id = rng.choice(vip_ids) if cmp_id == "CMP-009" else rng.choice(all_cust_ids)

                # Planted Trap #3: ~7% cancelled / returned orders
                status = rng.choices(
                    ["completed", "cancelled", "returned"],
                    weights=[0.93, 0.04, 0.03],
                    k=1,
                )[0]
                units = rng.choices([1, 2, 3, 4], weights=[0.55, 0.28, 0.12, 0.05], k=1)[0]
                gross = round(base_aov * rng.uniform(0.65, 1.45) * (1 + 0.35 * (units - 1)), 2)
                disc_rate = rng.choices([0.0, 0.10, 0.15, 0.20], weights=[0.55, 0.20, 0.15, 0.10], k=1)[0]
                discount = round(gross * disc_rate, 2)
                net = round(gross - discount, 2)

                order_rows.append(
                    (order_id, cur_day, cust_id, cmp_id, brand, channel, status, gross, discount, net, units)
                )

    logger.info("Generated %d spend rows and %d order rows. Loading into DuckDB...", len(spend_rows), len(order_rows))

    con = duckdb.connect(str(db_path))
    try:
        con.execute("BEGIN TRANSACTION;")
        con.execute("DROP TABLE IF EXISTS fact_orders;")
        con.execute("DROP TABLE IF EXISTS fact_marketing_spend;")
        con.execute("DROP TABLE IF EXISTS dim_customers;")
        con.execute("DROP TABLE IF EXISTS dim_campaigns;")

        con.execute(
            """
            CREATE TABLE dim_campaigns (
                campaign_id VARCHAR PRIMARY KEY,
                channel VARCHAR NOT NULL,
                campaign_name VARCHAR NOT NULL,
                brand VARCHAR NOT NULL,
                launch_date DATE NOT NULL,
                target_roas DOUBLE NOT NULL
            );
            """
        )

        con.execute(
            """
            CREATE TABLE dim_customers (
                customer_id VARCHAR PRIMARY KEY,
                signup_date DATE NOT NULL,
                region VARCHAR NOT NULL,
                segment VARCHAR NOT NULL,
                acquisition_channel VARCHAR NOT NULL
            );
            """
        )

        con.execute(
            """
            CREATE TABLE fact_marketing_spend (
                spend_date DATE NOT NULL,
                campaign_id VARCHAR NOT NULL,
                impressions INTEGER NOT NULL,
                clicks INTEGER NOT NULL,
                spend_usd DOUBLE NOT NULL
            );
            """
        )

        con.execute(
            """
            CREATE TABLE fact_orders (
                order_id VARCHAR PRIMARY KEY,
                order_date DATE NOT NULL,
                customer_id VARCHAR NOT NULL,
                campaign_id VARCHAR NOT NULL,
                brand VARCHAR NOT NULL,
                channel VARCHAR NOT NULL,
                order_status VARCHAR NOT NULL,
                gross_revenue_usd DOUBLE NOT NULL,
                discount_usd DOUBLE NOT NULL,
                net_revenue_usd DOUBLE NOT NULL,
                units INTEGER NOT NULL
            );
            """
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            _bulk_load(con, "dim_campaigns", CAMPAIGNS, tmp_dir)
            _bulk_load(con, "dim_customers", customer_rows, tmp_dir)
            _bulk_load(con, "fact_marketing_spend", spend_rows, tmp_dir)
            _bulk_load(con, "fact_orders", order_rows, tmp_dir)

        con.execute("COMMIT;")

        counts = {}
        for tbl in ("dim_campaigns", "dim_customers", "fact_marketing_spend", "fact_orders"):
            counts[tbl] = int(con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])

        elapsed = time.perf_counter() - t0
        logger.info("Seeded DuckDB warehouse at %s in %.2fs -> %s", db_path, elapsed, counts)
        return counts
    except Exception:
        con.execute("ROLLBACK;")
        raise
    finally:
        con.close()


if __name__ == "__main__":
    seed_warehouse()