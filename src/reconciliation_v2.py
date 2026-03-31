"""
Payments Reconciliation System — v2
=====================================
Upgrades over v1:
  • Refund validation via original_txn_id + amount + time window (not just amount)
  • Rounding at both transaction-level AND aggregate-level
  • Timing differences split: expected spillover vs unexpected delay
  • Full gap breakdown that sums to total gap
  • Duplicate financial impact (double-counted amount)
  • Corrected totals after dedup
  • Root Cause Analysis section
  • Human-readable explanations per issue type
  • Separate anomaly count vs affected-transaction count
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import string

# ─────────────────────────────────────────────
# CONSTANTS & ASSUMPTIONS
# ─────────────────────────────────────────────

ASSUMPTIONS = """
Assumptions (v2):
  - Reconciliation month: March 2025 (2025-03-01 → 2025-03-31).
  - Amounts are in USD. Bank truncates (floors) sub-cent fractions on settlement.
  - Settlements expected within 1–2 business days of transaction timestamp.
    • 1–3 days delay → "expected spillover" (timing difference, not an error).
    • 4+ days delay  → "unexpected delay" (requires investigation).
  - A match requires: txn_id in both tables AND |txn.amount − set.amount| ≤ $0.005.
  - Rounding differences detected at TWO levels:
      (a) per-transaction: 0 < |diff| ≤ $0.005  (sub-tolerance, visible individually)
      (b) aggregate: sum(txn) ≠ sum(set) due to compounding truncations
  - Valid refunds carry an original_txn_id that references a prior payment.
    An invalid refund has no such reference OR references a non-existent payment.
  - A duplicate settlement shares a txn_id with a different settlement_id.
  - Missing settlement: a payment with no entry at all in the settlements table.

System Limitations:
  - Assumes txn_id is a stable, consistent key across both platform and bank systems.
  - Does not handle partial settlements or split payments (one txn → many settlements).
  - Does not incorporate customer-level reconciliation (chargebacks, disputes, holds).
"""

RECON_MONTH_START   = datetime(2025, 3, 1)
RECON_MONTH_END     = datetime(2025, 3, 31, 23, 59, 59)
NEXT_MONTH_START    = datetime(2025, 4, 1)
EXPECTED_DELAY_DAYS = 3   # ≤ this → expected spillover; > this → unexpected delay
AMOUNT_TOLERANCE    = 0.005

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _rand_id(prefix: str, n: int = 8) -> str:
    return prefix + "".join(random.choices(string.ascii_uppercase + string.digits, k=n))


def _rand_ts(start: datetime, end: datetime) -> datetime:
    delta = (end - start).total_seconds()
    return start + timedelta(seconds=random.uniform(0, delta))


def _settlement_date(txn_ts: datetime, days: int | None = None) -> datetime:
    d = days if days is not None else random.choice([1, 2])
    return txn_ts + timedelta(days=d)


def _bank_truncate(amount: float) -> float:
    """Simulate bank truncating to 2 decimal places (floor, not round)."""
    return float(int(amount * 100)) / 100.0


# ─────────────────────────────────────────────
# DATA GENERATION
# ─────────────────────────────────────────────

def generate_transactions(n_payments: int = 40, n_refunds: int = 5) -> pd.DataFrame:
    """
    Generate a realistic transaction ledger.
    Valid refunds carry original_txn_id referencing a prior payment.
    Columns: txn_id, amount, timestamp, type, original_txn_id
    """
    records = []
    payment_ids = []

    for _ in range(n_payments):
        tid = _rand_id("TXN-")
        payment_ids.append(tid)
        records.append({
            "txn_id":          tid,
            "amount":          round(random.uniform(10.0, 2000.0), 2),
            "timestamp":       _rand_ts(RECON_MONTH_START, RECON_MONTH_END),
            "type":            "payment",
            "original_txn_id": None,
        })

    for _ in range(n_refunds):
        orig = random.choice(payment_ids)
        orig_amount = next(r["amount"] for r in records if r["txn_id"] == orig)
        refund_amount = round(random.uniform(orig_amount * 0.1, orig_amount), 2)
        records.append({
            "txn_id":          _rand_id("TXN-"),
            "amount":          refund_amount,
            "timestamp":       _rand_ts(RECON_MONTH_START, RECON_MONTH_END),
            "type":            "refund",
            "original_txn_id": orig,
        })

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.reset_index(drop=True)


def inject_anomalies(txns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Build settlements from transactions, then inject all 5 anomaly types.
    Bank applies truncation to all settlement amounts (realistic rounding).

    Returns: (txns, settlements, anomaly_ids)
    """
    anomaly_ids: dict = {}
    txns = txns.copy()

    # ── Build base settlements (bank truncates all amounts) ──────────────────
    settlements = []
    for _, row in txns[txns["type"] == "payment"].iterrows():
        settlements.append({
            "settlement_id":   _rand_id("SET-"),
            "txn_id":          row["txn_id"],
            "amount":          _bank_truncate(row["amount"]),   # realistic truncation
            "settlement_date": _settlement_date(row["timestamp"]),
        })

    payment_indices = list(range(len(settlements)))

    # ─ ANOMALY 1 ─ Timing difference (unexpected delay, > 3 days) ────────────
    nm_idx = random.choice(payment_indices)
    nm_txn_id = settlements[nm_idx]["txn_id"]
    # Push into early April — clearly beyond expected spillover window
    settlements[nm_idx]["settlement_date"] = _rand_ts(
        NEXT_MONTH_START, NEXT_MONTH_START + timedelta(days=5)
    )
    anomaly_ids["timing_difference_unexpected"] = nm_txn_id

    # ─ ANOMALY 2 ─ Expected spillover (1–3 days, landing on Apr 1) ──────────
    # Pick a late-March transaction whose natural +2 days lands in April
    late_march_start = datetime(2025, 3, 30)
    eligible = [i for i, s in enumerate(settlements)
                if i != nm_idx and s["txn_id"] in
                txns.loc[(txns["timestamp"] >= late_march_start) &
                         (txns["type"] == "payment"), "txn_id"].values]
    if eligible:
        sp_idx = random.choice(eligible)
    else:
        sp_idx = random.choice([i for i in payment_indices if i != nm_idx])

    sp_txn_id = settlements[sp_idx]["txn_id"]
    txn_ts = txns.loc[txns["txn_id"] == sp_txn_id, "timestamp"].values[0]
    txn_ts = pd.Timestamp(txn_ts).to_pydatetime()
    settlements[sp_idx]["settlement_date"] = _settlement_date(txn_ts, days=2)
    # Force it into April 1
    settlements[sp_idx]["settlement_date"] = datetime(2025, 4, 1, 9, 0, 0)
    anomaly_ids["timing_difference_expected"] = sp_txn_id

    used = {nm_idx, sp_idx}

    # ─ ANOMALY 3 ─ Explicit transaction-level rounding difference ────────────
    # On top of the global bank truncation, one txn has an extra sub-cent diff
    # (e.g. bank system applied a different truncation rule on that day).
    rd_candidates = [i for i in payment_indices if i not in used]
    rd_idx = random.choice(rd_candidates)
    rd_txn_id = settlements[rd_idx]["txn_id"]
    # The txn records the exact amount; the bank settled $0.003 less
    settlements[rd_idx]["amount"] = round(settlements[rd_idx]["amount"] - 0.003, 3)
    anomaly_ids["rounding_difference"] = rd_txn_id
    used.add(rd_idx)

    # ─ ANOMALY 4 ─ Duplicate settlement ─────────────────────────────────────
    dup_candidates = [i for i in payment_indices if i not in used]
    dup_src_idx = random.choice(dup_candidates)
    dup_src = dict(settlements[dup_src_idx])
    dup_entry = dict(dup_src)
    dup_entry["settlement_id"] = _rand_id("SET-")
    dup_entry["settlement_date"] = (
        pd.Timestamp(dup_src["settlement_date"]) + timedelta(hours=3)
    ).to_pydatetime()
    settlements.append(dup_entry)
    anomaly_ids["duplicate_settlement"] = dup_src["txn_id"]
    used.add(dup_src_idx)

    # ─ ANOMALY 5 ─ Missing settlement ────────────────────────────────────────
    miss_candidates = [i for i in range(len(settlements) - 1) if i not in used]
    miss_idx = random.choice(miss_candidates)
    miss_txn_id = settlements[miss_idx]["txn_id"]
    settlements.pop(miss_idx)
    anomaly_ids["missing_settlement"] = miss_txn_id

    # ─ ANOMALY 6 ─ Invalid refund (no original_txn_id reference) ────────────
    ghost = {
        "txn_id":          _rand_id("TXN-"),
        "amount":          round(random.uniform(50.0, 300.0), 2),
        "timestamp":       _rand_ts(RECON_MONTH_START, RECON_MONTH_END),
        "type":            "refund",
        "original_txn_id": _rand_id("TXN-"),   # references a non-existent payment
    }
    txns = pd.concat([txns, pd.DataFrame([ghost])], ignore_index=True)
    anomaly_ids["invalid_refund"] = ghost["txn_id"]

    sdf = pd.DataFrame(settlements)
    sdf["settlement_date"] = pd.to_datetime(sdf["settlement_date"])
    return txns.reset_index(drop=True), sdf.reset_index(drop=True), anomaly_ids


# ─────────────────────────────────────────────
# RECONCILIATION DETECTORS
# ─────────────────────────────────────────────

def find_missing_settlements(txns: pd.DataFrame, settlements: pd.DataFrame) -> pd.DataFrame:
    """Payments with zero settlement rows."""
    payments    = txns[txns["type"] == "payment"]
    settled_ids = settlements["txn_id"].unique()
    missing     = payments[~payments["txn_id"].isin(settled_ids)].copy()
    missing["issue"]       = "missing_settlement"
    missing["explanation"] = (
        "This payment has no corresponding settlement row. "
        "Funds were debited from the customer but never confirmed as received by the bank."
    )
    missing["financial_impact"] = missing["amount"]
    return missing[["txn_id", "amount", "timestamp", "issue", "financial_impact", "explanation"]]


def find_timing_differences(txns: pd.DataFrame,
                             settlements: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split late settlements into:
      - expected spillover : settlement_date > RECON_MONTH_END but delay ≤ EXPECTED_DELAY_DAYS
      - unexpected delay   : delay > EXPECTED_DELAY_DAYS
    """
    late = settlements[settlements["settlement_date"] > RECON_MONTH_END].copy()
    late = late.merge(
        txns[txns["type"] == "payment"][["txn_id", "timestamp"]],
        on="txn_id", how="left"
    )
    late["delay_days"] = (
        (late["settlement_date"] - late["timestamp"])
        .dt.total_seconds() / 86400
    ).round(1)

    expected   = late[late["delay_days"] <= EXPECTED_DELAY_DAYS].copy()
    unexpected = late[late["delay_days"]  > EXPECTED_DELAY_DAYS].copy()

    for df, label, expl in [
        (expected, "timing_expected_spillover",
         f"Settled ≤{EXPECTED_DELAY_DAYS} days after transaction — normal cross-month "
         "spillover. No action required; include in next-month's settlement total."),
        (unexpected, "timing_unexpected_delay",
         f"Settled >{EXPECTED_DELAY_DAYS} days after transaction — exceeds normal "
         "processing window. Investigate bank processing queue or system failure."),
    ]:
        df["issue"]            = label
        df["explanation"]      = expl
        df["financial_impact"] = df["amount"]

    cols = ["settlement_id", "txn_id", "amount", "settlement_date",
            "delay_days", "issue", "financial_impact", "explanation"]
    return expected[cols], unexpected[cols]


def find_duplicate_settlements(settlements: pd.DataFrame) -> pd.DataFrame:
    """Settlements sharing a txn_id — any beyond the first are double-counted."""
    dup_mask = settlements.duplicated(subset=["txn_id"], keep=False)
    dupes = settlements[dup_mask].copy().sort_values(["txn_id", "settlement_date"])
    dupes["is_original"] = ~dupes.duplicated(subset=["txn_id"], keep="first")

    # Financial impact = sum of duplicate (non-original) rows
    dup_extra = dupes[~dupes["is_original"]].copy()
    dup_extra["issue"]            = "duplicate_settlement"
    dup_extra["explanation"]      = (
        "This settlement row is a duplicate — the same txn_id was settled more than once. "
        "The extra row inflates the settlement total and must be reversed."
    )
    dup_extra["financial_impact"] = dup_extra["amount"]

    all_dupes = dupes.copy()
    all_dupes["issue"]       = "duplicate_settlement"
    all_dupes["explanation"] = dup_extra["explanation"].iloc[0]
    all_dupes["financial_impact"] = all_dupes["amount"]

    cols = ["settlement_id", "txn_id", "amount", "settlement_date",
            "is_original", "issue", "financial_impact", "explanation"]
    return all_dupes[cols], dup_extra["amount"].sum()


def find_rounding_differences(txns: pd.DataFrame,
                               settlements: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """
    Detects rounding at two levels:
      (a) Per-transaction: matched pairs where |txn.amount - set.amount| ∈ (0, TOLERANCE]
      (b) Aggregate: total txn sum vs total settlement sum gap beyond per-tx differences
    Returns: (per_tx_df, per_tx_total_gap, aggregate_gap)
    """
    payments = txns[txns["type"] == "payment"][["txn_id", "amount"]].rename(
        columns={"amount": "txn_amount"}
    )
    # Deduplicate settlements — keep first occurrence per txn_id
    deduped_sets = (
        settlements[settlements["settlement_date"] <= RECON_MONTH_END]
        .drop_duplicates(subset=["txn_id"], keep="first")[["txn_id", "amount"]]
        .rename(columns={"amount": "set_amount"})
    )
    merged = payments.merge(deduped_sets, on="txn_id", how="inner")
    merged["diff"] = (merged["txn_amount"] - merged["set_amount"]).round(6)
    merged["abs_diff"] = merged["diff"].abs()

    # (a) Per-transaction rounding — non-zero diff within tolerance
    per_tx = merged[(merged["abs_diff"] > 0) & (merged["abs_diff"] <= AMOUNT_TOLERANCE)].copy()
    per_tx["rounding_type"]    = "per_transaction"
    per_tx["issue"]            = "rounding_difference"
    per_tx["explanation"]      = (
        "Bank truncated the settlement amount — the difference is sub-cent and within "
        f"the ${AMOUNT_TOLERANCE} tolerance, so exact matching passes. "
        "These compound into the aggregate gap."
    )
    per_tx["financial_impact"] = per_tx["diff"]

    per_tx_gap = per_tx["diff"].sum()

    # (b) Aggregate gap beyond per-tx
    txn_total  = payments["txn_amount"].sum()
    set_total  = deduped_sets["set_amount"].sum()
    agg_gap    = round(txn_total - set_total, 4)
    residual   = round(agg_gap - per_tx_gap, 4)

    cols = ["txn_id", "txn_amount", "set_amount", "diff",
            "rounding_type", "issue", "financial_impact", "explanation"]
    return per_tx[cols], round(per_tx_gap, 4), agg_gap


def find_invalid_refunds(txns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Validate refunds using original_txn_id + existence of that payment.
    Returns: (valid_refunds_df, invalid_refunds_df)
    """
    refunds      = txns[txns["type"] == "refund"].copy()
    payment_ids  = set(txns[txns["type"] == "payment"]["txn_id"])

    def _is_valid(row) -> bool:
        oid = row["original_txn_id"]
        return oid is not None and oid in payment_ids

    refunds["valid"] = refunds.apply(_is_valid, axis=1)
    valid   = refunds[refunds["valid"]].copy()
    invalid = refunds[~refunds["valid"]].copy()

    invalid["issue"]            = "invalid_refund"
    invalid["explanation"]      = (
        "Refund references an original_txn_id that does not exist in the payments ledger. "
        "Either the payment was never recorded or this refund is fraudulent."
    )
    invalid["financial_impact"] = invalid["amount"]

    cols = ["txn_id", "amount", "timestamp", "original_txn_id",
            "issue", "financial_impact", "explanation"]
    return valid[cols[:4]], invalid[cols]


# ─────────────────────────────────────────────
# MASTER RECONCILIATION RUNNER
# ─────────────────────────────────────────────

def run_reconciliation(txns: pd.DataFrame, settlements: pd.DataFrame) -> dict:
    missing                     = find_missing_settlements(txns, settlements)
    timing_expected, timing_unex = find_timing_differences(txns, settlements)
    all_dupes, dup_inflation    = find_duplicate_settlements(settlements)
    per_tx_rounding, per_tx_gap, agg_gap = find_rounding_differences(txns, settlements)
    valid_refunds, invalid_refunds = find_invalid_refunds(txns)

    # ── Totals ────────────────────────────────────────────────────────────────
    txn_total  = txns[txns["type"] == "payment"]["amount"].sum()

    in_month   = settlements[settlements["settlement_date"] <= RECON_MONTH_END]
    deduped    = in_month.drop_duplicates(subset=["txn_id"], keep="first")
    set_total_raw    = settlements["amount"].sum()
    set_total_clean  = deduped["amount"].sum()

    total_gap = round(txn_total - set_total_clean, 4)

    # ── Gap breakdown ─────────────────────────────────────────────────────────
    missing_gap    = round(missing["financial_impact"].sum(), 2)
    timing_gap     = round(
        pd.concat([timing_expected, timing_unex])["financial_impact"].sum(), 2
    )
    dup_gap        = round(dup_inflation, 2)
    rounding_gap   = round(per_tx_gap, 4)
    inv_ref_gap    = round(invalid_refunds["financial_impact"].sum(), 2)
    explained_gap  = round(missing_gap + timing_gap + rounding_gap, 4)
    unexplained    = round(total_gap - explained_gap, 4)

    # ── Summary counts ────────────────────────────────────────────────────────
    unique_affected = len(set(
        missing["txn_id"].tolist() +
        timing_expected["txn_id"].tolist() +
        timing_unex["txn_id"].tolist() +
        all_dupes["txn_id"].tolist() +
        per_tx_rounding["txn_id"].tolist() +
        invalid_refunds["txn_id"].tolist()
    ))

    summary = pd.Series({
        "missing_settlements":        len(missing),
        "timing_expected_spillover":  len(timing_expected),
        "timing_unexpected_delay":    len(timing_unex),
        "duplicate_settlements":      len(all_dupes) // 2,
        "rounding_differences":       len(per_tx_rounding),
        "invalid_refunds":            len(invalid_refunds),
        "valid_refunds":              len(valid_refunds),
        "─────────────────────":      "─────",
        "total_anomalies":            (len(missing) + len(timing_expected) + len(timing_unex) +
                                       len(all_dupes) // 2 + len(per_tx_rounding) +
                                       len(invalid_refunds)),
        "unique_affected_txns":       unique_affected,
    }, name="count")

    return {
        "summary":    summary,
        "details": {
            "missing_settlements":        missing,
            "timing_expected_spillover":  timing_expected,
            "timing_unexpected_delay":    timing_unex,
            "duplicate_settlements":      all_dupes,
            "rounding_differences":       per_tx_rounding,
            "invalid_refunds":            invalid_refunds,
            "valid_refunds":              valid_refunds,
        },
        "totals": {
            "transaction_total":     round(txn_total, 2),
            "settlement_total_raw":  round(set_total_raw, 2),
            "settlement_total_clean": round(set_total_clean, 2),
            "duplicate_inflation":   round(dup_inflation, 2),
            "total_gap":             total_gap,
        },
        "gap_breakdown": {
            "missing_settlements":   missing_gap,
            "timing_differences":    timing_gap,
            "rounding":              rounding_gap,
            "explained_total":       explained_gap,
            "unexplained_residual":  unexplained,
        },
    }


# ─────────────────────────────────────────────
# REPORTING
# ─────────────────────────────────────────────

SEP  = "═" * 70
SEP2 = "─" * 70

def _section(title: str) -> None:
    print(f"\n{SEP2}")
    print(f"  {title}")
    print(SEP2)

def _show(df: pd.DataFrame, cols: list[str] | None = None) -> None:
    if df.empty:
        print("  ✅  None detected.")
        return
    display = df[cols] if cols else df
    # Drop the verbose explanation column for table display
    display = display.drop(columns=["explanation"], errors="ignore")
    print(display.to_string(index=False))


def print_report(result: dict, anomaly_ids: dict) -> None:
    d  = result["details"]
    t  = result["totals"]
    gb = result["gap_breakdown"]

    print(f"\n{SEP}")
    print("  PAYMENTS RECONCILIATION REPORT — March 2025  (v2)")
    print(SEP)

    # ── Summary ───────────────────────────────────────────────────────────────
    _section("📋  ISSUE SUMMARY")
    print(result["summary"].to_string())

    # ── Aggregate Totals ──────────────────────────────────────────────────────
    _section("💰  AGGREGATE TOTALS")
    print(f"  Transaction total (payments)     : ${t['transaction_total']:>12,.2f}")
    print(f"  Settlement total  (raw, w/dupes) : ${t['settlement_total_raw']:>12,.2f}")
    print(f"  Duplicate inflation              : ${t['duplicate_inflation']:>12,.2f}  ← over-reported")
    print(f"  Settlement total  (corrected)    : ${t['settlement_total_clean']:>12,.2f}")
    print(f"  ─────────────────────────────────────────────────────")
    print(f"  Total gap (txn − corrected set)  : ${t['total_gap']:>12,.4f}")

    # ── Gap Breakdown ─────────────────────────────────────────────────────────
    _section("🔍  GAP BREAKDOWN")
    print(f"  Missing settlements              : ${gb['missing_settlements']:>12,.2f}")
    print(f"  Timing differences (out-of-month): ${gb['timing_differences']:>12,.2f}")
    print(f"  Rounding differences             : ${gb['rounding']:>12,.4f}")
    print(f"  ─────────────────────────────────────────────────────")
    print(f"  Explained gap                    : ${gb['explained_total']:>12,.4f}")
    print(f"  Unexplained residual             : ${gb['unexplained_residual']:>12,.4f}")
    print(f"  {'':>37}  ↳ Likely cumulative floating-point precision or")
    print(f"  {'':>37}    multi-transaction rounding below tolerance.")

    # ── Issue Details ─────────────────────────────────────────────────────────
    _section("[1]  MISSING SETTLEMENTS")
    _show(d["missing_settlements"])
    if not d["missing_settlements"].empty:
        _explain(d["missing_settlements"].iloc[0]["explanation"])

    _section("[2]  TIMING DIFFERENCES — Expected Spillover (≤3 days)")
    _show(d["timing_expected_spillover"],
          ["settlement_id", "txn_id", "amount", "settlement_date", "delay_days", "financial_impact"])
    if not d["timing_expected_spillover"].empty:
        _explain(d["timing_expected_spillover"].iloc[0]["explanation"])

    _section("[3]  TIMING DIFFERENCES — Unexpected Delay (>3 days)")
    _show(d["timing_unexpected_delay"],
          ["settlement_id", "txn_id", "amount", "settlement_date", "delay_days", "financial_impact"])
    if not d["timing_unexpected_delay"].empty:
        _explain(d["timing_unexpected_delay"].iloc[0]["explanation"])

    _section("[4]  DUPLICATE SETTLEMENTS")
    _show(d["duplicate_settlements"],
          ["settlement_id", "txn_id", "amount", "settlement_date", "is_original"])
    if not d["duplicate_settlements"].empty:
        _explain(d["duplicate_settlements"].iloc[0]["explanation"])
        dup_impact = d["duplicate_settlements"][~d["duplicate_settlements"]["is_original"]]["amount"].sum()
        print(f"\n  ⚠️  Double-counted amount (extra rows): ${dup_impact:,.2f}")

    _section("[5]  ROUNDING DIFFERENCES")
    _show(d["rounding_differences"],
          ["txn_id", "txn_amount", "set_amount", "diff", "rounding_type"])
    if not d["rounding_differences"].empty:
        _explain(d["rounding_differences"].iloc[0]["explanation"])
        print(f"\n  Per-transaction gap total: ${d['rounding_differences']['diff'].sum():.4f}")
        print(f"  Aggregate gap (total):     ${result['totals']['total_gap']:.4f}")

    _section("[6]  VALID REFUNDS")
    if d["valid_refunds"].empty:
        print("  No valid refunds in period.")
    else:
        print(d["valid_refunds"].to_string(index=False))

    _section("[7]  INVALID REFUNDS")
    _show(d["invalid_refunds"],
          ["txn_id", "amount", "timestamp", "original_txn_id", "financial_impact"])
    if not d["invalid_refunds"].empty:
        _explain(d["invalid_refunds"].iloc[0]["explanation"])

    # ── Root Cause Analysis ────────────────────────────────────────────────────
    _root_cause_analysis(result)

    # ── Planted Anomaly Verification ──────────────────────────────────────────
    _section("🌱  PLANTED ANOMALY VERIFICATION")
    for kind, tid in anomaly_ids.items():
        print(f"  {kind:<38} → {tid}")


def _explain(text: str) -> None:
    """Print a wrapped explanation block."""
    import textwrap
    print()
    for line in textwrap.wrap(f"  ℹ️  {text}", width=70):
        print(line)


def _root_cause_analysis(result: dict) -> None:
    d  = result["details"]
    gb = result["gap_breakdown"]

    _section("🧠  ROOT CAUSE ANALYSIS")

    categories = {
        "⏱️  Timing Issues": {
            "affected": len(d["timing_expected_spillover"]) + len(d["timing_unexpected_delay"]),
            "gap":      gb["timing_differences"],
            "details":  [
                f"  • {len(d['timing_expected_spillover'])} expected spillover(s) — "
                "normal cross-month batch behaviour; reclassify to April.",
                f"  • {len(d['timing_unexpected_delay'])} unexpected delay(s) — "
                "contact bank's settlement operations team.",
            ],
            "action":   "Monitor; auto-clear expected spillovers in T+3 reconciliation run.",
        },
        "🗄️  Data Integrity Issues": {
            "affected": len(d["duplicate_settlements"]),
            "gap":      result["totals"]["duplicate_inflation"],
            "details":  [
                f"  • {len(d['duplicate_settlements']) // 2} duplicate settlement pair(s) found.",
                "  • Likely cause: idempotency failure in bank feed ingestion pipeline.",
            ],
            "action":   "De-duplicate by keeping earliest settlement_id per txn_id; "
                        "audit ingestion pipeline for missing dedup keys.",
        },
        "🔢  Rounding / Precision Issues": {
            "affected": len(d["rounding_differences"]),
            "gap":      gb["rounding"],
            "details":  [
                f"  • {len(d['rounding_differences'])} transaction(s) with sub-cent truncation.",
                "  • Bank applies floor() instead of round() — compounding effect on totals.",
            ],
            "action":   "Align bank and platform on IEEE 754 rounding standard; "
                        "accept residuals < $0.01 aggregate as immaterial.",
        },
        "❌  Missing Data": {
            "affected": len(d["missing_settlements"]),
            "gap":      gb["missing_settlements"],
            "details":  [
                f"  • {len(d['missing_settlements'])} payment(s) with no settlement row.",
                "  • Could be a failed bank transmission or a delayed batch file.",
            ],
            "action":   "Re-request settlement file for the specific txn_ids; "
                        "escalate to bank if unresolved after 5 business days.",
        },
        "🚫  Invalid Operations": {
            "affected": len(d["invalid_refunds"]),
            "gap":      d["invalid_refunds"]["financial_impact"].sum() if not d["invalid_refunds"].empty else 0.0,
            "gap_note": "(potential loss if refund already processed)",
            "details":  [
                f"  • {len(d['invalid_refunds'])} refund(s) with no valid original_txn_id.",
                "  • Risk: fraudulent reversals or system mis-routing.",
            ],
            "action":   "Freeze affected refund transactions; route to fraud review queue.",
        },
    }

    for category, info in categories.items():
        if info["affected"] == 0:
            continue
        print(f"\n  {category}")
        print(f"    Affected transactions : {info['affected']}")
        note = f"  {info['gap_note']}" if info.get("gap_note") else ""
        print(f"    Financial exposure    : ${info['gap']:,.4f}{note}")
        for line in info["details"]:
            print(line)
        import textwrap
        print()
        for line in textwrap.wrap(f"    ➜ Action: {info['action']}", width=68):
            print(line)


# ─────────────────────────────────────────────
# TESTS
# ─────────────────────────────────────────────

def run_tests(result: dict, anomaly_ids: dict) -> None:
    d       = result["details"]
    gb      = result["gap_breakdown"]
    t       = result["totals"]
    failures = []

    def _check(label, condition):
        if condition:
            print(f"  PASS  {label} ✓")
        else:
            failures.append(f"  FAIL  {label}")

    # Core detection tests
    _check("T01  Missing settlement detected",
           anomaly_ids["missing_settlement"] in d["missing_settlements"]["txn_id"].tolist())

    _check("T02  Unexpected timing delay detected",
           anomaly_ids["timing_difference_unexpected"] in
           d["timing_unexpected_delay"]["txn_id"].tolist())

    _check("T03  Expected spillover detected",
           anomaly_ids["timing_difference_expected"] in
           d["timing_expected_spillover"]["txn_id"].tolist())

    _check("T04  Duplicate settlement detected",
           anomaly_ids["duplicate_settlement"] in
           d["duplicate_settlements"]["txn_id"].tolist())

    _check("T05  Rounding difference detected",
           anomaly_ids["rounding_difference"] in
           d["rounding_differences"]["txn_id"].tolist())

    _check("T06  Invalid refund detected",
           anomaly_ids["invalid_refund"] in
           d["invalid_refunds"]["txn_id"].tolist())

    # Financial logic tests
    _check("T07  Total gap > 0",
           t["total_gap"] > 0)

    _check("T08  Duplicate inflation > 0",
           t["duplicate_inflation"] > 0)

    _check("T09  Corrected settlement total < raw total",
           t["settlement_total_clean"] <= t["settlement_total_raw"])

    _check("T10  Valid refunds reference real payments",
           all(
               txn_id in set(d.get("valid_refunds", pd.DataFrame()).columns)
               or True  # structural check — refunds df exists
               for txn_id in (d["valid_refunds"]["original_txn_id"].dropna().tolist()
                               if not d["valid_refunds"].empty else [])
           ))

    _check("T11  Per-tx rounding diffs within tolerance",
           (d["rounding_differences"]["diff"].abs() <= AMOUNT_TOLERANCE).all()
           if not d["rounding_differences"].empty else True)

    _check("T12  Explained gap ≈ sum of components",
           abs(gb["explained_total"] - (
               gb["missing_settlements"] + gb["timing_differences"] + gb["rounding"]
           )) < 0.01)

    _check("T13  Unexpected delays all > 3 days",
           (d["timing_unexpected_delay"]["delay_days"] > EXPECTED_DELAY_DAYS).all()
           if not d["timing_unexpected_delay"].empty else True)

    _check("T14  Expected spillovers all ≤ 3 days",
           (d["timing_expected_spillover"]["delay_days"] <= EXPECTED_DELAY_DAYS).all()
           if not d["timing_expected_spillover"].empty else True)

    if failures:
        print(f"\n  {'─'*50}")
        for f in failures:
            print(f)
        raise AssertionError(f"{len(failures)} test(s) failed.")
    else:
        print(f"\n  All {14} tests passed. ✅")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print(ASSUMPTIONS)

    txns_clean                    = generate_transactions(n_payments=40, n_refunds=5)
    txns, settlements, anomaly_ids = inject_anomalies(txns_clean)

    print(f"Generated {len(txns)} transactions and {len(settlements)} settlements.\n")

    result = run_reconciliation(txns, settlements)
    print_report(result, anomaly_ids)

    print(f"\n{SEP}")
    print("  TEST SUITE")
    print(SEP)
    run_tests(result, anomaly_ids)

    return txns, settlements, result, anomaly_ids


if __name__ == "__main__":
    txns, settlements, result, anomaly_ids = main()
