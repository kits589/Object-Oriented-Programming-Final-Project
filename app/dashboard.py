"""Utility billing and revenue protection dashboard.

Run with::

    streamlit run app/dashboard.py

Two audiences in one application, because they are two halves of one problem.
Billing staff need to see what a bill is composed of and why; revenue
protection staff need to know which premises to visit this month. Both are
reading the same consumption, and an account that looks wrong on one screen
usually explains something on the other.

The page holds no billing or detection logic. It builds the same engines the
command line builds and renders what they return.
"""
from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ubill import reporting                                       # noqa: E402
from ubill.billing import BillingRun                              # noqa: E402
from ubill.charges import ChargeBasis                             # noqa: E402
from ubill.detectors import standard_detectors                    # noqa: E402
from ubill.errors import BillingError                             # noqa: E402
from ubill.evaluation import ProtectionEvaluator                  # noqa: E402
from ubill.generator import SyntheticUtility                      # noqa: E402
from ubill.levies import statutory_cascade                        # noqa: E402
from ubill.money import Money                                     # noqa: E402
from ubill.revenue import RevenueProtectionEngine                 # noqa: E402
from ubill.tariffs import (CommercialTariff, DomesticTariff,      # noqa: E402
                           IndustrialTariff, PrepaidTariff, TariffBook)

st.set_page_config(page_title="Utility billing and revenue protection",
                   page_icon="\N{HIGH VOLTAGE SIGN}", layout="wide",
                   initial_sidebar_state="expanded")


@st.cache_resource(show_spinner="Generating the customer book…")
def build(seed: int, accounts: int, months: int):
    return SyntheticUtility(seed=seed, accounts=accounts,
                            months=months).generate()


@st.cache_resource(show_spinner="Billing and screening…")
def process(seed: int, accounts: int, months: int, lifeline: int,
            domestic_rate: str, vat: str, threshold: str):
    """Bill the book and screen it. Cached on everything that changes it."""
    dataset = build(seed, accounts, months)
    tariffs = TariffBook([
        DomesticTariff(lifeline_units=lifeline, standard_rate=domestic_rate),
        CommercialTariff(), IndustrialTariff(), PrepaidTariff(),
    ])
    cascade = statutory_cascade()
    for levy in cascade:
        if levy.code == "VAT":
            levy.percentage = Decimal(vat)

    run = BillingRun(tariffs=tariffs, cascade=cascade)
    result = run.run(dataset.book, dataset.periods[-1])

    panel = dataset.panel()
    engine = RevenueProtectionEngine(standard_detectors(), tariffs=tariffs,
                                     threshold=threshold)
    queue = engine.screen(panel)
    evaluator = ProtectionEvaluator(dataset)
    return {
        "dataset": dataset, "tariffs": tariffs, "run": result,
        "panel": panel, "engine": engine, "queue": queue,
        "evaluator": evaluator,
        "programme": evaluator.programme_table(queue, panel),
        "by_kind": evaluator.by_kind(queue),
        "by_detector": evaluator.by_detector(engine, panel),
        "by_evidence": evaluator.by_evidence(queue),
        "onset": evaluator.onset_accuracy(queue),
        "text": evaluator.report(queue, panel, threshold),
    }


# ----- sidebar ---------------------------------------------------------
st.sidebar.title("Billing and revenue protection")
st.sidebar.caption("Tariff engine and consumption anomaly detection")

with st.sidebar.form("settings"):
    st.markdown("**Customer book**")
    accounts = st.slider("Accounts", 200, 1200, 600, step=100)
    months = st.slider("Billing periods", 18, 42, 30, step=6)
    seed = st.number_input("Generator seed", value=20261012, step=1)

    st.markdown("**Tariff**")
    lifeline = st.slider("Lifeline block (kWh)", 0, 50, 15, step=5)
    domestic_rate = st.text_input("Domestic standard rate (UGX/kWh)", "796.70")
    vat = st.slider("VAT", 0.0, 0.25, 0.18, step=0.01)

    st.markdown("**Revenue protection**")
    threshold = st.slider("Inspection threshold", 0.10, 0.90, 0.30, step=0.05)
    submitted = st.form_submit_button("Run", type="primary",
                                      width="stretch")

if submitted:
    st.cache_resource.clear()

try:
    state = process(int(seed), accounts, months, max(1, lifeline),
                    domestic_rate, f"{vat:.2f}", f"{threshold:.2f}")
except BillingError as exc:
    st.error(f"The run could not be completed: {exc}")
    st.stop()
except Exception as exc:                                  # noqa: BLE001
    st.error(f"Invalid settings: {exc}")
    st.stop()

dataset, run, queue = state["dataset"], state["run"], state["queue"]

st.sidebar.divider()
st.sidebar.metric("Accounts billed", f"{run.billed:,}")
st.sidebar.metric("Exceptions", f"{len(run.exceptions.accounts):,}")
st.sidebar.metric("Inspections raised", f"{len(queue):,}")

# ----- header ----------------------------------------------------------
a, b, c, d = st.columns(4)
a.metric("Revenue billed", f"UGX {float(run.revenue.amount):,.0f}")
b.metric("Units billed", f"{float(run.units_billed.value):,.0f} kWh")
c.metric("Revenue at risk", f"UGX {float(queue.total_at_risk.amount):,.0f}",
         help="Annualised value of consumption the flagged accounts appear "
              "to have stopped registering.")
d.metric("Every bill balances", "yes" if run.all_bills_balance() else "NO",
         help="Line items must sum exactly to the bill total.")

billing_tab, queue_tab, account_tab, performance_tab = st.tabs(
    ["Billing", "Inspection queue", "Account", "Detection performance"])

# ----- billing ---------------------------------------------------------
with billing_tab:
    left, right = st.columns([2, 3])

    with left:
        st.subheader("Bills issued")
        frame = run.to_frame(dataset.book)
        classes = sorted(frame["class"].dropna().unique())
        chosen = st.multiselect("Customer class", classes, default=classes)
        shown = frame[frame["class"].isin(chosen)] if chosen else frame
        st.dataframe(shown[["account_no", "name", "class", "units", "total"]],
                     hide_index=True, width="stretch", height=360,
                     column_config={
                         "units": st.column_config.NumberColumn(format="%.0f"),
                         "total": st.column_config.NumberColumn(format="%.0f"),
                     })
        if run.exceptions:
            st.warning(f"{run.exceptions.summary()}")
            st.caption("These accounts could not be billed this cycle and go "
                       "to the exception register to be worked by hand. The "
                       "run finished without them.")

    with right:
        st.subheader("A bill, and what each line was computed on")
        options = shown["account_no"].tolist() if not shown.empty else []
        if not options:
            st.info("No bills match the filter.")
        else:
            account_no = st.selectbox("Account", options)
            bill = next(b for b in run.bills if b.account_no == account_no)
            customer = dataset.book.get(account_no)
            st.caption(f"{customer.name} · {customer.customer_class} · "
                       f"meter {customer.meter.serial} · feeder "
                       f"{customer.feeder}")
            st.dataframe(bill.to_frame(), hide_index=True, width="stretch")
            st.markdown(f"**Total due: {bill.total}**")
            st.caption("The basis column is the audit trail: every charge "
                       "records what it was levied on, so the cascade from "
                       "energy to levy to tax can be reconstructed from the "
                       "data rather than from the code.")

    st.divider()
    st.subheader("The tariff book")
    for tariff in state["tariffs"]:
        with st.expander(f"{tariff} — serves {tariff.serves} customers"):
            for line in tariff.describe():
                st.markdown(f"- {line}")
    with st.expander("Statutory levy cascade"):
        for line in statutory_cascade().describe():
            st.markdown(f"- {line}")
        st.caption("Order matters: VAT is struck on the total including the "
                   "rural electrification levy, so it comes after it.")

# ----- inspection queue -------------------------------------------------
with queue_tab:
    st.subheader(queue.summary())
    order = st.radio("Order by", ["Revenue at risk", "Score"],
                     horizontal=True)
    items = queue.investigations if order == "Revenue at risk" else queue.by_score()
    frame = pd.DataFrame([
        {
            "account_no": i.account_no,
            "name": i.name,
            "class": i.customer_class,
            "feeder": i.feeder,
            "score": float(i.score),
            "detectors": i.agreement,
            "revenue_at_risk": float(i.revenue_at_risk.amount),
            "codes": ",".join(i.codes),
        }
        for i in items
    ])
    st.dataframe(frame, hide_index=True, width="stretch", height=420,
                 column_config={
                     "score": st.column_config.ProgressColumn(
                         "Score", min_value=0.0, max_value=1.0, format="%.3f"),
                     "revenue_at_risk": st.column_config.NumberColumn(
                         "Revenue at risk", format="%.0f"),
                 })
    st.caption("Ranked by value at risk rather than by suspicion: an "
               "inspection costs a vehicle and a morning, so the account that "
               "is probably bypassed and small is worth less than the one "
               "that is possibly bypassed and large.")

    if len(queue):
        st.divider()
        feeders = sorted({i.feeder for i in queue})
        feeder = st.selectbox("A day's work for one team (by feeder)", feeders)
        work = queue.for_feeder(feeder)
        st.markdown(f"**{len(work)} premises on feeder {feeder}**")
        for item in work[:10]:
            st.markdown(f"- `{item.account_no}` {item.name} — "
                        f"{item.revenue_at_risk} — {item.reasons}")

# ----- account drill-down ------------------------------------------------
with account_tab:
    st.subheader("One account, in detail")
    flagged = [i.account_no for i in queue]
    options = flagged or [c.account_no for c in dataset.book][:50]
    account_no = st.selectbox("Account", options, key="drill")
    history = state["panel"].get(account_no)
    investigation = queue.get(account_no)

    left, right = st.columns([3, 2])
    with left:
        series = pd.DataFrame({
            "period": [p.period.month_label for p in history.points],
            "kWh per day": [float(p.daily) for p in history.points],
        }).set_index("period")
        st.line_chart(series, color=reporting.SERIES["blue"])
        event = dataset.events.get(account_no)
        if event is not None:
            st.caption(f"Ground truth: **{event.kind}** from period "
                       f"{event.began_in} "
                       f"({event.share_registered:.0%} still registered).")
        else:
            st.caption("Ground truth: no interference was injected on this "
                       "account.")

    with right:
        customer = dataset.book.get(account_no)
        st.markdown(f"**{customer.name}**")
        st.caption(f"{customer.customer_class} · feeder {customer.feeder} "
                   f"· meter {customer.meter.serial}")
        if investigation is None:
            st.info("This account was not raised for inspection.")
        else:
            st.progress(float(investigation.score),
                        text=f"Score {investigation.score:.3f}")
            st.metric("Revenue at risk",
                      f"UGX {float(investigation.revenue_at_risk.amount):,.0f}")
            st.markdown("**What the detectors found**")
            for finding in investigation.findings:
                st.markdown(f"- **{finding.code}** ({finding.score:.2f}) "
                            f"— {finding.reason}")

# ----- performance -------------------------------------------------------
with performance_tab:
    st.subheader("Measured against the injected tampering")
    st.code(state["text"], language=None)

    first, second = st.columns(2)
    with first:
        st.markdown("**What a month of inspections returns**")
        st.dataframe(state["programme"], hide_index=True, width="stretch",
                     column_config={
                         "precision_by_score": st.column_config.NumberColumn(
                             format="%.3f"),
                         "precision_by_value": st.column_config.NumberColumn(
                             format="%.3f"),
                         "recall": st.column_config.NumberColumn(format="%.3f"),
                         "lift": st.column_config.NumberColumn(format="%.1f"),
                     })
        st.markdown("**Recall by tampering pattern**")
        st.dataframe(state["by_kind"], hide_index=True, width="stretch")

    with second:
        st.markdown("**Precision of each detector**")
        st.dataframe(state["by_detector"], hide_index=True, width="stretch")
        st.markdown("**Recall against how long the interference has run**")
        st.dataframe(state["by_evidence"], hide_index=True, width="stretch")
        st.caption("Detection is a function of evidence. An account "
                   "interfered with two periods before the screen has "
                   "supplied almost none.")

    if not state["onset"].empty:
        st.divider()
        error = state["onset"]["absolute_error"]
        st.metric("Median error in dating the onset",
                  f"{error.median():.0f} periods",
                  help="A back-bill needs a date, not just a finding.")
        st.dataframe(state["onset"], hide_index=True, width="stretch")
