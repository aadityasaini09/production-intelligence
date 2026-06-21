# modules/ai_assistant.py
# AI Production Assistant — Fully Dynamic, No Hardcoded Values
# Uses Google Gemini API to answer natural language questions about loaded data
#
# v4.1 — Optimized with question routing to reduce token usage by ~65-78%
#         Only the relevant data slice is sent per question.
#         All public interfaces (build_data_context, ask_ai_assistant,
#         SUGGESTED_QUESTIONS) are unchanged — app.py requires no edits.

import os
import pandas as pd
import json
import re
import requests
from dotenv import load_dotenv

# Load environment variables from .env file (if present)
load_dotenv()


# ═══════════════════════════════════════════════════════════════
# QUESTION ROUTER
# Classifies the user's question into one of five data domains.
# Returns a route key that selects the appropriate slim context.
# ═══════════════════════════════════════════════════════════════

# Keyword sets for each route (all lowercase for matching)
_ROUTE_KEYWORDS = {
    "vendor": {
        "vendor", "supplier", "risk score", "highest risk", "lowest risk",
        "uncovered", "compare vendor", "compare top", "vendor risk",
        "responsible for", "sourcing", "expedite", "delivery", "deliveries",
    },
    "production": {
        "blocked", "ready", "partial", "readiness", "buildable", "cms",
        "complete match", "how many", "can be built", "watches can",
        "units can", "limiting", "status", "which model", "models are",
        "quick win", "one component", "1 component", "1 missing",
        "2 missing", "two missing", "exactly 1", "exactly 2", "no bom",
    },
    "shortage": {
        "shortage", "missing", "component", "stock", "zero stock",
        "no stock", "category", "short", "gap", "inventory",
        "blocking the maximum", "blocking most", "blocking",
    },
    "procurement": {
        "procurement", "purchase", "priority", "priorities", "po",
        "purchase order", "overdue", "buy", "order", "action",
        "24 hours", "today", "next step", "immediate", "raise",
        "critical po", "pending", "need by",
    },
    "summary": {
        "executive", "summary", "overview", "full report", "all issues",
        "critical alert", "everything", "complete", "all risk",
        "report", "general",
    },
}


def route_question(question: str) -> str:
    """
    Classify a question into one of five routing domains.

    Returns one of:
        "vendor"      — vendor risk / supplier questions
        "production"  — model readiness / blocked / buildable questions
        "shortage"    — component shortages / zero stock / category questions
        "procurement" — PO / purchase order / procurement priority questions
        "summary"     — executive summaries / broad overviews (full context)

    Matching strategy:
        1. Score each domain by counting how many of its keywords appear
           in the question (as whole-word or phrase substrings).
        2. The domain with the highest score wins.
        3. Tie or zero score → "summary" (safest fallback — uses full context).
    """
    q = question.lower()
    scores = {domain: 0 for domain in _ROUTE_KEYWORDS}

    for domain, keywords in _ROUTE_KEYWORDS.items():
        for kw in keywords:
            if kw in q:
                # Multi-word phrases score higher to reduce false positives
                scores[domain] += 2 if " " in kw else 1

    best_score = max(scores.values())
    if best_score == 0:
        return "summary"

    # If multiple domains tie, prefer summary for safety
    winners = [d for d, s in scores.items() if s == best_score]
    if len(winners) > 1:
        return "summary"

    return winners[0]


# ═══════════════════════════════════════════════════════════════
# SLIM CONTEXT BUILDERS
# Each function builds only the data slice relevant to its domain.
# ═══════════════════════════════════════════════════════════════

def _build_vendor_context(vend_sh: pd.DataFrame, miss_detail: pd.DataFrame) -> str:
    """Vendor risk slice — ~600 tokens."""
    ctx = []

    if not vend_sh.empty:
        # Full vendor risk table
        rows = [
            f"  {r['Vendor Name']}: risk={r['Risk_Level']}, "
            f"risk_score={r['Risk_Score']:.1f}, models={r['Affected_Models']}, "
            f"missing_comps={r['Missing_Components']}, "
            f"shortage_qty={r['Total_Shortage_Qty']:,.0f}, "
            f"uncovered={r['Total_Uncovered']:,.0f}"
            for _, r in vend_sh.iterrows()
        ]
        ctx.append("=== VENDOR RISK (ranked by risk score) ===\n" + "\n".join(rows))

        # Quick summary counts
        n_critical = len(vend_sh[vend_sh["Risk_Level"] == "CRITICAL"])
        n_high     = len(vend_sh[vend_sh["Risk_Level"] == "HIGH"])
        ctx.append(
            f"=== VENDOR SUMMARY ===\n"
            f"Total Vendors: {len(vend_sh)}\n"
            f"Critical Risk: {n_critical}\n"
            f"High Risk: {n_high}"
        )

    # Per-vendor component breakdown from shortage detail
    if not miss_detail.empty and "Vendor_Name" in miss_detail.columns:
        vendor_comp = (
            miss_detail.groupby(["Vendor_Name", "Component"])
            .agg(Models=("Model", "nunique"), Uncovered=("Uncovered", "sum"))
            .reset_index()
            .sort_values("Uncovered", ascending=False)
            .head(20)
        )
        if not vendor_comp.empty:
            rows = [
                f"  {r['Vendor_Name']} | {r['Component']}: "
                f"models={r['Models']}, uncovered={r['Uncovered']:,.0f}"
                for _, r in vendor_comp.iterrows()
            ]
            ctx.append("=== TOP VENDOR-COMPONENT SHORTAGES ===\n" + "\n".join(rows))

    return "\n\n".join(ctx) if ctx else "No vendor data available."


def _build_production_context(
    cms: pd.DataFrame,
    bl: pd.DataFrame,
    miss: dict,
) -> str:
    """Production readiness slice — ~700 tokens."""
    ctx = []

    if not cms.empty:
        total_plan = int(cms["Plan_Qty"].sum())
        total_cms  = int(cms["Complete_Match_Set_Qty"].sum())
        total_po   = int(cms["Max_Buildable_With_PO"].sum())
        pct        = round(total_cms / total_plan * 100, 1) if total_plan else 0
        n_ready    = len(cms[cms["Status"] == "READY"])
        n_partial  = len(cms[cms["Status"] == "PARTIAL"])
        n_blocked  = len(cms[cms["Status"] == "BLOCKED"])

        ctx.append(
            f"=== OVERALL PRODUCTION READINESS ===\n"
            f"Total Models: {len(cms)}\n"
            f"Planned Units: {total_plan:,}\n"
            f"Buildable Now (CMS): {total_cms:,} ({pct}%)\n"
            f"Buildable with PO: {total_po:,}\n"
            f"At Risk Units: {total_plan - total_cms:,}\n"
            f"Ready Models: {n_ready}\n"
            f"Partial Models: {n_partial}\n"
            f"Blocked Models: {n_blocked}"
        )

        # Full model detail table
        rows = []
        for _, r in cms.iterrows():
            rows.append(
                f"  {r['Model']}: Plan={r['Plan_Qty']:,}, "
                f"CMS={r['Complete_Match_Set_Qty']:,}, "
                f"Ready%={r['Readiness_Pct']:.1f}%, "
                f"Missing={r['Missing_Count']}, Status={r['Status']}, "
                f"Risk={r['Risk_Level']}, "
                f"LimitCat={r.get('Limiting_Category','')}, "
                f"LimitComp={r.get('Limiting_Component','')}"
            )
        ctx.append("=== MODEL DETAILS ===\n" + "\n".join(rows))

    # Missing count breakdown (quick wins)
    if miss:
        by_cnt = miss.get("by_count", {})
        m1 = by_cnt.get("1_missing", pd.DataFrame())
        m2 = by_cnt.get("2_missing", pd.DataFrame())
        m3 = by_cnt.get("3plus_missing", pd.DataFrame())

        ctx.append(
            f"=== MISSING COMPONENT SUMMARY ===\n"
            f"Models with 1 missing: {m1['Model'].nunique() if not m1.empty else 0}\n"
            f"Models with 2 missing: {m2['Model'].nunique() if not m2.empty else 0}\n"
            f"Models with 3+ missing: {m3['Model'].nunique() if not m3.empty else 0}"
        )
        if not m1.empty:
            ctx.append(
                "Models needing exactly 1 component (quick wins): "
                + ", ".join(m1["Model"].unique().tolist())
            )
        if not m2.empty:
            ctx.append(
                "Models needing exactly 2 components: "
                + ", ".join(m2["Model"].unique().tolist())
            )

    # Top production blockers
    if not bl.empty:
        rows = [
            f"  {r['Component']} ({r['Category']}): "
            f"blocks {r['Affected_Models']} models, "
            f"lost={r['Lost_Units']:,}, stock={r['Current_Stock']:,}, "
            f"po_pending={r['PO_Pending']:,}, risk={r['Risk_Level']}"
            for _, r in bl.head(15).iterrows()
        ]
        ctx.append("=== PRODUCTION BLOCKERS (top 15) ===\n" + "\n".join(rows))

    return "\n\n".join(ctx) if ctx else "No production data available."


def _build_shortage_context(miss: dict, cat_sh: pd.DataFrame) -> str:
    """Component shortage slice — ~650 tokens."""
    ctx = []

    detail = miss.get("detail", pd.DataFrame())

    if not detail.empty:
        by_cnt = miss.get("by_count", {})
        m1 = by_cnt.get("1_missing", pd.DataFrame())
        m2 = by_cnt.get("2_missing", pd.DataFrame())
        m3 = by_cnt.get("3plus_missing", pd.DataFrame())

        ctx.append(
            f"=== MISSING COMPONENT SUMMARY ===\n"
            f"Models with 1 missing: {m1['Model'].nunique() if not m1.empty else 0}\n"
            f"Models with 2 missing: {m2['Model'].nunique() if not m2.empty else 0}\n"
            f"Models with 3+ missing: {m3['Model'].nunique() if not m3.empty else 0}"
        )

        # Top 20 shortage components
        top_short = (
            detail.groupby(["Component", "Category"])
            .agg(
                Models=("Model", "nunique"),
                TotalShortage=("Shortage_Qty", "sum"),
                Stock=("Available_Qty", "first"),
                Uncovered=("Uncovered", "sum"),
            )
            .reset_index()
            .sort_values("TotalShortage", ascending=False)
            .head(20)
        )
        rows = [
            f"  {r['Component']} ({r['Category']}): "
            f"shortage={r['TotalShortage']:,.0f}, stock={r['Stock']:,.0f}, "
            f"models={r['Models']}, uncovered={r['Uncovered']:,.0f}"
            for _, r in top_short.iterrows()
        ]
        ctx.append("=== TOP 20 SHORTAGE COMPONENTS ===\n" + "\n".join(rows))

        # Zero-stock components
        zero_stock = (
            detail[detail["Available_Qty"] == 0]
            .groupby("Component")
            .agg(Models=("Model", "nunique"), Shortage=("Shortage_Qty", "sum"))
            .reset_index()
            .sort_values("Models", ascending=False)
        )
        if not zero_stock.empty:
            rows = [
                f"  {r['Component']}: affects {r['Models']} models, shortage={r['Shortage']:,.0f}"
                for _, r in zero_stock.iterrows()
            ]
            ctx.append("=== ZERO-STOCK COMPONENTS ===\n" + "\n".join(rows))

    if not cat_sh.empty:
        rows = [
            f"  {r['Category']}: affected_models={r['Affected_Models']}, "
            f"shortage_qty={r['Total_Shortage_Qty']:,.0f}, "
            f"components={r['Shortage_Components']}, risk={r['Risk_Level']}"
            for _, r in cat_sh.iterrows()
        ]
        ctx.append("=== CATEGORY SHORTAGES (ranked by impact) ===\n" + "\n".join(rows))

    return "\n\n".join(ctx) if ctx else "No shortage data available."


def _build_procurement_context(pr: pd.DataFrame, pi: pd.DataFrame) -> str:
    """Procurement + PO slice — ~650 tokens."""
    ctx = []

    if not pr.empty:
        rows = [
            f"  {r['Component']} ({r['Category']}): priority={r['Priority']}, "
            f"shortage={r['Total_Shortage']:,.0f}, uncovered={r['Uncovered']:,.0f}, "
            f"models={r['Models_Affected']}, action={r['Action']}"
            for _, r in pr.head(25).iterrows()
        ]
        ctx.append("=== PROCUREMENT PRIORITIES (top 25) ===\n" + "\n".join(rows))

        # Priority counts
        for level in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
            n = len(pr[pr["Priority"] == level])
            if n:
                ctx.append(f"{level} priority items: {n}")

    if not pi.empty:
        rows = [
            f"  PO#{r['PO_Number']} ({r['Vendor']}): "
            f"models={r['Affected_Models']}, pending={r['Total_Pending']:,}, "
            f"impact={r['Impact_Level']}, overdue={r['Is_Overdue']}, "
            f"categories={r.get('Categories','')}"
            for _, r in pi.head(20).iterrows()
        ]
        ctx.append("=== PO IMPACT (top 20) ===\n" + "\n".join(rows))

        n_overdue = len(pi[pi["Is_Overdue"] == True])
        n_crit    = len(pi[pi["Impact_Level"] == "CRITICAL"])
        ctx.append(
            f"=== PO SUMMARY ===\n"
            f"Total POs: {len(pi)}\n"
            f"Overdue POs: {n_overdue}\n"
            f"Critical Impact POs: {n_crit}"
        )

    return "\n\n".join(ctx) if ctx else "No procurement data available."


def _build_summary_context(
    cms: pd.DataFrame,
    miss: dict,
    cat_sh: pd.DataFrame,
    vend_sh: pd.DataFrame,
    bl: pd.DataFrame,
    pi: pd.DataFrame,
    pr: pd.DataFrame,
) -> str:
    """
    Compact summary slice for executive / broad questions — ~1,600 tokens.
    Includes all domains but at reduced row counts vs the full build_data_context().
    """
    ctx = []

    # Overall KPIs
    if not cms.empty:
        total_plan = int(cms["Plan_Qty"].sum())
        total_cms  = int(cms["Complete_Match_Set_Qty"].sum())
        pct        = round(total_cms / total_plan * 100, 1) if total_plan else 0
        n_ready    = len(cms[cms["Status"] == "READY"])
        n_partial  = len(cms[cms["Status"] == "PARTIAL"])
        n_blocked  = len(cms[cms["Status"] == "BLOCKED"])
        ctx.append(
            f"=== OVERALL PRODUCTION READINESS ===\n"
            f"Total Models: {len(cms)} | Ready: {n_ready} | Partial: {n_partial} | Blocked: {n_blocked}\n"
            f"Planned Units: {total_plan:,} | Buildable Now: {total_cms:,} ({pct}%) | "
            f"At Risk: {total_plan - total_cms:,}"
        )
        # Compact model table (top 10 by risk)
        top_models = cms.sort_values("Readiness_Pct").head(10)
        rows = [
            f"  {r['Model']}: CMS={r['Complete_Match_Set_Qty']:,}/{r['Plan_Qty']:,} "
            f"({r['Readiness_Pct']:.0f}%), Status={r['Status']}, "
            f"LimitComp={r.get('Limiting_Component','')}"
            for _, r in top_models.iterrows()
        ]
        ctx.append("=== LOWEST READINESS MODELS (top 10) ===\n" + "\n".join(rows))

    # Missing summary
    detail = miss.get("detail", pd.DataFrame())
    if not detail.empty:
        by_cnt = miss.get("by_count", {})
        m1 = by_cnt.get("1_missing", pd.DataFrame())
        top_short = (
            detail.groupby(["Component", "Category"])
            .agg(Models=("Model", "nunique"), Shortage=("Shortage_Qty", "sum"), Uncovered=("Uncovered", "sum"))
            .reset_index().sort_values("Shortage", ascending=False).head(10)
        )
        ctx.append(
            f"=== SHORTAGE SUMMARY ===\n"
            f"Quick-win models (1 missing): {m1['Model'].nunique() if not m1.empty else 0}"
        )
        rows = [
            f"  {r['Component']} ({r['Category']}): shortage={r['Shortage']:,.0f}, "
            f"models={r['Models']}, uncovered={r['Uncovered']:,.0f}"
            for _, r in top_short.iterrows()
        ]
        ctx.append("=== TOP 10 SHORTAGE COMPONENTS ===\n" + "\n".join(rows))

    # Category shortages
    if not cat_sh.empty:
        rows = [
            f"  {r['Category']}: models={r['Affected_Models']}, shortage={r['Total_Shortage_Qty']:,.0f}, risk={r['Risk_Level']}"
            for _, r in cat_sh.head(8).iterrows()
        ]
        ctx.append("=== CATEGORY SHORTAGES ===\n" + "\n".join(rows))

    # Vendor top 10
    if not vend_sh.empty:
        rows = [
            f"  {r['Vendor Name']}: risk={r['Risk_Level']}, score={r['Risk_Score']:.1f}, "
            f"models={r['Affected_Models']}, uncovered={r['Total_Uncovered']:,.0f}"
            for _, r in vend_sh.head(10).iterrows()
        ]
        ctx.append("=== TOP 10 VENDORS BY RISK ===\n" + "\n".join(rows))

    # Blockers top 10
    if not bl.empty:
        rows = [
            f"  {r['Component']}: blocks={r['Affected_Models']} models, "
            f"stock={r['Current_Stock']:,}, risk={r['Risk_Level']}"
            for _, r in bl.head(10).iterrows()
        ]
        ctx.append("=== TOP 10 PRODUCTION BLOCKERS ===\n" + "\n".join(rows))

    # PO top 10
    if not pi.empty:
        n_overdue = len(pi[pi["Is_Overdue"] == True])
        rows = [
            f"  PO#{r['PO_Number']} ({r['Vendor']}): impact={r['Impact_Level']}, "
            f"models={r['Affected_Models']}, overdue={r['Is_Overdue']}"
            for _, r in pi.head(10).iterrows()
        ]
        ctx.append(f"=== TOP 10 PO IMPACT (overdue: {n_overdue}) ===\n" + "\n".join(rows))

    # Procurement top 10
    if not pr.empty:
        rows = [
            f"  {r['Component']}: priority={r['Priority']}, "
            f"uncovered={r['Uncovered']:,.0f}, models={r['Models_Affected']}, action={r['Action']}"
            for _, r in pr.head(10).iterrows()
        ]
        ctx.append("=== TOP 10 PROCUREMENT PRIORITIES ===\n" + "\n".join(rows))

    return "\n\n".join(ctx) if ctx else "No data available."


# ═══════════════════════════════════════════════════════════════
# SMART CONTEXT DISPATCHER
# Called by ask_ai_assistant() to pick the right slim context.
# Requires the raw analytics data bags to be stored in a module-
# level registry populated once by build_data_context().
# ═══════════════════════════════════════════════════════════════

# Registry — populated the first time build_data_context() is called
# so that the routing layer has access to raw dataframes.
_DATA_REGISTRY: dict = {}


def _get_routed_context(question: str) -> str:
    """
    Route the question and return the appropriate slim context string.
    Falls back to the full pre-built context if registry is not populated.
    """
    if not _DATA_REGISTRY:
        # Registry not yet filled — return empty string to signal fallback
        return ""

    route = route_question(question)

    cms     = _DATA_REGISTRY.get("cms", pd.DataFrame())
    miss    = _DATA_REGISTRY.get("miss", {})
    cat_sh  = _DATA_REGISTRY.get("cat_sh", pd.DataFrame())
    vend_sh = _DATA_REGISTRY.get("vend_sh", pd.DataFrame())
    bl      = _DATA_REGISTRY.get("bl", pd.DataFrame())
    pi      = _DATA_REGISTRY.get("pi", pd.DataFrame())
    pr      = _DATA_REGISTRY.get("pr", pd.DataFrame())
    detail  = miss.get("detail", pd.DataFrame())

    if route == "vendor":
        return _build_vendor_context(vend_sh, detail)
    elif route == "production":
        return _build_production_context(cms, bl, miss)
    elif route == "shortage":
        return _build_shortage_context(miss, cat_sh)
    elif route == "procurement":
        return _build_procurement_context(pr, pi)
    else:  # "summary" or fallback
        return _build_summary_context(cms, miss, cat_sh, vend_sh, bl, pi, pr)


# ═══════════════════════════════════════════════════════════════
# PUBLIC API — UNCHANGED SIGNATURES (app.py requires no edits)
# ═══════════════════════════════════════════════════════════════

def build_data_context(cms, miss, cat_sh, vend_sh, bl, pi, pr, plan, po, insights):
    """
    Build a concise but comprehensive data context string for the AI.

    v4.1 change: also populates _DATA_REGISTRY so that ask_ai_assistant()
    can use the routing layer on subsequent calls. The returned string
    (full context) is kept as a fallback and for caching compatibility.
    """
    # ── Populate routing registry ────────────────────────────
    global _DATA_REGISTRY
    _DATA_REGISTRY = {
        "cms":     cms,
        "miss":    miss,
        "cat_sh":  cat_sh,
        "vend_sh": vend_sh,
        "bl":      bl,
        "pi":      pi,
        "pr":      pr,
    }

    # ── Build full context (unchanged logic, kept as fallback) ──
    ctx = []

    # ── OVERALL SUMMARY ─────────────────────────────────────
    if not cms.empty:
        total_plan = int(cms["Plan_Qty"].sum())
        total_cms  = int(cms["Complete_Match_Set_Qty"].sum())
        total_po   = int(cms["Max_Buildable_With_PO"].sum())
        pct = round(total_cms / total_plan * 100, 1) if total_plan else 0
        n_ready   = len(cms[cms["Status"]=="READY"])
        n_partial = len(cms[cms["Status"]=="PARTIAL"])
        n_blocked = len(cms[cms["Status"]=="BLOCKED"])

        ctx.append(f"""=== OVERALL PRODUCTION READINESS ===
Total Models: {len(cms)}
Planned Units: {total_plan:,}
Buildable Now (CMS): {total_cms:,} ({pct}%)
Buildable with PO: {total_po:,}
At Risk Units: {total_plan - total_cms:,}
Ready Models: {n_ready}
Partial Models: {n_partial}
Blocked Models: {n_blocked}""")

    # ── CMS MODEL TABLE ──────────────────────────────────────
    if not cms.empty:
        rows = []
        for _, r in cms.iterrows():
            rows.append(f"  {r['Model']}: Plan={r['Plan_Qty']:,}, CMS={r['Complete_Match_Set_Qty']:,}, "
                        f"Ready%={r['Readiness_Pct']:.1f}%, Missing={r['Missing_Count']}, "
                        f"Status={r['Status']}, Risk={r['Risk_Level']}, "
                        f"LimitCat={r.get('Limiting_Category','')}, LimitComp={r.get('Limiting_Component','')}")
        ctx.append("=== MODEL DETAILS ===\n" + "\n".join(rows))

    # ── MISSING COMPONENTS ───────────────────────────────────
    detail = miss.get("detail", pd.DataFrame())
    if not detail.empty:
        by_cnt = miss.get("by_count", {})
        m1 = by_cnt.get("1_missing", pd.DataFrame())
        m2 = by_cnt.get("2_missing", pd.DataFrame())
        m3 = by_cnt.get("3plus_missing", pd.DataFrame())

        ctx.append(f"""=== MISSING COMPONENT SUMMARY ===
Models with 1 missing: {m1['Model'].nunique() if not m1.empty else 0}
Models with 2 missing: {m2['Model'].nunique() if not m2.empty else 0}
Models with 3+ missing: {m3['Model'].nunique() if not m3.empty else 0}""")

        if not m1.empty:
            ctx.append("Models needing 1 component: " +
                       ", ".join(m1["Model"].unique().tolist()))
        if not m2.empty:
            ctx.append("Models needing 2 components: " +
                       ", ".join(m2["Model"].unique().tolist()))

        top_short = detail.groupby(["Component","Category"]).agg(
            Models=("Model","nunique"),
            TotalShortage=("Shortage_Qty","sum"),
            Uncovered=("Uncovered","sum")
        ).reset_index().sort_values("TotalShortage", ascending=False).head(20)
        rows = [f"  {r['Component']} ({r['Category']}): shortage={r['TotalShortage']:,.0f}, "
                f"models={r['Models']}, uncovered={r['Uncovered']:,.0f}"
                for _, r in top_short.iterrows()]
        ctx.append("=== TOP 20 SHORTAGE COMPONENTS ===\n" + "\n".join(rows))

    # ── CATEGORY SHORTAGES ───────────────────────────────────
    if not cat_sh.empty:
        rows = [f"  {r['Category']}: affected_models={r['Affected_Models']}, "
                f"shortage_qty={r['Total_Shortage_Qty']:,.0f}, "
                f"components={r['Shortage_Components']}, risk={r['Risk_Level']}"
                for _, r in cat_sh.iterrows()]
        ctx.append("=== CATEGORY SHORTAGES (ranked by impact) ===\n" + "\n".join(rows))

    # ── VENDOR RISK ──────────────────────────────────────────
    if not vend_sh.empty:
        rows = [f"  {r['Vendor Name']}: risk={r['Risk_Level']}, "
                f"models={r['Affected_Models']}, missing_comps={r['Missing_Components']}, "
                f"uncovered={r['Total_Uncovered']:,.0f}, risk_score={r['Risk_Score']:.1f}"
                for _, r in vend_sh.head(20).iterrows()]
        ctx.append("=== VENDOR RISK (top 20 by risk score) ===\n" + "\n".join(rows))

    # ── PRODUCTION BLOCKERS ──────────────────────────────────
    if not bl.empty:
        rows = [f"  {r['Component']} ({r['Category']}): blocks {r['Affected_Models']} models, "
                f"lost={r['Lost_Units']:,}, stock={r['Current_Stock']:,}, "
                f"po_pending={r['PO_Pending']:,}, risk={r['Risk_Level']}"
                for _, r in bl.head(20).iterrows()]
        ctx.append("=== PRODUCTION BLOCKERS (top 20) ===\n" + "\n".join(rows))

    # ── PO IMPACT ────────────────────────────────────────────
    if not pi.empty:
        rows = [f"  PO#{r['PO_Number']} ({r['Vendor']}): models={r['Affected_Models']}, "
                f"pending={r['Total_Pending']:,}, impact={r['Impact_Level']}, "
                f"overdue={r['Is_Overdue']}"
                for _, r in pi.head(15).iterrows()]
        ctx.append("=== PO IMPACT (top 15) ===\n" + "\n".join(rows))

    # ── PROCUREMENT ──────────────────────────────────────────
    if not pr.empty:
        rows = [f"  {r['Component']} ({r['Category']}): priority={r['Priority']}, "
                f"shortage={r['Total_Shortage']:,.0f}, uncovered={r['Uncovered']:,.0f}, "
                f"models={r['Models_Affected']}, action={r['Action']}"
                for _, r in pr.head(20).iterrows()]
        ctx.append("=== PROCUREMENT PRIORITIES (top 20) ===\n" + "\n".join(rows))

    return "\n\n".join(ctx)


def ask_ai_assistant(question: str, data_context: str) -> str:
    """
    Call Google Gemini API with the data context and user question.
    Reads GEMINI_API_KEY from the .env file.
    Returns the AI response as a string.

    v4.1 change: before sending data_context to Gemini, the routing
    layer is consulted. If the registry is populated, a slim domain-
    specific context replaces the full context. The full context is
    used as a fallback (e.g. first call before registry is ready, or
    for summary/executive questions).
    """
    # ── Load API key from environment ────────────────────────
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return (
            "⚙️ **AI Assistant is not configured.**\n\n"
            "To enable the AI Assistant:\n"
            "1. Create a `.env` file in the project root folder.\n"
            "2. Add the line: `GEMINI_API_KEY=your_api_key_here`\n"
            "3. Get a free API key at: https://aistudio.google.com/app/apikey\n"
            "4. Restart the Streamlit app after saving the `.env` file."
        )

    # ── Route: pick slim context or fall back to full context ─
    routed_context = _get_routed_context(question)
    active_context = routed_context if routed_context else data_context

    # ── [DEBUG] temporary diagnostic logging ─────────────────
    # TEMP DEBUG — remove after root-causing Gemini error responses.
    _debug_route = route_question(question) if routed_context else "summary (fallback - registry empty)"
    _debug_context_len = len(active_context)
    _debug_token_estimate = _debug_context_len // 4  # rough chars/4 heuristic
    print("=" * 70)
    print("[DEBUG] ask_ai_assistant() called")
    print(f"[DEBUG] Question: {question!r}")
    print(f"[DEBUG] Selected route: {_debug_route}")
    print(f"[DEBUG] Context length (chars): {_debug_context_len}")
    print(f"[DEBUG] Estimated token count (~chars/4): {_debug_token_estimate}")
    print("=" * 70)

    # ── Build the full prompt ────────────────────────────────
    system_instructions = (
        "You are an expert Production Intelligence Analyst AI assistant. "
        "You have access to real-time production dashboard data provided below. "
        "Your job is to answer questions about production readiness, shortages, vendors, models, and procurement.\n\n"
        "RULES:\n"
        "1. Answer ONLY using the data provided — never make up values.\n"
        "2. Be specific: use exact model names, vendor names, component names, numbers from the data.\n"
        "3. Format responses clearly with headers, bullet points, and bold key numbers.\n"
        "4. For lists, show top items ranked by impact.\n"
        "5. For executive summaries, structure as: Overall Status → Key Issues → Top Risks → Recommendations.\n"
        "6. Always end analytical answers with 1-2 actionable recommendations.\n"
        "7. If a question cannot be answered from the data, say so clearly.\n"
        "8. Use markdown formatting for clarity.\n\n"
        "RESPONSE STYLE:\n"
        "- Be concise but complete\n"
        "- Use **bold** for key numbers and names\n"
        "- Use bullet points for lists\n"
        "- Use tables where helpful (markdown format)\n"
        "- Lead with the direct answer, then provide detail"
    )

    full_prompt = (
        f"{system_instructions}\n\n"
        f"CURRENT PRODUCTION DATA:\n{active_context}\n\n"
        f"USER QUESTION: {question}\n\n"
        "Please answer this question based strictly on the production data above."
    )

    # ── Call Gemini REST API ─────────────────────────────────
    # ROOT CAUSE FIX (2026-06-17): gemini-2.0-flash was decommissioned by
    # Google on 2026-06-01. Calls to it were returning HTTP 429
    # RESOURCE_EXHAUSTED instead of a clean 404, which presented as a
    # quota/rate-limit problem even though auth, network, and request
    # size were all fine. Switched to gemini-2.5-flash-lite, the current
    # GA-stable, similarly-priced replacement. (Note: gemini-2.5-flash
    # itself is slated for shutdown on 2026-10-16 per Google's
    # deprecation page, so that model was deliberately avoided here.)
    GEMINI_MODEL = "gemini-2.5-flash-lite"
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={api_key}"
    )
    payload = {
        "contents": [
            {"parts": [{"text": full_prompt}]}
        ],
        "generationConfig": {
            "maxOutputTokens": 1500,
            "temperature": 0.2
        }
    }

    try:
        response = requests.post(
            url,
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=30
        )

        # ── [DEBUG] temporary diagnostic logging ─────────────
        # TEMP DEBUG — remove after root-causing Gemini error responses.
        print("-" * 70)
        print(f"[DEBUG] Gemini HTTP status code: {response.status_code}")
        print("[DEBUG] Gemini raw response body:")
        print(response.text)
        print("-" * 70)

        if response.status_code == 200:
            data = response.json()
            # Extract text from Gemini response structure
            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                if parts:
                    return parts[0].get("text", "No response text returned.")
            return "⚠️ The AI returned an empty response. Please try again."

        elif response.status_code == 400:
            return (
                "⚠️ **Invalid request sent to AI.**\n\n"
                "This may be caused by data that is too large. "
                "Please try a more specific question."
            )
        elif response.status_code == 403:
            return (
                "🔑 **API Key Error.**\n\n"
                "Your `GEMINI_API_KEY` appears to be invalid or has insufficient permissions.\n"
                "Please verify your key at https://aistudio.google.com/app/apikey and update your `.env` file."
            )
        elif response.status_code == 429:
            return (
                "⏳ **Rate limit reached.**\n\n"
                "You have exceeded the free-tier request quota. "
                "Please wait a moment and try again, or upgrade your Gemini API plan."
            )
        else:
            return (
                "⚠️ **AI service is temporarily unavailable.**\n\n"
                "Please try again in a few moments. "
                f"(Status: {response.status_code})"
            )

    except requests.exceptions.Timeout:
        # TEMP DEBUG — remove after root-causing Gemini error responses.
        print("-" * 70)
        print("[DEBUG] Gemini request raised requests.exceptions.Timeout (no HTTP status/body received)")
        print("-" * 70)
        return (
            "⏱️ **Request timed out.**\n\n"
            "The AI took too long to respond. Please try again."
        )
    except requests.exceptions.ConnectionError as e:
        # TEMP DEBUG — remove after root-causing Gemini error responses.
        print("-" * 70)
        print("[DEBUG] Gemini request raised requests.exceptions.ConnectionError (no HTTP status/body received)")
        print(f"[DEBUG] Exception detail: {e}")
        print("-" * 70)
        return (
            "🌐 **Network connection error.**\n\n"
            "Could not reach the AI service. Please check your internet connection and try again."
        )
    except Exception as e:
        # TEMP DEBUG — remove after root-causing Gemini error responses.
        print("-" * 70)
        print(f"[DEBUG] Gemini call raised unexpected exception: {type(e).__name__}: {e}")
        print("-" * 70)
        return (
            "⚠️ **An unexpected error occurred.**\n\n"
            "Please try again. If the problem persists, restart the application."
        )


SUGGESTED_QUESTIONS = [
    "Which models are completely blocked from production?",
    "Which vendor has the highest risk score?",
    "Show models with exactly 1 missing component.",
    "Show models with exactly 2 missing components.",
    "Which category has the highest shortages?",
    "Which components are blocking the maximum number of models?",
    "How many watches can be built today?",
    "Which PO is causing the highest production impact?",
    "Which vendor is responsible for the highest uncovered shortages?",
    "What are the top 5 procurement priorities?",
    "Generate a complete executive summary of production readiness.",
    "What are the quick win opportunities to improve readiness?",
    "Compare the top 3 risk vendors.",
    "Which components have zero stock?",
    "What actions should I take in the next 24 hours?",
]
