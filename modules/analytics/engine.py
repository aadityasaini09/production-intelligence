# modules/analytics/engine.py
# FULLY DYNAMIC Analytics Engine
# Zero hardcoded models / categories / vendors

import pandas as pd
import numpy as np
from config import classify_risk_from_readiness, get_missing_band

# ═══════════════════════════════════════════════════════════════
# UTILITY MAPS
# ═══════════════════════════════════════════════════════════════

def build_stock_map(stock: pd.DataFrame) -> dict:
    return dict(zip(stock["Component"], stock["Stock"]))

def build_po_map(po: pd.DataFrame) -> dict:
    """Total pending qty per component across ALL POs."""
    return po.groupby("Item Code")["PO Pending"].sum().to_dict()

def build_po_vendor_map(po: pd.DataFrame) -> dict:
    """Primary vendor per component (highest pending qty)."""
    if po.empty:
        return {}
    grp = po.groupby(["Item Code", "Vendor Name"])["PO Pending"].sum().reset_index()
    idx = grp.groupby("Item Code")["PO Pending"].idxmax()
    return dict(zip(grp.loc[idx, "Item Code"], grp.loc[idx, "Vendor Name"]))

def build_component_vendor_map(po: pd.DataFrame) -> dict:
    """All vendors per component."""
    result = {}
    for item, grp in po.groupby("Item Code"):
        result[item] = grp.groupby("Vendor Name")["PO Pending"].sum().to_dict()
    return result


# ═══════════════════════════════════════════════════════════════
# BOM VARIANT RESOLUTION (Dynamic — works for any category set)
# ═══════════════════════════════════════════════════════════════

def resolve_bom_variants(bom: pd.DataFrame, stock: pd.DataFrame) -> pd.DataFrame:
    """
    For each (Assembly, Category) group with multiple components:
    - If "Hand" category or any category where multiple rows = multiple distinct
      parts needed, keep all rows.
    - Otherwise treat as alternatives — pick the one with most stock.

    Heuristic: if a category appears ≤ 1x per model on average → keep all.
    If it appears > 1.5x per model on average → treat as alternatives.
    This makes the engine adapt to any future BOM structure.
    """
    stock_map = dict(zip(stock["Component"], stock["Stock"]))

    # Compute average rows per model per category dynamically
    cat_avg = (
        bom.groupby(["Assembly", "Category"])
        .size()
        .reset_index(name="n")
        .groupby("Category")["n"]
        .mean()
    )
    # Categories where avg rows > 1.3 → treat as alternatives (pick best stock)
    alt_categories = set(cat_avg[cat_avg > 1.3].index)
    # Categories with avg <= 1.3 → each row is a distinct required part
    # (but we still resolve if a specific model has > 1 in that category)

    resolved = []
    for (assembly, category), grp in bom.groupby(["Assembly", "Category"]):
        if len(grp) == 1:
            resolved.append(grp.iloc[0].to_dict())
        elif category in alt_categories:
            # Pick variant with best stock
            g = grp.copy()
            g["_s"] = g["Component"].map(stock_map).fillna(0)
            resolved.append(g.sort_values("_s", ascending=False).iloc[0].to_dict())
        else:
            # Multiple distinct parts all required
            for _, row in grp.iterrows():
                resolved.append(row.to_dict())

    df = pd.DataFrame(resolved)
    if "_s" in df.columns:
        df = df.drop(columns=["_s"])
    return df.reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════
# 1. COMPLETE MATCH SET ANALYSIS  (Primary KPI)
# ═══════════════════════════════════════════════════════════════

def analyze_complete_match_set(
    plan: pd.DataFrame,
    bom_resolved: pd.DataFrame,
    stock_map: dict,
    po_map: dict,
) -> pd.DataFrame:
    """
    For every model:
      - Complete Match Set Qty  = units where ALL components are available
      - Max Buildable (w/ PO)   = units where all components available incl PO
      - Missing components list
      - Readiness %
      - Limiting component
    """
    rows = []

    for _, pr in plan.iterrows():
        model    = str(pr["Style"])
        plan_qty = int(pr["Plan_Qty"])
        mb       = bom_resolved[bom_resolved["Assembly"] == model]

        if mb.empty:
            rows.append({
                "Model": model, "Plan_Qty": plan_qty,
                "Complete_Match_Set_Qty": 0, "Max_Buildable_With_PO": 0,
                "Readiness_Pct": 0.0, "Missing_Count": 0,
                "Missing_Components": "", "Missing_Categories": "",
                "Missing_Qty_Detail": "",
                "Limiting_Component": "NO BOM", "Limiting_Category": "NO BOM",
                "Limiting_Stock": 0, "Status": "NO BOM",
                "Risk_Level": "CRITICAL",
            })
            continue

        comp_info = []
        for _, cr in mb.iterrows():
            comp     = cr["Component"]
            cat      = cr["Category"]
            qty_each = max(int(cr["Uses"]), 1)
            avail    = stock_map.get(comp, 0)
            avail_po = avail + po_map.get(comp, 0)
            can_now  = int(avail    // qty_each)
            can_po   = int(avail_po // qty_each)
            shortage = max(0, plan_qty * qty_each - avail)
            comp_info.append({
                "comp": comp, "cat": cat, "avail": avail,
                "can_now": can_now, "can_po": can_po,
                "shortage": shortage, "qty_each": qty_each,
            })

        cms_qty  = min(x["can_now"] for x in comp_info)
        max_po   = min(x["can_po"]  for x in comp_info)
        cms_qty  = min(cms_qty, plan_qty)
        max_po   = min(max_po,  plan_qty)

        readiness_pct = round(cms_qty / plan_qty * 100, 1) if plan_qty > 0 else 0.0

        missing = [x for x in comp_info if x["can_now"] < plan_qty]
        # Limiting = component that allows fewest builds
        limiter = min(comp_info, key=lambda x: x["can_now"])

        missing_comps = "; ".join(x["comp"] for x in missing)
        missing_cats  = "; ".join(sorted(set(x["cat"] for x in missing)))
        missing_detail = "; ".join(
            f"{x['comp']}(short {x['shortage']:,})" for x in missing if x["shortage"] > 0
        )

        if readiness_pct >= 100:
            status = "READY"
        elif readiness_pct == 0:
            status = "BLOCKED"
        else:
            status = "PARTIAL"

        rows.append({
            "Model":                 model,
            "Plan_Qty":              plan_qty,
            "Complete_Match_Set_Qty":cms_qty,
            "Max_Buildable_With_PO": max_po,
            "Readiness_Pct":         readiness_pct,
            "Missing_Count":         len(missing),
            "Missing_Components":    missing_comps,
            "Missing_Categories":    missing_cats,
            "Missing_Qty_Detail":    missing_detail,
            "Limiting_Component":    limiter["comp"],
            "Limiting_Category":     limiter["cat"],
            "Limiting_Stock":        limiter["avail"],
            "Status":                status,
            "Risk_Level":            classify_risk_from_readiness(readiness_pct),
        })

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════
# 2. MISSING COMPONENT ANALYSIS  (1 / 2 / 3+ missing)
# ═══════════════════════════════════════════════════════════════

def analyze_missing_components(
    plan: pd.DataFrame,
    bom_resolved: pd.DataFrame,
    stock_map: dict,
    po_map: dict,
    cms_df: pd.DataFrame,
) -> dict:
    """
    Returns dict with:
      'detail'   → every (model, component) shortage line
      'by_count' → {1: df, 2: df, '3+': df}
    """
    detail_rows = []

    for _, pr in plan.iterrows():
        model    = str(pr["Style"])
        plan_qty = int(pr["Plan_Qty"])
        mb       = bom_resolved[bom_resolved["Assembly"] == model]

        for _, cr in mb.iterrows():
            comp     = cr["Component"]
            cat      = cr["Category"]
            desc     = cr.get("Comp Description", "")
            qty_each = max(int(cr["Uses"]), 1)
            avail    = stock_map.get(comp, 0)
            po_pend  = po_map.get(comp, 0)
            required = plan_qty * qty_each
            shortage = max(0, required - avail)
            uncovered = max(0, shortage - po_pend)

            if shortage > 0:
                detail_rows.append({
                    "Model":          model,
                    "Plan_Qty":       plan_qty,
                    "Component":      comp,
                    "Description":    desc,
                    "Category":       cat,
                    "Required_Qty":   required,
                    "Available_Qty":  avail,
                    "Shortage_Qty":   shortage,
                    "PO_Pending":     po_pend,
                    "Uncovered":      uncovered,
                    "PO_Covers":      po_pend >= shortage,
                })

    detail = pd.DataFrame(detail_rows) if detail_rows else pd.DataFrame()

    # Bucket by missing count per model
    missing_count_map = dict(zip(cms_df["Model"], cms_df["Missing_Count"]))

    by_count = {}
    for label, n_filter in [("1_missing", 1), ("2_missing", 2), ("3plus_missing", None)]:
        if detail.empty:
            by_count[label] = pd.DataFrame()
            continue
        if n_filter is not None:
            models = [m for m, n in missing_count_map.items() if n == n_filter]
        else:
            models = [m for m, n in missing_count_map.items() if n >= 3]
        by_count[label] = detail[detail["Model"].isin(models)].copy()

    return {"detail": detail, "by_count": by_count}


# ═══════════════════════════════════════════════════════════════
# 3. CATEGORY-WISE SHORTAGE ANALYSIS  (Fully Dynamic)
# ═══════════════════════════════════════════════════════════════

def analyze_category_shortages(shortage_detail: pd.DataFrame) -> pd.DataFrame:
    """
    Dynamically aggregate shortages by whatever categories exist in BOM.
    No hardcoded category list.
    """
    if shortage_detail.empty:
        return pd.DataFrame()

    agg = shortage_detail.groupby("Category").agg(
        Shortage_Components = ("Component",   "nunique"),
        Total_Shortage_Qty  = ("Shortage_Qty","sum"),
        Affected_Models     = ("Model",       "nunique"),
        Total_Uncovered     = ("Uncovered",   "sum"),
        PO_Covered_Lines    = ("PO_Covers",   "sum"),
    ).reset_index()

    agg["PO_Coverage_Pct"] = (
        agg["PO_Covered_Lines"] /
        (agg["Shortage_Components"] * agg["Affected_Models"]).clip(lower=1) * 100
    ).round(1)

    # Dynamic rank
    agg["Impact_Rank"] = agg["Affected_Models"].rank(ascending=False, method="min").astype(int)
    agg = agg.sort_values("Affected_Models", ascending=False).reset_index(drop=True)

    # Risk flag
    agg["Risk_Level"] = agg.apply(
        lambda r: "CRITICAL" if r["Total_Uncovered"] > 0 and r["Affected_Models"] >= 5
        else "HIGH"     if r["Total_Uncovered"] > 0
        else "MEDIUM"   if r["Affected_Models"] >= 3
        else "LOW",
        axis=1
    )
    return agg


# ═══════════════════════════════════════════════════════════════
# 4. VENDOR-WISE MISSING ANALYSIS  (Fully Dynamic)
# ═══════════════════════════════════════════════════════════════

def analyze_vendor_shortages(
    shortage_detail: pd.DataFrame,
    po: pd.DataFrame,
    bom_resolved: pd.DataFrame,
    stock_map: dict,
) -> pd.DataFrame:
    """
    For every missing component find which vendor supplies it (via PO data).
    Rank vendors by their contribution to production blockage.
    """
    if shortage_detail.empty or po.empty:
        return pd.DataFrame()

    # Build component → vendor(s) map from PO
    comp_vendor = (
        po.groupby(["Item Code", "Vendor Name"])["PO Pending"]
        .sum()
        .reset_index()
        .rename(columns={"Item Code": "Component", "PO Pending": "Vendor_Pending"})
    )

    # Join shortage detail with vendor info
    merged = shortage_detail.merge(comp_vendor, on="Component", how="left")
    merged["Vendor Name"] = merged["Vendor Name"].fillna("No Vendor on PO")

    vendor_agg = merged.groupby("Vendor Name").agg(
        Missing_Components   = ("Component",    "nunique"),
        Total_Shortage_Qty   = ("Shortage_Qty", "sum"),
        Affected_Models      = ("Model",        "nunique"),
        Total_Uncovered      = ("Uncovered",    "sum"),
        Categories_Affected  = ("Category",     lambda x: ", ".join(sorted(set(x)))),
    ).reset_index()

    # Overdue PO info per vendor
    overdue = po[po["Is_Overdue"]].groupby("Vendor Name").agg(
        Overdue_PO_Lines = ("Ponum",      "count"),
        Overdue_Qty      = ("PO Pending", "sum"),
    ).reset_index()

    vendor_agg = vendor_agg.merge(overdue, on="Vendor Name", how="left")
    vendor_agg["Overdue_PO_Lines"] = vendor_agg["Overdue_PO_Lines"].fillna(0).astype(int)
    vendor_agg["Overdue_Qty"]      = vendor_agg["Overdue_Qty"].fillna(0).astype(int)

    # Dynamic risk score
    max_models  = vendor_agg["Affected_Models"].max() or 1
    max_short   = vendor_agg["Total_Shortage_Qty"].max() or 1
    max_uncov   = vendor_agg["Total_Uncovered"].max() or 1

    vendor_agg["Risk_Score"] = (
        (vendor_agg["Affected_Models"]    / max_models  * 40) +
        (vendor_agg["Total_Uncovered"]    / max_uncov   * 35) +
        (vendor_agg["Total_Shortage_Qty"] / max_short   * 25)
    ).round(1)

    vendor_agg["Risk_Level"] = pd.cut(
        vendor_agg["Risk_Score"],
        bins=[-1, 20, 40, 65, 101],
        labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    )

    return vendor_agg.sort_values("Risk_Score", ascending=False).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════
# 5. PRODUCTION BLOCKER ANALYSIS  (Dynamic)
# ═══════════════════════════════════════════════════════════════

def analyze_production_blockers(
    plan: pd.DataFrame,
    bom_resolved: pd.DataFrame,
    stock_map: dict,
    po_map: dict,
) -> pd.DataFrame:
    blocker = {}

    for _, pr in plan.iterrows():
        model    = str(pr["Style"])
        plan_qty = int(pr["Plan_Qty"])
        mb       = bom_resolved[bom_resolved["Assembly"] == model]

        for _, cr in mb.iterrows():
            comp     = cr["Component"]
            cat      = cr["Category"]
            qty_each = max(int(cr["Uses"]), 1)
            avail    = stock_map.get(comp, 0)
            can_build = int(avail // qty_each)

            if can_build < plan_qty:
                lost = plan_qty - can_build
                if comp not in blocker:
                    blocker[comp] = {
                        "Component":      comp,
                        "Category":       cat,
                        "Current_Stock":  avail,
                        "PO_Pending":     po_map.get(comp, 0),
                        "_models":        set(),
                        "Lost_Units":     0,
                    }
                blocker[comp]["_models"].add(model)
                blocker[comp]["Lost_Units"] += lost

    rows = []
    for comp, info in blocker.items():
        n = len(info["_models"])
        info["Affected_Models"]       = n
        info["Affected_Models_List"]  = ", ".join(sorted(info["_models"]))
        del info["_models"]
        info["PO_Status"] = "Has PO" if info["PO_Pending"] > 0 else "No PO"
        info["Risk_Level"] = (
            "CRITICAL" if n >= 5 and info["Current_Stock"] == 0 else
            "HIGH"     if n >= 3 or info["Current_Stock"] == 0 else
            "MEDIUM"   if n >= 2 else "LOW"
        )
        rows.append(info)

    df = pd.DataFrame(rows) if rows else pd.DataFrame()
    if not df.empty:
        df = df.sort_values(["Affected_Models", "Lost_Units"], ascending=False).reset_index(drop=True)
    return df


# ═══════════════════════════════════════════════════════════════
# 6. PO IMPACT ANALYSIS
# ═══════════════════════════════════════════════════════════════

def analyze_po_impact(
    po: pd.DataFrame,
    bom_resolved: pd.DataFrame,
    plan: pd.DataFrame,
    stock_map: dict,
) -> pd.DataFrame:
    plan_map = dict(zip(plan["Style"], plan["Plan_Qty"]))
    rows = []

    for ponum, grp in po.groupby("Ponum"):
        items    = set(grp["Item Code"])
        pending  = grp["PO Pending"].sum()
        vendor   = grp["Vendor Name"].iloc[0]
        months   = ", ".join(sorted(grp["Need By Month"].unique()))
        overdue  = bool(grp["Is_Overdue"].any())
        cats     = ", ".join(sorted(grp["Category"].dropna().unique())) if "Category" in grp.columns else ""

        affected = set()
        has_zero = False
        for item in items:
            if stock_map.get(item, 0) == 0:
                has_zero = True
            for model in bom_resolved[bom_resolved["Component"] == item]["Assembly"].unique():
                if stock_map.get(item, 0) < plan_map.get(model, 0):
                    affected.add(model)

        n = len(affected)
        impact = (
            "CRITICAL" if has_zero and n >= 3 else
            "HIGH"     if has_zero or n >= 3   else
            "MEDIUM"   if n >= 1               else "LOW"
        )

        rows.append({
            "PO_Number":       ponum,
            "Vendor":          vendor,
            "Components":      len(items),
            "Total_Pending":   int(pending),
            "Affected_Models": n,
            "Categories":      cats,
            "Need_By":         months,
            "Is_Overdue":      overdue,
            "Has_Zero_Stock":  has_zero,
            "Impact_Level":    impact,
        })

    df = pd.DataFrame(rows) if rows else pd.DataFrame()
    if not df.empty:
        df = df.sort_values(["Affected_Models", "Total_Pending"], ascending=False).reset_index(drop=True)
    return df


# ═══════════════════════════════════════════════════════════════
# 7. PROCUREMENT PRIORITY ENGINE
# ═══════════════════════════════════════════════════════════════

def analyze_procurement_priority(shortage_detail: pd.DataFrame, po: pd.DataFrame) -> pd.DataFrame:
    if shortage_detail.empty:
        return pd.DataFrame()

    po_map     = po.groupby("Item Code")["PO Pending"].sum().to_dict()
    overdue_s  = set(po[po["Is_Overdue"]]["Item Code"])

    agg = shortage_detail.groupby(["Component", "Category", "Description"]).agg(
        Models_Affected   = ("Model",        "nunique"),
        Total_Shortage    = ("Shortage_Qty",  "sum"),
        Total_Available   = ("Available_Qty", "first"),
        Total_PO_Coverage = ("PO_Pending",    "sum"),
        Uncovered         = ("Uncovered",     "sum"),
    ).reset_index()

    def _priority(row):
        if row["Uncovered"] > 0 and row["Models_Affected"] >= 3: return "CRITICAL"
        if row["Uncovered"] > 0:                                   return "HIGH"
        if po_map.get(row["Component"], 0) > 0 and row["Component"] in overdue_s: return "HIGH"
        if po_map.get(row["Component"], 0) > 0:                    return "MEDIUM"
        return "LOW"

    agg["Priority"] = agg.apply(_priority, axis=1)
    agg["Action"]   = agg["Priority"].map({
        "CRITICAL": "🚨 Emergency PO required NOW",
        "HIGH":     "⚠️  Raise PO within 1 week",
        "MEDIUM":   "📋 PO in pipeline — monitor",
        "LOW":      "✅ PO coverage adequate",
    })

    order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    agg["_s"] = agg["Priority"].map(order)
    return agg.sort_values(["_s", "Models_Affected", "Total_Shortage"],
                           ascending=[True, False, False]).drop(columns="_s").reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════
# MASTER RUNNER
# ═══════════════════════════════════════════════════════════════

def run_all_analytics(data: dict) -> dict:
    plan  = data["plan"]
    bom   = data["bom"]
    stock = data["stock"]
    po    = data["po"]

    bom_r     = resolve_bom_variants(bom, stock)
    stock_map = build_stock_map(stock)
    po_map    = build_po_map(po)

    cms = analyze_complete_match_set(plan, bom_r, stock_map, po_map)
    missing = analyze_missing_components(plan, bom_r, stock_map, po_map, cms)
    cat_sh  = analyze_category_shortages(missing["detail"])
    vend_sh = analyze_vendor_shortages(missing["detail"], po, bom_r, stock_map)
    blockers = analyze_production_blockers(plan, bom_r, stock_map, po_map)
    po_impact = analyze_po_impact(po, bom_r, plan, stock_map)
    procure   = analyze_procurement_priority(missing["detail"], po)

    return {
        "bom_resolved":     bom_r,
        "stock_map":        stock_map,
        "po_map":           po_map,
        # Primary outputs
        "cms":              cms,
        "missing":          missing,
        "category_shortage":cat_sh,
        "vendor_shortage":  vend_sh,
        "blockers":         blockers,
        "po_impact":        po_impact,
        "procurement":      procure,
        # Legacy aliases (keep compatibility)
        "model_readiness":  cms,
        "shortages":        missing["detail"],
    }
