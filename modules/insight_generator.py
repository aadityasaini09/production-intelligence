# modules/insight_generator.py — Dynamic AI Insight Engine
# Zero hardcoded models / categories / vendors

import pandas as pd

RISK_COLORS = {
    "CRITICAL": "#FF2D2D", "HIGH": "#FF6B00",
    "MEDIUM": "#FFC300",   "LOW":  "#00C851",
}

def generate_insights(results: dict, plan: pd.DataFrame, po: pd.DataFrame) -> list:
    insights = []
    cms  = results.get("cms",              pd.DataFrame())
    miss = results.get("missing", {})
    det  = miss.get("detail",              pd.DataFrame())
    cat  = results.get("category_shortage",pd.DataFrame())
    vend = results.get("vendor_shortage",  pd.DataFrame())
    bl   = results.get("blockers",         pd.DataFrame())
    pi   = results.get("po_impact",        pd.DataFrame())
    pr   = results.get("procurement",      pd.DataFrame())

    def add(icon, category, text, priority):
        insights.append({"icon": icon, "category": category,
                         "insight": text, "priority": priority})

    # ── OVERALL READINESS ───────────────────────────────────────
    if not cms.empty:
        total_plan = cms["Plan_Qty"].sum()
        total_cms  = cms["Complete_Match_Set_Qty"].sum()
        pct = round(total_cms / total_plan * 100, 1) if total_plan else 0

        ready   = len(cms[cms["Status"] == "READY"])
        partial = len(cms[cms["Status"] == "PARTIAL"])
        blocked = len(cms[cms["Status"] == "BLOCKED"])
        total_m = len(cms)

        emoji = "🔴" if pct < 50 else "🟠" if pct < 75 else "🟡" if pct < 90 else "🟢"
        add(emoji, "Overall Production Readiness",
            f"Overall production readiness is **{pct}%**. Of **{total_plan:,}** planned units, "
            f"only **{total_cms:,}** can be built with current stock.",
            "CRITICAL" if pct < 50 else "HIGH" if pct < 75 else "MEDIUM")

        add("📊", "Model Status Breakdown",
            f"Of **{total_m} models**: **{ready} fully ready** ✅ | "
            f"**{partial} partially ready** ⚠️ | **{blocked} completely blocked** 🚫",
            "HIGH" if blocked > 3 else "MEDIUM")

        if blocked:
            top3 = cms[cms["Status"] == "BLOCKED"].nlargest(3, "Plan_Qty")
            mstr = " | ".join(f"{r['Model']} ({r['Plan_Qty']:,} units)" for _, r in top3.iterrows())
            add("🚫", "Highest Risk Models",
                f"Top blocked models (zero buildable): {mstr}. Immediate action required.",
                "CRITICAL")

        # Production loss
        loss_pct = round(100 - pct, 1)
        loss_units = total_plan - total_cms
        add("📉", "Production Loss Estimate",
            f"**{loss_pct}% of planned production** ({loss_units:,} units) cannot be achieved "
            f"with current stock. With open POs: potential buildable is "
            f"**{cms['Max_Buildable_With_PO'].sum():,} units**.",
            "HIGH")

    # ── MISSING COMPONENT BREAKDOWN ─────────────────────────────
    bc = miss.get("by_count", {})
    m1 = bc.get("1_missing", pd.DataFrame())
    m2 = bc.get("2_missing", pd.DataFrame())
    m3 = bc.get("3plus_missing", pd.DataFrame())

    n1 = m1["Model"].nunique() if not m1.empty else 0
    n2 = m2["Model"].nunique() if not m2.empty else 0
    n3 = m3["Model"].nunique() if not m3.empty else 0

    add("🔍", "Missing Component Distribution",
        f"**{n1} models** are just 1 component away from full production. "
        f"**{n2} models** need 2 components. **{n3} models** need 3+ components resolved.",
        "HIGH" if n3 > 5 else "MEDIUM")

    if n1 > 0 and not m1.empty:
        one_comps = m1["Component"].value_counts().head(3).index.tolist()
        add("⚡", "Quick Win Opportunity",
            f"**{n1} model(s) need only 1 component** to become production-ready. "
            f"Resolving **{', '.join(one_comps)}** would unlock immediate production.",
            "HIGH")

    # ── CATEGORY INSIGHTS ───────────────────────────────────────
    if not cat.empty:
        top_cat = cat.iloc[0]
        add("📦", "Top Blocking Category",
            f"**{top_cat['Category']}** is blocking the most models — "
            f"**{top_cat['Affected_Models']} models** affected, "
            f"**{top_cat['Total_Shortage_Qty']:,.0f} units** short, "
            f"**{top_cat['Shortage_Components']} components** with shortages.",
            top_cat["Risk_Level"])

        # All critical categories
        crit_cats = cat[cat["Risk_Level"].isin(["CRITICAL", "HIGH"])]
        if len(crit_cats) > 1:
            cstr = " | ".join(
                f"{r['Category']} ({r['Affected_Models']} models)" for _, r in crit_cats.iterrows()
            )
            add("🏷️", "High Risk Categories",
                f"Categories requiring immediate attention: {cstr}",
                "HIGH")

    # ── VENDOR INSIGHTS ─────────────────────────────────────────
    if not vend.empty:
        top_v = vend.iloc[0]
        add("🏭", "Top Risk Vendor",
            f"**{top_v['Vendor Name']}** is the highest-risk vendor — "
            f"linked to **{top_v['Affected_Models']} affected models**, "
            f"**{top_v['Missing_Components']} missing components**, "
            f"**{top_v['Total_Uncovered']:,} uncovered shortage units**.",
            str(top_v.get("Risk_Level", "HIGH")))

        no_vendor = vend[vend["Vendor Name"] == "No Vendor on PO"]
        if not no_vendor.empty:
            add("❓", "Components With No Vendor",
                f"**{no_vendor['Missing_Components'].sum():.0f} missing components** "
                f"have NO vendor or PO assigned. These are highest priority for new PO creation.",
                "CRITICAL")

    # ── BLOCKER INSIGHTS ────────────────────────────────────────
    if not bl.empty:
        top_bl = bl.iloc[0]
        add("🔒", "Top Production Blocker",
            f"Component **{top_bl['Component']}** ({top_bl['Category']}) blocks "
            f"**{top_bl['Affected_Models']} models** — "
            f"**{top_bl['Lost_Units']:,} units** of lost production. "
            f"Stock: {top_bl['Current_Stock']:,} | PO: {top_bl['PO_Pending']:,}",
            top_bl["Risk_Level"])

        zero_bl = bl[bl["Current_Stock"] == 0]
        if not zero_bl.empty:
            add("⛔", "Zero-Stock Blockers",
                f"**{len(zero_bl)} components** have zero stock and are blocking production: "
                f"{', '.join(zero_bl['Component'].head(4).tolist())}{'...' if len(zero_bl)>4 else ''}",
                "CRITICAL")

    # ── PO INSIGHTS ─────────────────────────────────────────────
    if not pi.empty:
        crit_po = pi[pi["Impact_Level"] == "CRITICAL"]
        overdue_po = pi[pi["Is_Overdue"] == True]
        if not crit_po.empty:
            tp = crit_po.iloc[0]
            add("📋", "Most Critical Open PO",
                f"PO **{tp['PO_Number']}** (Vendor: {tp['Vendor']}) — "
                f"**{tp['Affected_Models']} models** depend on it | "
                f"Pending: **{tp['Total_Pending']:,}** | "
                f"{'⚠️ OVERDUE' if tp['Is_Overdue'] else 'On schedule'}",
                "CRITICAL")
        if not overdue_po.empty:
            add("⏰", "Overdue POs Alert",
                f"**{len(overdue_po)} POs** are past their due date (Backlog). "
                f"Total overdue pending qty: **{overdue_po['Total_Pending'].sum():,} units**. "
                f"Escalate with vendors immediately.",
                "HIGH")

    # ── PROCUREMENT ─────────────────────────────────────────────
    if not pr.empty:
        crit = len(pr[pr["Priority"] == "CRITICAL"])
        high = len(pr[pr["Priority"] == "HIGH"])
        add("🛒", "Procurement Action Summary",
            f"**{crit} components** need emergency POs NOW. "
            f"**{high} components** need POs within 1 week. "
            f"Total uncovered shortage: **{pr['Uncovered'].sum():,.0f} units**.",
            "CRITICAL" if crit > 0 else "HIGH")

    # Sort by priority
    order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    insights.sort(key=lambda x: order.get(x["priority"], 9))
    return insights
