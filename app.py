# app.py — Production Readiness Intelligence Platform v4.0
# Executive-Grade Dashboard Redesign
# Analytics engine UNCHANGED — only UI/UX redesigned

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys, os, io

sys.path.insert(0, os.path.dirname(__file__))
from modules.uploader import load_and_preprocess
from modules.analytics.engine import run_all_analytics
from modules.insight_generator import generate_insights
from modules.ai_assistant import build_data_context, ask_ai_assistant, SUGGESTED_QUESTIONS
from config import RISK_COLORS, PRIORITY_COLORS, get_readiness_band, get_missing_band

# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Production Readiness Intelligence",
    page_icon="⌚", layout="wide",
    initial_sidebar_state="expanded",
)

# ═════════════════════════════════════════════════════════════
# DESIGN SYSTEM — clean, executive, minimal
# ═════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Reset & Base ───────────────────────────────────────── */
html, body, [data-testid="stAppViewContainer"] {
  background: #f8f9fc !important;
  color: #1a2340;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
[data-testid="stSidebar"] {
  background: #1a2340 !important;
  border-right: 1px solid #2d3a5a;
}
[data-testid="stSidebar"] * { color: #c8d4f0 !important; }
[data-testid="stSidebar"] .stMarkdown h2 { color: #ffffff !important; }
[data-testid="stSidebar"] hr { border-color: #2d3a5a !important; }
.block-container { padding: 1.5rem 2rem 2rem 2rem; max-width: 1400px; }

/* ── Page Header ────────────────────────────────────────── */
.page-header {
  background: linear-gradient(135deg, #1a2340 0%, #243060 100%);
  border-radius: 12px; padding: 1.4rem 2rem;
  margin-bottom: 1.5rem; display: flex;
  align-items: center; justify-content: space-between;
}
.page-header-title { color: #ffffff; font-size: 1.5rem; font-weight: 700; margin: 0; }
.page-header-sub   { color: #8899cc; font-size: .85rem; margin: .2rem 0 0 0; }
.page-header-badge {
  background: rgba(255,255,255,.1); border: 1px solid rgba(255,255,255,.2);
  border-radius: 20px; padding: .3rem 1rem;
  color: #a0b0d8; font-size: .78rem;
}

/* ── Alert Cards ────────────────────────────────────────── */
.alert-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px,1fr)); gap: 1rem; margin-bottom: 1.5rem; }
.alert-card {
  border-radius: 10px; padding: 1.1rem 1.3rem;
  border: 1px solid; display: flex; align-items: flex-start; gap: .9rem;
}
.alert-card-red    { background: #fff5f5; border-color: #ffcccc; }
.alert-card-orange { background: #fff8f2; border-color: #ffd0a8; }
.alert-card-yellow { background: #fffdf0; border-color: #ffe58a; }
.alert-card-green  { background: #f4fff8; border-color: #a8f0c0; }
.alert-card-blue   { background: #f0f6ff; border-color: #a8c8f8; }
.alert-icon  { font-size: 1.5rem; margin-top: .1rem; min-width: 2rem; }
.alert-title { font-weight: 700; font-size: .9rem; margin: 0 0 .2rem 0; }
.alert-text  { font-size: .82rem; color: #4a5880; margin: 0; line-height: 1.5; }
.alert-title-red    { color: #c0392b; }
.alert-title-orange { color: #d35400; }
.alert-title-yellow { color: #b7860b; }
.alert-title-green  { color: #1e8449; }
.alert-title-blue   { color: #1a5276; }

/* ── KPI Strip ──────────────────────────────────────────── */
.kpi-strip { display: grid; grid-template-columns: repeat(auto-fit,minmax(140px,1fr)); gap: .8rem; margin-bottom: 1.5rem; }
.kpi-card {
  background: #ffffff; border-radius: 10px;
  padding: 1rem 1.2rem; text-align: center;
  border: 1px solid #e2e8f0;
  box-shadow: 0 1px 4px rgba(0,0,0,.04);
}
.kpi-value { font-size: 1.9rem; font-weight: 800; line-height: 1.1; }
.kpi-label { font-size: .72rem; color: #64748b; margin-top: .3rem; text-transform: uppercase; letter-spacing: .5px; }
.kpi-sub   { font-size: .7rem; color: #94a3b8; margin-top: .1rem; }

/* ── Section Headers ────────────────────────────────────── */
.sec-header {
  font-size: 1rem; font-weight: 700; color: #1a2340;
  border-left: 4px solid #3b5bdb; padding: .4rem 0 .4rem .8rem;
  margin: 1.5rem 0 1rem 0; letter-spacing: .2px;
}
.sec-sub { font-size: .78rem; color: #64748b; margin: -.6rem 0 1rem .85rem; }

/* ── Model Cards (grid for missing analysis) ────────────── */
.model-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px,1fr)); gap: .7rem; margin: .8rem 0; }
.model-card {
  background: #ffffff; border-radius: 8px; padding: .9rem 1.1rem;
  border: 1px solid #e2e8f0; border-left: 4px solid;
}
.model-card-red    { border-left-color: #e74c3c; }
.model-card-orange { border-left-color: #e67e22; }
.model-card-yellow { border-left-color: #f39c12; }
.model-card-green  { border-left-color: #27ae60; }
.model-name  { font-weight: 700; font-size: .9rem; color: #1a2340; margin: 0 0 .4rem 0; }
.model-meta  { font-size: .75rem; color: #64748b; margin: 0 0 .1rem 0; }
.model-comp  { font-size: .78rem; color: #374151; font-weight: 600; margin: .3rem 0 0 0; }

/* ── Ranking Table ──────────────────────────────────────── */
.rank-table { width: 100%; border-collapse: collapse; font-size: .84rem; }
.rank-table th { background: #f1f5f9; padding: .5rem .8rem; text-align: left; font-weight: 600; color: #374151; border-bottom: 2px solid #e2e8f0; }
.rank-table td { padding: .45rem .8rem; border-bottom: 1px solid #f1f5f9; color: #1a2340; }
.rank-table tr:hover td { background: #f8faff; }
.rank-num { color: #94a3b8; font-weight: 700; text-align: center; width: 30px; }

/* ── Risk Badges ────────────────────────────────────────── */
.badge { display:inline-block; padding:2px 9px; border-radius:12px; font-size:.7rem; font-weight:700; }
.badge-CRITICAL { background:#ffeded; color:#c0392b; border:1px solid #f5c6c6; }
.badge-HIGH     { background:#fff4ec; color:#d35400; border:1px solid #fcd8b0; }
.badge-MEDIUM   { background:#fffbec; color:#b7860b; border:1px solid #fce9a0; }
.badge-LOW      { background:#efffef; color:#1e8449; border:1px solid #a8ddb0; }

/* ── Status Pills ───────────────────────────────────────── */
.pill-ready   { background:#efffef; color:#1e8449; padding:2px 10px; border-radius:12px; font-size:.7rem; font-weight:700; }
.pill-partial { background:#fffbec; color:#b7860b; padding:2px 10px; border-radius:12px; font-size:.7rem; font-weight:700; }
.pill-blocked { background:#ffeded; color:#c0392b; padding:2px 10px; border-radius:12px; font-size:.7rem; font-weight:700; }

/* ── Progress Bars ──────────────────────────────────────── */
.prog-wrap { background: #f1f5f9; border-radius: 4px; height: 8px; margin: .2rem 0; }
.prog-fill  { height: 8px; border-radius: 4px; transition: width .3s; }

/* ── Tabs ───────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] { gap: 4px; background: #f1f5f9; padding: .3rem; border-radius: 10px; }
.stTabs [data-baseweb="tab"] { border-radius: 8px; padding: .4rem 1rem; font-size: .84rem; color: #64748b; }
.stTabs [aria-selected="true"] { background: #ffffff !important; color: #1a2340 !important; font-weight: 600; box-shadow: 0 1px 4px rgba(0,0,0,.08); }

/* ── Sidebar Nav ────────────────────────────────────────── */
.nav-item {
  display: flex; align-items: center; gap: .7rem;
  padding: .55rem .9rem; border-radius: 8px; margin: .2rem 0;
  cursor: pointer; font-size: .88rem; font-weight: 500;
  color: #a0b0d8 !important; transition: all .15s;
}
.nav-item:hover    { background: rgba(255,255,255,.08); color: #fff !important; }
.nav-item.active   { background: rgba(59,91,219,.25); color: #ffffff !important; border-left: 3px solid #3b5bdb; }
.nav-icon          { font-size: 1.05rem; min-width: 1.3rem; }

/* ── Data quality box ───────────────────────────────────── */
.dq-box { background:#fffff0; border:1px solid #ffe58a; border-radius:8px; padding:.6rem 1rem; font-size:.8rem; color:#7a6a00; margin-bottom:.8rem; }

/* ── AI Chat ────────────────────────────────────────────── */
.chat-user { background:#eef2ff; border-radius:10px 10px 2px 10px; padding:.7rem 1rem; margin:.5rem 0; border-left:3px solid #3b5bdb; font-size:.88rem; color:#1a2340; }
.chat-ai   { background:#ffffff; border-radius:10px 10px 10px 2px; padding:.8rem 1.1rem; margin:.5rem 0; border-left:3px solid #e74c3c; font-size:.88rem; color:#1a2340; box-shadow:0 1px 4px rgba(0,0,0,.05); }
.chat-label { font-size:.7rem; font-weight:700; margin-bottom:.2rem; }
.chat-label-u { color:#3b5bdb; }
.chat-label-a { color:#e74c3c; }

/* ── Metric override ────────────────────────────────────── */
div[data-testid="metric-container"] {
  background: #ffffff; border-radius: 10px;
  border: 1px solid #e2e8f0; padding: .7rem 1rem;
  box-shadow: 0 1px 4px rgba(0,0,0,.04);
}
[data-testid="stDataFrameResizable"] { border-radius: 8px; border: 1px solid #e2e8f0; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
RC = {"CRITICAL":"#e74c3c","HIGH":"#e67e22","MEDIUM":"#f39c12","LOW":"#27ae60"}

def plotly_clean(fig, height=380, margin=None):
    m = margin or dict(l=10,r=20,t=40,b=10)
    fig.update_layout(
        height=height, margin=m,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#f8f9fc",
        font=dict(color="#374151", family="Inter, sans-serif", size=11),
        xaxis=dict(gridcolor="#e2e8f0", linecolor="#e2e8f0"),
        yaxis=dict(gridcolor="#e2e8f0", linecolor="#e2e8f0"),
    )
    return fig

def kpi_html(value, label, color="#1a2340", sub=""):
    s = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (f'<div class="kpi-card">'
            f'<div class="kpi-value" style="color:{color}">{value}</div>'
            f'<div class="kpi-label">{label}</div>{s}</div>')

def alert_card(icon, title, body, style="red"):
    return (f'<div class="alert-card alert-card-{style}">'
            f'<div class="alert-icon">{icon}</div>'
            f'<div><p class="alert-title alert-title-{style}">{title}</p>'
            f'<p class="alert-text">{body}</p></div></div>')

def sec(title, sub=""):
    s = f'<div class="sec-sub">{sub}</div>' if sub else ""
    st.markdown(f'<div class="sec-header">{title}</div>{s}', unsafe_allow_html=True)

def badge(r):
    return f'<span class="badge badge-{r}">{r}</span>'

# ─────────────────────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────────────────────
PAGES = [
    ("🏠", "Executive Summary"),
    ("📊", "Production Readiness"),
    ("⚙️", "Component Intelligence"),
    ("🏭", "Vendor Intelligence"),
    ("📋", "PO & Procurement"),
    ("🤖", "AI Assistant"),
]

with st.sidebar:
    st.markdown('<h2 style="color:#fff;margin:0 0 .3rem 0;font-size:1.1rem">⌚ Production Intelligence</h2>', unsafe_allow_html=True)
    st.markdown('<p style="color:#6a7a9a;font-size:.75rem;margin:0 0 1rem 0">v4.0 · Dynamic Analytics Engine</p>', unsafe_allow_html=True)
    st.markdown("---")

    uploaded = st.file_uploader(
        "📂 Upload Excel File",
        type=["xlsx","xls"],
        help="Required sheets: Plan, BOM, Stock, PO",
        label_visibility="collapsed",
    )
    if not uploaded:
        st.markdown('<p style="color:#6a7a9a;font-size:.8rem;text-align:center">Upload Excel to begin ↑</p>', unsafe_allow_html=True)

    st.markdown("---")

    if "active_page" not in st.session_state:
        st.session_state.active_page = "Executive Summary"

    st.markdown('<p style="color:#6a7a9a;font-size:.72rem;text-transform:uppercase;letter-spacing:.8px;margin-bottom:.5rem">Navigation</p>', unsafe_allow_html=True)
    for icon, name in PAGES:
        is_active = st.session_state.active_page == name
        style = "active" if is_active else ""
        if st.button(f"{icon}  {name}", key=f"nav_{name}",
                     width="stretch",
                     type="primary" if is_active else "secondary"):
            st.session_state.active_page = name
            st.rerun()

    st.markdown("---")
    st.markdown('<p style="color:#4a5a7a;font-size:.72rem">Required sheets:<br>✅ Plan &nbsp; ✅ BOM &nbsp; ✅ Stock &nbsp; ✅ PO</p>', unsafe_allow_html=True)

PAGE = st.session_state.active_page

# ─────────────────────────────────────────────────────────────
# NO FILE
# ─────────────────────────────────────────────────────────────
if not uploaded:
    st.markdown("""
    <div style="background:linear-gradient(135deg,#1a2340 0%,#243060 100%);
                border-radius:14px;padding:2.5rem 3rem;text-align:center;margin-bottom:2rem">
      <h1 style="color:#fff;font-size:2rem;margin:0">⌚ Production Readiness Intelligence</h1>
      <p style="color:#8899cc;margin:.5rem 0 0 0">Upload your Excel file from the sidebar to begin executive-grade analytics</p>
    </div>
    """, unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("### 🎯 Built for Executives")
        st.markdown("Designed for GM, Plant Head, PPC Manager, and Procurement teams. Understand your production situation in under 3 minutes.")
    with c2:
        st.markdown("### ⚡ What You Get")
        st.markdown("- Alert-driven Executive Summary\n- Quick Win identification\n- Component & Vendor intelligence\n- AI-powered Q&A assistant")
    with c3:
        st.markdown("### 🔄 Dynamic Engine")
        st.markdown("- Any number of watch models\n- Any categories or vendors\n- Zero code changes needed\n- All analytics auto-generated")
    st.stop()

# ─────────────────────────────────────────────────────────────
# LOAD & PROCESS (cached)
# ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _process(fb):
    d, msgs = load_and_preprocess(io.BytesIO(fb))
    if d is None:
        return None, None, msgs, None
    r = run_all_analytics(d)
    ins = generate_insights(r, d["plan"], d["po"])
    return d, r, msgs, ins

with st.spinner("⚙️ Running analytics engine..."):
    fb = uploaded.read()
    data, results, msgs, insights = _process(fb)

if data is None:
    st.error("Failed to load file.")
    for m in msgs: st.markdown(m)
    st.stop()

# Unpack
plan    = data["plan"]
po      = data["po"]
cms     = results["cms"]
miss    = results["missing"]
cat_sh  = results["category_shortage"]
vend_sh = results["vendor_shortage"]
bl      = results["blockers"]
pi      = results["po_impact"]
pr      = results["procurement"]
detail  = miss.get("detail", pd.DataFrame())
by_cnt  = miss.get("by_count", {})
_m1     = by_cnt.get("1_missing", pd.DataFrame())
_m2     = by_cnt.get("2_missing", pd.DataFrame())
_m3     = by_cnt.get("3plus_missing", pd.DataFrame())

# Core metrics
total_plan  = int(cms["Plan_Qty"].sum())
total_cms   = int(cms["Complete_Match_Set_Qty"].sum())
total_po    = int(cms["Max_Buildable_With_PO"].sum())
overall_pct = round(total_cms / total_plan * 100, 1) if total_plan else 0
loss_pct    = round(100 - overall_pct, 1)
n_ready     = len(cms[cms["Status"]=="READY"])
n_partial   = len(cms[cms["Status"]=="PARTIAL"])
n_blocked   = len(cms[cms["Status"]=="BLOCKED"])
n_models    = len(cms)
n_1miss     = cms["Missing_Count"].eq(1).sum()
n_2miss     = cms["Missing_Count"].eq(2).sum()
n_3miss     = cms["Missing_Count"].ge(3).sum()
recovery_units = int(cms[cms["Missing_Count"]==1]["Plan_Qty"].sum())

ovr_color = "#e74c3c" if overall_pct<50 else "#e67e22" if overall_pct<75 else "#f39c12" if overall_pct<90 else "#27ae60"

# Data quality notice (subtle)
if msgs:
    with st.expander("⚠️ Data Quality Notices", expanded=False):
        for m in msgs: st.markdown(m)

# ═════════════════════════════════════════════════════════════
# PAGE 1 — EXECUTIVE SUMMARY  (Executive Briefing redesign)
# ═════════════════════════════════════════════════════════════
if PAGE == "Executive Summary":
    # Header
    st.markdown(f"""
    <div class="page-header">
      <div>
        <p class="page-header-title">🏠 Executive Briefing</p>
        <p class="page-header-sub">{n_models} models analyzed · {total_plan:,} units planned</p>
      </div>
      <span class="page-header-badge">Last updated: just now</span>
    </div>""", unsafe_allow_html=True)

    # ── Derived figures (read-only — no engine logic changed) ──
    blocked_units = int(cms[cms["Status"]=="BLOCKED"]["Plan_Qty"].sum())

    top_cat_row   = cat_sh.iloc[0] if not cat_sh.empty else None
    top_cat       = top_cat_row["Category"]          if top_cat_row is not None else "—"
    top_cat_models= int(top_cat_row["Affected_Models"]) if top_cat_row is not None else 0
    top_cat_units = int(top_cat_row["Total_Shortage_Qty"]) if top_cat_row is not None else 0
    top_cat_risk  = top_cat_row["Risk_Level"]         if top_cat_row is not None else "LOW"

    top_vend_row  = vend_sh[vend_sh["Vendor Name"]!="No Vendor on PO"].iloc[0] \
                    if not vend_sh.empty and (vend_sh["Vendor Name"]!="No Vendor on PO").any() else None
    top_vend_name = top_vend_row["Vendor Name"]        if top_vend_row is not None else "—"
    top_vend_m    = int(top_vend_row["Affected_Models"]) if top_vend_row is not None else 0

    no_vendor_row = vend_sh[vend_sh["Vendor Name"]=="No Vendor on PO"]
    no_vendor_n   = int(no_vendor_row["Missing_Components"].sum()) if not no_vendor_row.empty else 0

    # ════════════════════════════════════════════════════════
    # SECTION 1 — EXECUTIVE ALERT BOARD (4 cards only)
    # ════════════════════════════════════════════════════════
    sec("🚦 Executive Alert Board")

    a1, a2, a3, a4 = st.columns(4)
    with a1:
        st.markdown(f"""
        <div class="alert-card alert-card-red" style="flex-direction:column;align-items:flex-start;min-height:148px">
          <p class="alert-title alert-title-red" style="font-size:1rem">🚨 Production Status</p>
          <p style="font-size:1.7rem;font-weight:800;color:#c0392b;margin:.3rem 0 0 0">{overall_pct}%</p>
          <p class="alert-text">Readiness · {blocked_units:,} units blocked</p>
        </div>""", unsafe_allow_html=True)
    with a2:
        st.markdown(f"""
        <div class="alert-card alert-card-orange" style="flex-direction:column;align-items:flex-start;min-height:148px">
          <p class="alert-title alert-title-orange" style="font-size:1rem">⚠️ Biggest Blocker</p>
          <p style="font-size:1.3rem;font-weight:800;color:#d35400;margin:.3rem 0 0 0">{top_cat}</p>
          <p class="alert-text">{top_cat_models} models affected · {top_cat_units:,} units impacted</p>
        </div>""", unsafe_allow_html=True)
    with a3:
        st.markdown(f"""
        <div class="alert-card alert-card-blue" style="flex-direction:column;align-items:flex-start;min-height:148px">
          <p class="alert-title alert-title-blue" style="font-size:1rem">🎯 Quick Recovery</p>
          <p style="font-size:1.7rem;font-weight:800;color:#1a5276;margin:.3rem 0 0 0">{n_1miss} Models</p>
          <p class="alert-text">Can be unlocked · {recovery_units:,} units recovery potential</p>
        </div>""", unsafe_allow_html=True)
    with a4:
        style4 = "red" if no_vendor_n > 0 else "green"
        title4 = "alert-title-red" if no_vendor_n > 0 else "alert-title-green"
        col4   = "#c0392b" if no_vendor_n > 0 else "#1e8449"
        st.markdown(f"""
        <div class="alert-card alert-card-{style4}" style="flex-direction:column;align-items:flex-start;min-height:148px">
          <p class="alert-title {title4}" style="font-size:1rem">🚚 Procurement Attention</p>
          <p style="font-size:1.7rem;font-weight:800;color:{col4};margin:.3rem 0 0 0">{no_vendor_n}</p>
          <p class="alert-text">Components have no vendor / no PO coverage</p>
        </div>""", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════
    # SECTION 2 — MANAGEMENT ACTION CENTER
    # ════════════════════════════════════════════════════════
    sec("✅ Management Action Center", "Top 3 actions to take today")

    act1, act2, act3 = st.columns(3)
    with act1:
        st.markdown(f"""
        <div class="model-card model-card-red">
          <p style="font-size:.7rem;color:#94a3b8;font-weight:700;letter-spacing:.5px">ACTION 1</p>
          <p class="model-name" style="font-size:1rem">Resolve {top_cat} Shortages</p>
          <p class="model-meta">Impact:</p>
          <p class="model-comp">📦 {top_cat_models} Models</p>
          <p class="model-comp">📈 {top_cat_units:,} Units</p>
        </div>""", unsafe_allow_html=True)
    with act2:
        st.markdown(f"""
        <div class="model-card model-card-orange">
          <p style="font-size:.7rem;color:#94a3b8;font-weight:700;letter-spacing:.5px">ACTION 2</p>
          <p class="model-name" style="font-size:1rem">Follow Up Critical Vendor</p>
          <p class="model-meta">Vendor:</p>
          <p class="model-comp">🏭 {top_vend_name}</p>
          <p class="model-comp">📦 {top_vend_m} Models Impacted</p>
        </div>""", unsafe_allow_html=True)
    with act3:
        st.markdown(f"""
        <div class="model-card model-card-blue">
          <p style="font-size:.7rem;color:#94a3b8;font-weight:700;letter-spacing:.5px">ACTION 3</p>
          <p class="model-name" style="font-size:1rem">Create PO for Uncovered Components</p>
          <p class="model-meta">Potential Recovery:</p>
          <p class="model-comp">⚡ {recovery_units:,} Units</p>
        </div>""", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════
    # SECTION 3 — BUSINESS IMPACT SUMMARY
    # ════════════════════════════════════════════════════════
    sec("📐 Business Impact Summary")
    st.markdown(
        '<div class="kpi-strip">' +
        kpi_html(f"{total_plan:,}",     "PLANNED UNITS",       "#1a2340") +
        kpi_html(f"{total_cms:,}",      "BUILDABLE UNITS",     "#27ae60") +
        kpi_html(f"{blocked_units:,}",  "BLOCKED UNITS",       "#e74c3c") +
        kpi_html(f"{recovery_units:,}", "RECOVERY OPPORTUNITY","#3b5bdb") +
        kpi_html(f"{n_blocked}",        "CRITICAL MODELS",     "#e74c3c", f"of {n_models} total") +
        '</div>', unsafe_allow_html=True
    )

    # ════════════════════════════════════════════════════════
    # SECTION 4 — ROOT CAUSE ANALYSIS  (Top 5 categories)
    # ════════════════════════════════════════════════════════
    sec("🔎 Root Cause Analysis", "Top 5 categories driving production shortage")

    if not cat_sh.empty:
        top5 = cat_sh.head(5).reset_index(drop=True)
        rows_html = ""
        for i, r in top5.iterrows():
            c = RC.get(r["Risk_Level"], "#94a3b8")
            rows_html += (
                "<tr>"
                f'<td class="rank-num">{i+1}</td>'
                f'<td style="font-weight:700">{r["Category"]}</td>'
                f'<td>{int(r["Affected_Models"])} models</td>'
                f'<td>{int(r["Total_Shortage_Qty"]):,} units</td>'
                f'<td><span class="badge" style="background:{c}1a;color:{c};border:1px solid {c}55">{r["Risk_Level"]}</span></td>'
                "</tr>"
            )
        table_html = (
            '<table class="rank-table">'
            "<tr><th>#</th><th>Root Cause</th><th>Affected Models</th><th>Impacted Units</th><th>Risk Level</th></tr>"
            f"{rows_html}"
            "</table>"
        )
        st.markdown(table_html, unsafe_allow_html=True)
    else:
        st.success("✅ No category-level shortages detected.")

    # ════════════════════════════════════════════════════════
    # SECTION 5 — RECOVERY OPPORTUNITY SIMULATION
    # ════════════════════════════════════════════════════════
    sec("📈 Recovery Opportunity", '"If We Fix This Today"')

    if top_cat_row is not None and not detail.empty:
        # Simulate: remove shortage attributable to the top blocking category
        # (read-only simulation — does not modify any engine state)
        models_in_cat = set(detail[detail["Category"] == top_cat]["Model"].unique())
        sim_cms = 0
        for _, row in cms.iterrows():
            if row["Model"] in models_in_cat:
                # assume top-category shortage resolved → model becomes fully buildable
                # capped by plan qty, conservative estimate
                sim_cms += row["Plan_Qty"]
            else:
                sim_cms += row["Complete_Match_Set_Qty"]
        sim_cms = min(sim_cms, total_plan)
        sim_pct = round(sim_cms / total_plan * 100, 1) if total_plan else 0

        st.markdown(f"""
        <div class="alert-card alert-card-green" style="align-items:center;gap:1.5rem">
          <div style="flex:1">
            <p class="alert-title alert-title-green" style="font-size:1rem;margin-bottom:.4rem">
              If {top_cat} Shortage Is Resolved
            </p>
            <p class="alert-text">Production readiness could rise from current level to the projected recovery level below.</p>
          </div>
          <div style="display:flex;align-items:center;gap:1rem;min-width:320px">
            <div style="text-align:center">
              <p style="font-size:.7rem;color:#94a3b8;margin:0">CURRENT</p>
              <p style="font-size:1.8rem;font-weight:800;color:#c0392b;margin:0">{overall_pct}%</p>
            </div>
            <div style="font-size:1.6rem;color:#94a3b8">→</div>
            <div style="text-align:center">
              <p style="font-size:.7rem;color:#94a3b8;margin:0">PROJECTED</p>
              <p style="font-size:1.8rem;font-weight:800;color:#1e8449;margin:0">{sim_pct}%</p>
            </div>
          </div>
        </div>""", unsafe_allow_html=True)
    else:
        st.info("No root-cause category available for simulation.")


# ═════════════════════════════════════════════════════════════
# PAGE 2 — PRODUCTION READINESS
# ═════════════════════════════════════════════════════════════
elif PAGE == "Production Readiness":
    st.markdown(f"""
    <div class="page-header">
      <div><p class="page-header-title">📊 Production Readiness</p>
      <p class="page-header-sub">Model-level readiness analysis & recovery opportunities</p></div>
    </div>""", unsafe_allow_html=True)

    # KPI row
    st.markdown(
        '<div class="kpi-strip">' +
        kpi_html(f"{n_ready}",   "FULLY READY",    "#27ae60") +
        kpi_html(f"{n_partial}", "PARTIAL",         "#f39c12") +
        kpi_html(f"{n_blocked}", "BLOCKED",         "#e74c3c") +
        kpi_html(f"{n_1miss}",   "1 MISSING",       "#3b5bdb") +
        kpi_html(f"{n_2miss}",   "2 MISSING",       "#e67e22") +
        kpi_html(f"{n_3miss}",   "3+ MISSING",      "#e74c3c") +
        '</div>', unsafe_allow_html=True
    )

    # ── QUICK WIN Section ─────────────────────────────────────
    sec("⚡ Quick Win Models — 1 Component Away from Production",
        f"{n_1miss} models need just 1 component. Resolving these unlocks up to {recovery_units:,} units.")

    if not _m1.empty:
        _po_vendor = po.groupby("Item Code")["Vendor Name"].first().to_dict() if not po.empty else {}
        _qw_rows = []
        for model, grp in _m1.groupby("Model"):
            row = grp.iloc[0]
            plan_q = int(cms[cms["Model"]==model]["Plan_Qty"].values[0]) if model in cms["Model"].values else 0
            _qw_rows.append({
                "Model": model,
                "Plan Qty": plan_q,
                "Missing Component": row["Component"],
                "Category": row["Category"],
                "Missing Qty": int(row["Shortage_Qty"]),
                "Vendor": _po_vendor.get(row["Component"], "—"),
                "Uncovered": int(row["Uncovered"]),
            })
        _qw_df = pd.DataFrame(_qw_rows).sort_values("Plan Qty", ascending=False)

        # Model cards
        st.markdown('<div class="model-grid">', unsafe_allow_html=True)
        for _, r in _qw_df.iterrows():
            pct = round((r["Plan Qty"] - r["Missing Qty"]) / r["Plan Qty"] * 100, 0) if r["Plan Qty"] else 0
            st.markdown(f"""
            <div class="model-card model-card-blue">
              <p class="model-name">⚡ {r["Model"]}</p>
              <p class="model-meta">Plan: <b>{r["Plan Qty"]:,} units</b> · Category: {r["Category"]}</p>
              <p class="model-comp">🔩 Missing: {r["Missing Component"]}</p>
              <p class="model-meta">Shortage: {r["Missing Qty"]:,} · Vendor: {r["Vendor"]}</p>
              <div class="prog-wrap" style="margin-top:.4rem">
                <div class="prog-fill" style="width:{pct}%;background:#3b5bdb"></div>
              </div>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            st.download_button("📥 Download Quick Win List", _qw_df.to_csv(index=False), "quick_wins.csv", "text/csv")

    # ── Missing Count Sections ─────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    _t1, _t2, _t3 = st.tabs([
        f"⚡ 1 Missing · {n_1miss} models",
        f"🔶 2 Missing · {n_2miss} models",
        f"🚨 3+ Missing · {n_3miss} models",
    ])

    def _missing_section(df_detail, label):
        if df_detail.empty:
            st.success(f"✅ No models in this group.")
            return
        _po_vendor = po.groupby("Item Code")["Vendor Name"].first().to_dict() if not po.empty else {}
        models = sorted(df_detail["Model"].unique())

        agg = df_detail.groupby(["Component","Category"]).agg(
            Models=("Model","nunique"),
            Shortage=("Shortage_Qty","sum"),
            Uncovered=("Uncovered","sum"),
        ).reset_index().sort_values("Shortage", ascending=False)
        agg["Vendor"] = agg["Component"].map(_po_vendor).fillna("—")

        c1, c2, c3 = st.columns(3)
        c1.metric(f"Models", len(models))
        c2.metric("Total Plan Impact", f"{df_detail.drop_duplicates('Model')['Plan_Qty'].sum():,.0f} units")
        c3.metric("Unique Components", agg["Component"].nunique())

        col_a, col_b = st.columns([2,3])
        with col_a:
            fig = px.bar(agg.head(12).sort_values("Shortage"),
                         x="Shortage", y="Component", orientation="h",
                         color="Category", text="Shortage",
                         title=f"Top Shortage Components ({label})")
            fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
            plotly_clean(fig, height=max(300, len(agg.head(12))*32))
            st.plotly_chart(fig, width="stretch")
        with col_b:
            st.dataframe(
                agg[["Component","Category","Vendor","Models","Shortage","Uncovered"]].rename(columns={
                    "Shortage":"Missing Qty","Uncovered":"Uncovered Qty","Models":"Models Affected"
                }),
                width="stretch", height=min(400, (len(agg)+1)*38+50)
            )
        st.download_button(f"📥 Download {label}", agg.to_csv(index=False), f"missing_{label}.csv","text/csv")

    with _t1: _missing_section(_m1, "1_missing")
    with _t2: _missing_section(_m2, "2_missing")
    with _t3: _missing_section(_m3, "3plus_missing")

    # ── Advanced Search Table ─────────────────────────────────
    sec("🔍 Model Search & Filter")
    fa, fb2, fc, fd = st.columns(4)
    with fa: _search  = st.text_input("🔎 Model Search", "", placeholder="Type model name...")
    with fb2: _status = st.multiselect("Status", sorted(cms["Status"].unique()), default=list(cms["Status"].unique()))
    with fc: _risk   = st.multiselect("Risk", sorted(cms["Risk_Level"].unique()), default=list(cms["Risk_Level"].unique()))
    with fd: _nmiss  = st.multiselect("# Missing", sorted(cms["Missing_Count"].unique()), default=list(cms["Missing_Count"].unique()))

    _cms_f = cms.copy()
    if _search:  _cms_f = _cms_f[_cms_f["Model"].str.contains(_search, case=False, na=False)]
    if _status:  _cms_f = _cms_f[_cms_f["Status"].isin(_status)]
    if _risk:    _cms_f = _cms_f[_cms_f["Risk_Level"].isin(_risk)]
    if _nmiss:   _cms_f = _cms_f[_cms_f["Missing_Count"].isin(_nmiss)]

    st.caption(f"{len(_cms_f)} of {len(cms)} models")
    disp = _cms_f[[
        "Model","Plan_Qty","Complete_Match_Set_Qty","Max_Buildable_With_PO",
        "Readiness_Pct","Missing_Count","Limiting_Category","Limiting_Component","Status","Risk_Level"
    ]].rename(columns={
        "Plan_Qty":"Plan","Complete_Match_Set_Qty":"Buildable Now","Max_Buildable_With_PO":"w/ PO",
        "Readiness_Pct":"Ready %","Missing_Count":"Missing","Limiting_Category":"Block Cat",
        "Limiting_Component":"Block Comp","Risk_Level":"Risk",
    }).sort_values("Ready %")
    st.dataframe(disp, width="stretch", height=440)
    st.download_button("📥 Download", _cms_f.to_csv(index=False), "readiness_filtered.csv","text/csv")


# ═════════════════════════════════════════════════════════════
# PAGE 3 — COMPONENT INTELLIGENCE
# ═════════════════════════════════════════════════════════════
elif PAGE == "Component Intelligence":
    st.markdown("""
    <div class="page-header">
      <div><p class="page-header-title">⚙️ Component Intelligence</p>
      <p class="page-header-sub">Top blocking components, category impact, critical material list</p></div>
    </div>""", unsafe_allow_html=True)

    if detail.empty:
        st.success("✅ No component shortages.")
        st.stop()

    # KPIs
    n_short_comps = detail["Component"].nunique()
    n_uncov = detail[detail["Uncovered"]>0]["Component"].nunique()
    total_short = detail["Shortage_Qty"].sum()
    n_zero_stock = len(bl[bl["Current_Stock"]==0]) if not bl.empty else 0

    st.markdown(
        '<div class="kpi-strip">' +
        kpi_html(f"{n_short_comps}", "SHORT COMPONENTS",   "#e74c3c") +
        kpi_html(f"{n_uncov}",       "NO PO COVERAGE",     "#e74c3c") +
        kpi_html(f"{total_short:,.0f}", "TOTAL SHORTAGE",  "#e67e22") +
        kpi_html(f"{n_zero_stock}",  "ZERO STOCK",         "#e74c3c") +
        '</div>', unsafe_allow_html=True
    )

    # ── Top Blocking Components ──────────────────────────────
    sec("🔩 Top Blocking Components — by Models Affected")

    comp_impact = detail.groupby(["Component","Category"]).agg(
        Models_Affected=("Model","nunique"),
        Total_Shortage=("Shortage_Qty","sum"),
        Uncovered=("Uncovered","sum"),
    ).reset_index().sort_values("Models_Affected", ascending=False)

    def _crisk(r):
        if r["Models_Affected"]>=5 or r["Uncovered"]>10000: return "CRITICAL"
        if r["Models_Affected"]>=3 or r["Uncovered"]>5000:  return "HIGH"
        if r["Models_Affected"]>=2: return "MEDIUM"
        return "LOW"
    comp_impact["Risk"] = comp_impact.apply(_crisk, axis=1)

    ca, cb = st.columns([3,2])
    with ca:
        _top_c = comp_impact.head(15)
        fig_c = px.bar(_top_c.sort_values("Models_Affected"),
                       x="Models_Affected", y="Component", orientation="h",
                       color="Risk", color_discrete_map=RC, text="Models_Affected",
                       hover_data=["Category","Total_Shortage","Uncovered"],
                       title="Components Blocking Maximum Models")
        fig_c.update_traces(texttemplate="%{text} models", textposition="outside")
        plotly_clean(fig_c, height=max(380, len(_top_c)*34))
        st.plotly_chart(fig_c, width="stretch")
    with cb:
        st.dataframe(
            comp_impact.head(20).rename(columns={
                "Models_Affected":"Models","Total_Shortage":"Shortage","Uncovered":"Uncovered"
            }),
            width="stretch", height=420
        )

    # ── Category Impact ──────────────────────────────────────
    sec("📦 Category-wise Shortage Impact", "Ranked by models affected — dynamically generated from your BOM")

    if not cat_sh.empty:
        col1, col2 = st.columns(2)
        with col1:
            fig_cat = px.bar(cat_sh, x="Category", y="Affected_Models",
                             color="Risk_Level", color_discrete_map=RC,
                             text="Affected_Models", title="Models Affected per Category")
            fig_cat.update_traces(textposition="outside")
            plotly_clean(fig_cat, height=350)
            st.plotly_chart(fig_cat, width="stretch")
        with col2:
            fig_qty = px.bar(cat_sh.sort_values("Total_Shortage_Qty", ascending=False),
                             x="Category", y="Total_Shortage_Qty",
                             color="Category", title="Total Shortage Qty by Category",
                             text="Total_Shortage_Qty")
            fig_qty.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
            plotly_clean(fig_qty, height=350)
            st.plotly_chart(fig_qty, width="stretch")

        # Treemap
        tree = detail.groupby(["Category","Component"])["Shortage_Qty"].sum().reset_index()
        fig_tree = px.treemap(tree, path=["Category","Component"], values="Shortage_Qty",
                              color="Shortage_Qty",
                              color_continuous_scale=["#fef9e7","#f39c12","#e74c3c"],
                              title="Shortage Treemap — Category → Component (size = shortage qty)")
        fig_tree.update_layout(height=420, paper_bgcolor="rgba(0,0,0,0)",
                                font=dict(color="#374151"), margin=dict(l=5,r=5,t=40,b=5))
        st.plotly_chart(fig_tree, width="stretch")

        sec("Category Ranking Table")
        st.dataframe(
            cat_sh.rename(columns={
                "Shortage_Components":"Components","Total_Shortage_Qty":"Shortage Qty",
                "Affected_Models":"Models","Total_Uncovered":"Uncovered",
                "PO_Coverage_Pct":"PO Cover %","Impact_Rank":"Rank","Risk_Level":"Risk"
            }),
            width="stretch", height=300
        )

    # ── Critical Material List ────────────────────────────────
    sec("🚨 Critical Material List", "Components with zero stock and no PO coverage")
    _crit = comp_impact[comp_impact["Risk"]=="CRITICAL"]
    if _crit.empty:
        st.success("✅ No critical component blockers.")
    else:
        st.dataframe(
            _crit.rename(columns={"Models_Affected":"Models","Total_Shortage":"Shortage","Uncovered":"Uncovered"}),
            width="stretch", height=300
        )
    st.download_button("📥 Download Component Report", comp_impact.to_csv(index=False), "components.csv","text/csv")


# ═════════════════════════════════════════════════════════════
# PAGE 4 — VENDOR INTELLIGENCE
# ═════════════════════════════════════════════════════════════
elif PAGE == "Vendor Intelligence":
    st.markdown("""
    <div class="page-header">
      <div><p class="page-header-title">🏭 Vendor Intelligence</p>
      <p class="page-header-sub">Vendor risk ranking, delay analysis, production impact</p></div>
    </div>""", unsafe_allow_html=True)

    if vend_sh.empty:
        st.info("No vendor shortage data available.")
        st.stop()

    n_crit_v = len(vend_sh[vend_sh["Risk_Level"].isin(["CRITICAL","HIGH"])])
    st.markdown(
        '<div class="kpi-strip">' +
        kpi_html(str(len(vend_sh)),   "TOTAL VENDORS",      "#1a2340") +
        kpi_html(str(n_crit_v),       "CRITICAL/HIGH RISK", "#e74c3c") +
        kpi_html(f"{vend_sh['Total_Shortage_Qty'].sum():,.0f}", "TOTAL SHORTAGE", "#e67e22") +
        kpi_html(f"{vend_sh['Total_Uncovered'].sum():,.0f}",    "UNCOVERED QTY",  "#e74c3c") +
        kpi_html(str(int(vend_sh["Overdue_Qty"].sum())),       "OVERDUE QTY",    "#e67e22") +
        '</div>', unsafe_allow_html=True
    )

    sec("🏆 Vendor Risk Ranking")
    va, vb = st.columns([3,2])
    with va:
        fig_vr = px.bar(vend_sh.head(15), x="Risk_Score", y="Vendor Name",
                        orientation="h", color="Risk_Level", color_discrete_map=RC,
                        text="Risk_Score",
                        hover_data=["Missing_Components","Affected_Models","Total_Uncovered"],
                        title="Vendor Risk Score (higher = more risk)")
        fig_vr.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        plotly_clean(fig_vr, height=max(380, min(len(vend_sh),15)*38))
        st.plotly_chart(fig_vr, width="stretch")
    with vb:
        st.dataframe(
            vend_sh.rename(columns={
                "Vendor Name":"Vendor","Missing_Components":"Missing Comps",
                "Total_Shortage_Qty":"Shortage","Affected_Models":"Models",
                "Total_Uncovered":"Uncovered","Risk_Score":"Score","Risk_Level":"Risk"
            }).head(20),
            width="stretch", height=420
        )

    sec("📊 Vendor Production Impact")
    vc1, vc2 = st.columns(2)
    with vc1:
        fig_vm = px.bar(vend_sh.sort_values("Affected_Models",ascending=False).head(12),
                        x="Vendor Name", y="Affected_Models",
                        color="Risk_Level", color_discrete_map=RC,
                        title="Models Blocked per Vendor", text="Affected_Models")
        fig_vm.update_traces(textposition="outside")
        fig_vm.update_layout(xaxis_tickangle=30)
        plotly_clean(fig_vm, height=360)
        st.plotly_chart(fig_vm, width="stretch")
    with vc2:
        fig_vu = px.bar(vend_sh.sort_values("Total_Uncovered",ascending=False).head(12),
                        x="Vendor Name", y="Total_Uncovered",
                        color="Risk_Level", color_discrete_map=RC,
                        title="Uncovered Shortage per Vendor", text="Total_Uncovered")
        fig_vu.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
        fig_vu.update_layout(xaxis_tickangle=30)
        plotly_clean(fig_vu, height=360)
        st.plotly_chart(fig_vu, width="stretch")

    sec("⏰ Vendor Delay Analysis")
    if not po.empty and "Is_Overdue" in po.columns:
        overdue_grp = po[po["Is_Overdue"]].groupby("Vendor Name").agg(
            Overdue_Lines=("Ponum","count"),
            Overdue_Qty=("PO Pending","sum"),
        ).reset_index().sort_values("Overdue_Qty", ascending=False)
        if not overdue_grp.empty:
            fig_od = px.bar(overdue_grp.head(12), x="Vendor Name", y="Overdue_Qty",
                            color="Vendor Name", title="Overdue PO Quantity by Vendor (Backlog)",
                            text="Overdue_Qty")
            fig_od.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
            fig_od.update_layout(xaxis_tickangle=30, showlegend=False)
            plotly_clean(fig_od, height=340)
            st.plotly_chart(fig_od, width="stretch")

    sec("Recovery Opportunities")
    _no_vendor = vend_sh[vend_sh["Vendor Name"]=="No Vendor on PO"]
    if not _no_vendor.empty:
        st.warning(f"⚠️ {_no_vendor['Missing_Components'].sum():.0f} missing components have NO vendor on PO — these need immediate new PO creation.")
    st.dataframe(vend_sh.rename(columns={
        "Vendor Name":"Vendor","Missing_Components":"Missing Comps",
        "Affected_Models":"Models","Total_Uncovered":"Uncovered",
        "Overdue_PO_Lines":"Overdue POs","Risk_Score":"Score","Risk_Level":"Risk"
    }), width="stretch", height=300)
    st.download_button("📥 Download Vendor Report", vend_sh.to_csv(index=False),"vendor_risk.csv","text/csv")


# ═════════════════════════════════════════════════════════════
# PAGE 5 — PO & PROCUREMENT
# ═════════════════════════════════════════════════════════════
elif PAGE == "PO & Procurement":
    st.markdown("""
    <div class="page-header">
      <div><p class="page-header-title">📋 PO & Procurement</p>
      <p class="page-header-sub">Decision-ready view of blocking POs, vendor actions, and recovery opportunity</p></div>
    </div>""", unsafe_allow_html=True)

    # Pre-compute shared values used across sections (presentation-layer only,
    # no changes to underlying analytics functions)
    _pi_blocking = pi[pi["Impact_Level"].isin(["CRITICAL","HIGH"])] if not pi.empty else pd.DataFrame()
    _vend_critical = vend_sh[vend_sh["Risk_Level"]=="CRITICAL"] if not vend_sh.empty else pd.DataFrame()
    _models_at_risk = cms[cms["Status"]!="READY"]["Model"].nunique() if not cms.empty else 0
    _recovery_opportunity = int(cms[cms["Missing_Count"]==1]["Plan_Qty"].sum()) if not cms.empty else 0

    # ══════════════════════════════════════════════════════
    # 1. PROCUREMENT EXECUTIVE SUMMARY
    # ══════════════════════════════════════════════════════
    st.markdown(
        '<div class="kpi-strip">' +
        kpi_html(str(len(_pi_blocking)), "PRODUCTION BLOCKING POs", "#e74c3c", "Critical + High impact") +
        kpi_html(str(len(_vend_critical)), "CRITICAL VENDORS", "#e67e22", "Immediate follow-up needed") +
        kpi_html(str(_models_at_risk), "MODELS AT RISK", "#f39c12", "Not yet fully ready") +
        kpi_html(f"{_recovery_opportunity:,}", "UNITS RECOVERABLE", "#27ae60", "If 1-component gaps close") +
        '</div>', unsafe_allow_html=True
    )

    # ══════════════════════════════════════════════════════
    # 2. TOP 10 PRODUCTION BLOCKING POs
    # ══════════════════════════════════════════════════════
    sec("🚨 Top 10 Production Blocking POs", "Ranked by production impact — primary table for action")

    if not _pi_blocking.empty:
        _top_po = _pi_blocking.sort_values(
            ["Affected_Models","Total_Pending"], ascending=False
        ).head(10).copy()

        # Recovery potential = pending qty capped contribution to affected models' plan
        _plan_map_po = dict(zip(plan["Style"], plan["Plan_Qty"])) if not plan.empty else {}

        st.dataframe(_top_po.rename(columns={
            "PO_Number":"PO Number","Vendor":"Vendor","Affected_Models":"Affected Models",
            "Categories":"Affected Categories","Total_Pending":"Pending Qty",
            "Impact_Level":"Risk Level"
        })[["PO Number","Vendor","Affected Models","Affected Categories",
            "Pending Qty","Risk Level"]], width="stretch", height=380)
    else:
        st.success("✅ No critical or high-impact POs currently blocking production.")

    st.markdown("---")

    # ══════════════════════════════════════════════════════
    # 3. VENDOR ACTION CENTER
    # ══════════════════════════════════════════════════════
    sec("🏭 Vendor Action Center", "Who to contact today, ranked by impact")

    if not vend_sh.empty:
        _vac = vend_sh.copy()

        def _vendor_action(row):
            if row["Risk_Level"] == "CRITICAL" and row["Overdue_PO_Lines"] > 0:
                return "📞 CALL TODAY"
            if row["Risk_Level"] == "CRITICAL":
                return "🚀 EXPEDITE DELIVERY"
            if row["Risk_Level"] == "HIGH":
                return "📋 FOLLOW UP"
            return "👀 MONITOR"

        _vac["Recommended Action"] = _vac.apply(_vendor_action, axis=1)
        _vac = _vac.sort_values(["Affected_Models","Total_Uncovered"], ascending=False).head(15)

        st.dataframe(_vac.rename(columns={
            "Vendor Name":"Vendor","Affected_Models":"Models Impacted",
            "Total_Shortage_Qty":"Pending Qty","Overdue_PO_Lines":"Critical PO Count"
        })[["Vendor","Models Impacted","Pending Qty","Critical PO Count","Recommended Action"]],
        width="stretch", height=420)
    else:
        st.info("No vendor shortage data available.")

    st.markdown("---")

    # ══════════════════════════════════════════════════════
    # 4. UNCOVERED SHORTAGES
    # ══════════════════════════════════════════════════════
    sec("🆘 Uncovered Shortages", "No stock, no PO coverage, no vendor assigned — highest procurement priority")

    if not detail.empty:
        _uncovered = detail[(detail["PO_Pending"]==0) & (detail["Uncovered"]>0)].copy()

        if not _uncovered.empty:
            _agg_unc = _uncovered.groupby(["Component","Category"]).agg(
                Models_Affected=("Model","nunique"),
                Missing_Qty=("Uncovered","sum"),
            ).reset_index()

            def _unc_risk(row):
                if row["Models_Affected"] >= 3: return "CRITICAL"
                if row["Models_Affected"] >= 2: return "HIGH"
                return "MEDIUM"
            _agg_unc["Risk Level"] = _agg_unc.apply(_unc_risk, axis=1)
            _agg_unc["Required Action"] = "🚨 Create new PO — no vendor coverage"
            _agg_unc = _agg_unc.sort_values("Models_Affected", ascending=False)

            st.dataframe(_agg_unc.rename(columns={
                "Models_Affected":"Models Affected","Missing_Qty":"Missing Qty"
            })[["Component","Category","Models Affected","Missing Qty",
                "Risk Level","Required Action"]], width="stretch", height=380)

            st.download_button("📥 Download Uncovered Shortages",
                _agg_unc.to_csv(index=False), "uncovered_shortages.csv", "text/csv")
        else:
            st.success("✅ All shortages currently have some PO coverage.")
    else:
        st.info("No shortage detail available.")

    st.markdown("---")

    # ══════════════════════════════════════════════════════
    # 5. PROCUREMENT PRIORITY MATRIX  (existing pr data/logic, presentation only)
    # ══════════════════════════════════════════════════════
    sec("🛒 Procurement Priority Matrix")

    if not pr.empty:
        n_pcrit = len(pr[pr["Priority"]=="CRITICAL"])
        n_phigh = len(pr[pr["Priority"]=="HIGH"])
        n_pmed  = len(pr[pr["Priority"]=="MEDIUM"])
        n_plow  = len(pr[pr["Priority"]=="LOW"])

        _units_crit = int(pr[pr["Priority"]=="CRITICAL"]["Total_Shortage"].sum())
        _units_high = int(pr[pr["Priority"]=="HIGH"]["Total_Shortage"].sum())
        _units_med  = int(pr[pr["Priority"]=="MEDIUM"]["Total_Shortage"].sum())
        _units_low  = int(pr[pr["Priority"]=="LOW"]["Total_Shortage"].sum())

        _models_crit = pr[pr["Priority"]=="CRITICAL"]["Models_Affected"].sum()
        _models_high = pr[pr["Priority"]=="HIGH"]["Models_Affected"].sum()
        _models_med  = pr[pr["Priority"]=="MEDIUM"]["Models_Affected"].sum()
        _models_low  = pr[pr["Priority"]=="LOW"]["Models_Affected"].sum()

        st.markdown(
            '<div class="kpi-strip">' +
            kpi_html(str(n_pcrit), "🚨 CRITICAL", "#e74c3c", f"{_models_crit} models · {_units_crit:,} units") +
            kpi_html(str(n_phigh), "⚠️ HIGH",     "#e67e22", f"{_models_high} models · {_units_high:,} units") +
            kpi_html(str(n_pmed),  "📋 MEDIUM",   "#f39c12", f"{_models_med} models · {_units_med:,} units") +
            kpi_html(str(n_plow),  "✅ LOW",      "#27ae60", f"{_models_low} models · {_units_low:,} units") +
            '</div>', unsafe_allow_html=True
        )

        pri_sel = st.radio("Filter:", ["All","CRITICAL","HIGH","MEDIUM","LOW"], horizontal=True)
        pr_v = pr if pri_sel=="All" else pr[pr["Priority"]==pri_sel]

        st.dataframe(pr_v[[
            "Component","Category","Priority","Models_Affected",
            "Total_Shortage","Total_Available","Total_PO_Coverage","Uncovered","Action"
        ]].rename(columns={
            "Models_Affected":"Models","Total_Shortage":"Shortage",
            "Total_Available":"Available","Total_PO_Coverage":"PO Cover","Action":"Action Required"
        }), width="stretch", height=420)

        st.download_button("📥 Download Procurement Plan", pr_v.to_csv(index=False), "procurement.csv", "text/csv")

    st.markdown("---")

    # ══════════════════════════════════════════════════════
    # 6. RECOVERY OPPORTUNITY SIMULATOR
    # ══════════════════════════════════════════════════════
    sec("📈 Recovery Opportunity Simulator", "Projected readiness impact if top critical POs arrive")

    if not _pi_blocking.empty:
        _sim_sorted = _pi_blocking.sort_values("Affected_Models", ascending=False)

        def _simulate(top_n):
            _top = _sim_sorted.head(top_n)
            _models_unblocked = _top["Affected_Models"].sum()
            _units_recoverable = int(_top["Total_Pending"].sum())
            _new_pct = round(min(100, overall_pct + (_units_recoverable / total_plan * 100 if total_plan else 0)), 1)
            return _new_pct, _units_recoverable, _models_unblocked

        _sim_cols = st.columns(2)
        for _col, _n in zip(_sim_cols, [5, 10]):
            _new_pct, _units_rec, _models_unb = _simulate(_n)
            with _col:
                st.markdown(f"""
                <div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;
                            padding:1.2rem 1.4rem;box-shadow:0 1px 4px rgba(0,0,0,.04)">
                  <p style="font-weight:700;color:#1a2340;margin:0 0 .6rem 0">
                    If Top {_n} Critical POs Arrive</p>
                  <p style="font-size:.8rem;color:#64748b;margin:.2rem 0">Production Readiness</p>
                  <p style="font-size:1.3rem;font-weight:800;color:#27ae60;margin:0 0 .5rem 0">
                    {overall_pct}% → {_new_pct}%</p>
                  <p style="font-size:.8rem;color:#64748b;margin:.2rem 0">Units Recoverable</p>
                  <p style="font-size:1.1rem;font-weight:700;color:#1a2340;margin:0 0 .5rem 0">
                    +{_units_rec:,}</p>
                  <p style="font-size:.8rem;color:#64748b;margin:.2rem 0">Models Unblocked</p>
                  <p style="font-size:1.1rem;font-weight:700;color:#1a2340;margin:0">
                    +{_models_unb}</p>
                </div>""", unsafe_allow_html=True)
    else:
        st.info("No critical PO data available to simulate.")

    st.markdown("---")

    # ══════════════════════════════════════════════════════
    # 7. TODAY'S PROCUREMENT ACTIONS
    # ══════════════════════════════════════════════════════
    sec("✅ Today's Procurement Actions", "Top 5 actions generated from current data")

    _actions = []
    if not _pi_blocking.empty:
        for _, r in _pi_blocking.sort_values("Affected_Models", ascending=False).head(3).iterrows():
            verb = "Follow up overdue" if r["Is_Overdue"] else "Follow up"
            _actions.append(f"{verb} PO **{r['PO_Number']}** with **{r['Vendor']}** — blocking {r['Affected_Models']} models")
    if not _vend_critical.empty:
        _top_v = _vend_critical.sort_values("Affected_Models", ascending=False).iloc[0]
        _actions.append(f"Expedite deliveries from **{_top_v['Vendor Name']}** — highest risk vendor, {_top_v['Affected_Models']} models affected")
    if not detail.empty:
        _unc_check = detail[(detail["PO_Pending"]==0) & (detail["Uncovered"]>0)]
        if not _unc_check.empty:
            _top_unc = _unc_check.groupby("Component")["Model"].nunique().idxmax()
            _actions.append(f"Create new PO for **{_top_unc}** — no vendor coverage exists")

    _actions = _actions[:5]
    if _actions:
        for i, a in enumerate(_actions, 1):
            st.markdown(f"**{i}.** {a}")
    else:
        st.success("✅ No urgent procurement actions required today.")


# ═════════════════════════════════════════════════════════════
# PAGE 6 — AI ASSISTANT (dedicated, clean)
# ═════════════════════════════════════════════════════════════
elif PAGE == "AI Assistant":
    # AI page header
    st.markdown("""
    <div style="background:linear-gradient(135deg,#1a2340 0%,#243060 100%);
                border-radius:12px;padding:1.4rem 2rem;margin-bottom:1.5rem;
                display:flex;align-items:center;justify-content:space-between">
      <div>
        <h2 style="color:#fff;margin:0;font-size:1.4rem">🤖 AI Production Assistant</h2>
        <p style="color:#8899cc;margin:.2rem 0 0 0;font-size:.85rem">Ask any question about your production data in plain language</p>
      </div>
      <span style="background:rgba(59,91,219,.3);border:1px solid #3b5bdb;border-radius:20px;
                   padding:.3rem 1rem;color:#8aacff;font-size:.75rem">Powered by Claude AI</span>
    </div>""", unsafe_allow_html=True)

    # Build context (cached)
    @st.cache_data(show_spinner=False)
    def _ctx(fh):
        return build_data_context(cms, miss, cat_sh, vend_sh, bl, pi, pr, plan, po, insights)

    data_context = _ctx(hash(fb))

    # Session state
    if "ai_chat" not in st.session_state:
        st.session_state.ai_chat = []

    # ── One-click reports ─────────────────────────────────────
    st.markdown("**⚡ One-Click Reports**")
    oa, ob, oc, od = st.columns(4)
    quick_q = None
    with oa:
        if st.button("📊 Executive Summary", width="stretch", type="primary"):
            quick_q = "Generate a comprehensive executive summary of production readiness including overall status, top risks, blocked models, critical shortages, and recommended actions for management."
    with ob:
        if st.button("🚨 Critical Alerts", width="stretch"):
            quick_q = "List ALL critical issues: blocked models, zero-stock components, overdue POs, and highest-risk vendors. Format as an executive alert report."
    with oc:
        if st.button("🛒 Procurement Plan", width="stretch"):
            quick_q = "Generate a detailed procurement action plan. List all components that need immediate POs, ranked by urgency. Include component name, shortage quantity, affected models, and recommended action."
    with od:
        if st.button("⚡ Quick Wins", width="stretch"):
            quick_q = "Identify all quick win opportunities: models that need only 1 component to become production-ready. For each model show: model name, missing component, shortage quantity, vendor, and the action that would unlock production."

    st.markdown("---")

    # ── Question input ────────────────────────────────────────
    col_q, col_btn = st.columns([5,1])
    with col_q:
        user_q = st.text_input("💬 Ask a question", "",
                                placeholder="e.g. Which models are blocked? Which vendor has highest risk?",
                                label_visibility="collapsed")
    with col_btn:
        ask_btn = st.button("Ask →", type="primary", width="stretch")

    # ── Suggested questions ───────────────────────────────────
    st.markdown('<p style="font-size:.8rem;color:#64748b;margin:.5rem 0 .3rem 0"><b>💡 Suggested Questions</b></p>', unsafe_allow_html=True)
    sq_cols = st.columns(3)
    sq_clicked = None
    for i, sq in enumerate(SUGGESTED_QUESTIONS[:9]):
        with sq_cols[i % 3]:
            if st.button(sq, key=f"sq_{i}", width="stretch"):
                sq_clicked = sq

    # Determine active question
    active_q = None
    if ask_btn and user_q.strip():  active_q = user_q.strip()
    elif quick_q:                   active_q = quick_q
    elif sq_clicked:                active_q = sq_clicked

    # Handle question
    if active_q:
        with st.spinner("🤖 Analyzing production data..."):
            ai_resp = ask_ai_assistant(active_q, data_context)
        st.session_state.ai_chat.append({"q": active_q, "a": ai_resp})

    # ── Chat history ──────────────────────────────────────────
    if st.session_state.ai_chat:
        st.markdown("---")
        cl1, cl2 = st.columns([1,1])
        with cl1:
            if st.button("🗑️ Clear Chat"):
                st.session_state.ai_chat = []
                st.rerun()
        with cl2:
            chat_text = "\n\n".join(f"Q: {c['q']}\n\nA: {c['a']}" for c in st.session_state.ai_chat)
            st.download_button("📥 Download as Report", chat_text, "ai_report.txt","text/plain")

        for chat in reversed(st.session_state.ai_chat):
            st.markdown(f'<p class="chat-label chat-label-u">👤 YOU</p>', unsafe_allow_html=True)
            st.markdown(f'<div class="chat-user">{chat["q"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<p class="chat-label chat-label-a">🤖 AI ASSISTANT</p>', unsafe_allow_html=True)
            st.markdown(f'<div class="chat-ai">', unsafe_allow_html=True)
            st.markdown(chat["a"])
            st.markdown('</div><br>', unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="text-align:center;padding:2.5rem;background:#f8f9fc;
                    border-radius:12px;border:2px dashed #e2e8f0;margin-top:1rem">
          <div style="font-size:2.5rem">🤖</div>
          <p style="color:#94a3b8;margin:.5rem 0 0 0;font-size:.9rem">
            Click a suggested question above or type your own to start
          </p>
        </div>""", unsafe_allow_html=True)
