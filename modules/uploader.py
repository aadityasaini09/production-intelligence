# modules/uploader.py — Dynamic Excel Upload & Validation
# Zero hardcoded models, categories, or vendors

import pandas as pd
import numpy as np
import io
from datetime import datetime, timedelta

REQUIRED_SHEETS = {
    "Plan":  ["Style"],
    "BOM":   ["Assembly", "Component", "Uses"],
    "Stock": ["Component", "Stock"],
    "PO":    ["Vendor Name", "Ponum", "Item Code", "PO Pending", "Need By Month"],
}

def _excel_serial_to_date(serial):
    try:
        if pd.isna(serial): return None
        serial = float(serial)
        if serial > 59: serial -= 1
        return (datetime(1899, 12, 31) + timedelta(days=int(serial))).date()
    except:
        return None

def _parse_sheet(xl: pd.ExcelFile, sheet: str) -> pd.DataFrame:
    """Parse sheet, auto-detecting if real header is on row 0 or row 1."""
    df = xl.parse(sheet)
    df.columns = [str(c).strip() for c in df.columns]
    # If first data cell looks like a header keyword, re-parse with header=1
    if df.shape[0] > 0 and str(df.iloc[0, 0]).strip() in [
        "Style", "Assembly", "Component", "Vendor Name", "Item Code"
    ]:
        df = xl.parse(sheet, header=1)
        df.columns = [str(c).strip() for c in df.columns]
    return df

def load_excel(uploaded_file) -> tuple:
    try:
        xl = pd.ExcelFile(uploaded_file)
        return {s: _parse_sheet(xl, s) for s in xl.sheet_names}, None
    except Exception as e:
        return None, str(e)

def validate_sheets(sheets: dict) -> tuple:
    errors = []
    for sheet, req_cols in REQUIRED_SHEETS.items():
        if sheet not in sheets:
            errors.append(f"❌ Missing sheet: **{sheet}**")
            continue
        for col in req_cols:
            if col not in sheets[sheet].columns:
                errors.append(f"❌ **{sheet}**: missing column **{col}**")
    return len(errors) == 0, errors

# ── PREPROCESSORS ─────────────────────────────────────────────

def preprocess_plan(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["Style"]).copy()
    df["Style"] = df["Style"].astype(str).str.strip()
    df = df[df["Style"].str.len() > 0]

    # Month columns = anything that's not Style / Grand Total / Plan
    skip = {"Style", "Grand Total", "Plan", "nan"}
    month_cols = [c for c in df.columns if c not in skip and not c.startswith("Unnamed")]
    for c in month_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    if "Grand Total" in df.columns:
        df["Grand Total"] = pd.to_numeric(df["Grand Total"], errors="coerce").fillna(0)
        df["Plan_Qty"] = df["Grand Total"]
    else:
        df["Plan_Qty"] = df[month_cols].max(axis=1) if month_cols else 0

    df["Plan_Qty"] = df["Plan_Qty"].astype(int)
    return df[["Style", "Plan_Qty"] + month_cols].reset_index(drop=True)

def preprocess_bom(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["Assembly", "Component"]).copy()
    df["Assembly"]  = df["Assembly"].astype(str).str.strip()
    df["Component"] = df["Component"].astype(str).str.strip()
    df["Uses"]      = pd.to_numeric(df["Uses"], errors="coerce").fillna(1).astype(int)
    df["Category"]  = df.get("Category", pd.Series("Unknown", index=df.index)).astype(str).str.strip()
    df["Comp Description"] = df.get("Comp Description", pd.Series("", index=df.index)).fillna("").astype(str)
    return df[["Assembly", "Component", "Comp Description", "Uses", "Category"]].reset_index(drop=True)

def preprocess_stock(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["Component"]).copy()
    df["Component"] = df["Component"].astype(str).str.strip()
    df["Stock"]     = pd.to_numeric(df["Stock"], errors="coerce").fillna(0)
    return df.groupby("Component", as_index=False)["Stock"].sum()

def preprocess_po(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["Item Code"]).copy()
    df["Item Code"]     = df["Item Code"].astype(str).str.strip()
    df["Vendor Name"]   = df.get("Vendor Name", "Unknown").astype(str).str.strip()
    df["Ponum"]         = df.get("Ponum", "").astype(str).str.strip()
    df["PO Pending"]    = pd.to_numeric(df.get("PO Pending", 0), errors="coerce").fillna(0)
    df["Need By Month"] = df.get("Need By Month", "Unknown").astype(str).str.strip()
    df["Category"]      = df.get("Category", "Unknown").astype(str).str.strip()
    df["Is_Overdue"]    = df["Need By Month"].str.contains("Backlog", case=False, na=False)
    if "Need By Date" in df.columns:
        df["Need By Date Parsed"] = df["Need By Date"].apply(_excel_serial_to_date)
    return df.reset_index(drop=True)

# ── MASTER LOADER ─────────────────────────────────────────────

def load_and_preprocess(uploaded_file) -> tuple:
    sheets, err = load_excel(uploaded_file)
    if err:
        return None, [f"❌ Could not read file: {err}"]

    valid, errors = validate_sheets(sheets)
    if not valid:
        return None, errors

    data = {
        "plan":  preprocess_plan(sheets["Plan"]),
        "bom":   preprocess_bom(sheets["BOM"]),
        "stock": preprocess_stock(sheets["Stock"]),
        "po":    preprocess_po(sheets["PO"]),
        "raw":   sheets,
    }

    # Dynamic warnings — no hardcoded anything
    warnings = []
    plan_m = set(data["plan"]["Style"])
    bom_m  = set(data["bom"]["Assembly"])
    no_bom = plan_m - bom_m
    if no_bom:
        warnings.append(f"⚠️ {len(no_bom)} plan model(s) have no BOM entry")

    bom_comps   = set(data["bom"]["Component"])
    stock_comps = set(data["stock"]["Component"])
    no_stock    = bom_comps - stock_comps
    if no_stock:
        warnings.append(f"⚠️ {len(no_stock)} BOM component(s) have no stock record (treated as 0)")

    overdue = data["po"][data["po"]["Is_Overdue"]]
    if len(overdue):
        warnings.append(f"⚠️ {len(overdue)} overdue PO lines detected — flagged HIGH RISK")

    return data, warnings
