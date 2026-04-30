# colorful_dcf_spyder_app.py
# ------------------------------------------------------------
# How to run in Spyder:
# 1) Save this file as colorful_dcf_spyder_app.py
# 2) In the Spyder console, install packages:
#       pip install streamlit yfinance pandas numpy plotly
# 3) Run from the console:
#       streamlit run colorful_dcf_spyder_app.py
# ------------------------------------------------------------

import math
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="🌈 Equity Valuation DCF Studio",
    page_icon="🌈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM COLORFUL CSS
# ============================================================
st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(59,130,246,.45), transparent 32%),
            radial-gradient(circle at top right, rgba(236,72,153,.35), transparent 30%),
            linear-gradient(180deg, #020617 0%, #0f172a 55%, #111827 100%);
        color: #f8fafc;
    }

    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        color: #f8fafc !important;
    }

    .hero {
        padding: 2rem;
        border-radius: 30px;
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 45%, #ec4899 100%);
        box-shadow: 0 20px 70px rgba(0,0,0,.45);
        border: 1px solid rgba(255,255,255,.18);
        margin-bottom: 1.2rem;
    }

    .hero h1 {
        font-size: 3rem;
        margin-bottom: .25rem;
    }

    .hero p {
        font-size: 1.05rem;
        color: #f8fafc;
        margin-bottom: 0;
    }

    .glass {
        padding: 1.25rem;
        border-radius: 24px;
        background: rgba(15, 23, 42, .78);
        border: 1px solid rgba(148, 163, 184, .25);
        box-shadow: 0 16px 45px rgba(0,0,0,.30);
        margin-bottom: 1rem;
    }

    .metric-card {
        padding: 1.15rem;
        border-radius: 22px;
        min-height: 132px;
        background: linear-gradient(135deg, rgba(30,41,59,.96), rgba(15,23,42,.92));
        border: 1px solid rgba(148,163,184,.25);
        box-shadow: 0 12px 34px rgba(0,0,0,.28);
    }

    .metric-label {
        color: #cbd5e1;
        font-size: .83rem;
        margin-bottom: .35rem;
    }

    .metric-value {
        color: white;
        font-size: 1.65rem;
        font-weight: 900;
        line-height: 1.15;
    }

    .metric-help {
        color: #94a3b8;
        font-size: .78rem;
        margin-top: .45rem;
    }

    .blue { border-left: 7px solid #38bdf8; }
    .green { border-left: 7px solid #22c55e; }
    .red { border-left: 7px solid #ef4444; }
    .yellow { border-left: 7px solid #f59e0b; }
    .purple { border-left: 7px solid #a78bfa; }
    .pink { border-left: 7px solid #ec4899; }

    .verdict {
        text-align: center;
        padding: 2.2rem;
        border-radius: 32px;
        color: white;
        font-size: 2.3rem;
        font-weight: 950;
        margin-bottom: 1rem;
        box-shadow: 0 18px 60px rgba(0,0,0,.38);
    }

    .verdict-green {
        background: linear-gradient(135deg, #15803d, #22c55e);
    }

    .verdict-red {
        background: linear-gradient(135deg, #b91c1c, #f97316);
    }

    .verdict-yellow {
        background: linear-gradient(135deg, #b45309, #f59e0b);
    }

    .step-box {
        padding: 1rem 1.25rem;
        border-radius: 22px;
        background: linear-gradient(135deg, rgba(30,41,59,.95), rgba(17,24,39,.92));
        border: 1px solid rgba(148,163,184,.25);
        margin-bottom: .85rem;
    }

    .small-muted {
        color: #94a3b8;
        font-size: .88rem;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #020617 0%, #111827 100%);
    }

    div[data-testid="stMetricValue"] {
        color: #f8fafc;
    }

    div[data-testid="stMetricLabel"] {
        color: #cbd5e1;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def to_float(value, default=None):
    try:
        if value is None:
            return default
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return default
        return value
    except Exception:
        return default


def clean_default(value, default=0.0):
    value = to_float(value, default)
    return default if value is None else float(value)


def fmt_money(value):
    value = to_float(value)
    if value is None:
        return "N/A"

    sign = "-" if value < 0 else ""
    value = abs(value)

    if value >= 1_000_000_000_000:
        return f"{sign}${value / 1_000_000_000_000:,.2f}T"
    if value >= 1_000_000_000:
        return f"{sign}${value / 1_000_000_000:,.2f}B"
    if value >= 1_000_000:
        return f"{sign}${value / 1_000_000:,.2f}M"
    return f"{sign}${value:,.0f}"


def fmt_price(value):
    value = to_float(value)
    if value is None:
        return "N/A"
    return f"${value:,.2f}"


def fmt_pct(value):
    value = to_float(value)
    if value is None:
        return "N/A"
    return f"{value:.1%}"


def get_info_number(info, keys):
    for key in keys:
        if key in info and info[key] is not None:
            value = to_float(info[key])
            if value is not None:
                return value
    return None


def get_statement_row(statement, possible_rows):
    if statement is None or statement.empty:
        return None

    for row in possible_rows:
        if row in statement.index:
            values = pd.to_numeric(statement.loc[row], errors="coerce").dropna()
            if len(values) > 0:
                return to_float(values.iloc[0])

    return None


def metric_card(label, value, help_text="", accent="blue"):
    st.markdown(
        f"""
        <div class="metric-card {accent}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-help">{help_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# YAHOO FINANCE DATA
# ============================================================
@st.cache_data(ttl=900, show_spinner=False)
def load_yahoo_data(ticker_symbol):
    ticker_symbol = ticker_symbol.strip().upper()
    ticker = yf.Ticker(ticker_symbol)

    try:
        info = ticker.get_info()
    except Exception:
        try:
            info = ticker.info
        except Exception:
            info = {}

    try:
        cashflow = ticker.cashflow
    except Exception:
        cashflow = pd.DataFrame()

    try:
        balance = ticker.balance_sheet
    except Exception:
        balance = pd.DataFrame()

    try:
        income = ticker.financials
    except Exception:
        income = pd.DataFrame()

    try:
        history = ticker.history(period="1y", auto_adjust=False)
    except Exception:
        history = pd.DataFrame()

    return info or {}, cashflow, balance, income, history


def build_auto_inputs(info, cashflow, balance, income, history):
    current_price = get_info_number(info, ["currentPrice", "regularMarketPrice", "previousClose"])
    if current_price is None and history is not None and not history.empty and "Close" in history.columns:
        closes = pd.to_numeric(history["Close"], errors="coerce").dropna()
        if len(closes) > 0:
            current_price = to_float(closes.iloc[-1])

    shares = get_info_number(info, ["sharesOutstanding", "impliedSharesOutstanding"])

    cash = get_info_number(info, ["totalCash", "cash"])
    if cash is None:
        cash = get_statement_row(
            balance,
            ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments", "Cash"],
        )

    debt = get_info_number(info, ["totalDebt"])
    if debt is None:
        current_debt = get_statement_row(balance, ["Current Debt", "Short Long Term Debt"]) or 0
        long_debt = get_statement_row(balance, ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"]) or 0
        debt = current_debt + long_debt

    operating_cash_flow = get_statement_row(cashflow, ["Operating Cash Flow", "Total Cash From Operating Activities"])
    capex = get_statement_row(cashflow, ["Capital Expenditure", "Capital Expenditures"])

    if operating_cash_flow is not None and capex is not None:
        # yfinance usually reports capex as negative.
        free_cash_flow = operating_cash_flow + capex
    else:
        free_cash_flow = get_info_number(info, ["freeCashflow"])

    revenue = get_statement_row(income, ["Total Revenue"])
    ebit = get_statement_row(income, ["EBIT", "Operating Income"])
    ebitda = get_statement_row(income, ["EBITDA", "Normalized EBITDA"])

    tax_provision = get_statement_row(income, ["Tax Provision", "Income Tax Expense"])
    pretax_income = get_statement_row(income, ["Pretax Income", "Income Before Tax"])

    if tax_provision is not None and pretax_income is not None and pretax_income > 0:
        tax_rate = min(max(tax_provision / pretax_income, 0.0), 0.40)
    else:
        tax_rate = 0.21

    return {
        "current_price": current_price,
        "shares": shares,
        "cash": cash,
        "debt": debt,
        "operating_cash_flow": operating_cash_flow,
        "capex": capex,
        "free_cash_flow": free_cash_flow,
        "revenue": revenue,
        "ebit": ebit,
        "ebitda": ebitda,
        "tax_rate": tax_rate,
        "market_cap": get_info_number(info, ["marketCap"]),
        "enterprise_value_yahoo": get_info_number(info, ["enterpriseValue"]),
        "beta": get_info_number(info, ["beta"]),
        "trailing_pe": get_info_number(info, ["trailingPE"]),
        "forward_pe": get_info_number(info, ["forwardPE"]),
        "ev_to_ebitda": get_info_number(info, ["enterpriseToEbitda"]),
    }


# ============================================================
# DCF ENGINE
# ============================================================
def calculate_wacc(market_cap, debt, beta, risk_free_rate, market_risk_premium, pre_tax_cost_debt, tax_rate):
    equity_value = max(market_cap or 0, 0)
    debt_value = max(debt or 0, 0)

    if equity_value + debt_value <= 0:
        return None, None, None

    cost_of_equity = risk_free_rate + beta * market_risk_premium
    after_tax_cost_debt = pre_tax_cost_debt * (1 - tax_rate)

    equity_weight = equity_value / (equity_value + debt_value)
    debt_weight = debt_value / (equity_value + debt_value)

    wacc = equity_weight * cost_of_equity + debt_weight * after_tax_cost_debt

    return wacc, cost_of_equity, after_tax_cost_debt


def run_dcf(base_fcf, start_growth, end_growth, years, wacc, terminal_growth, cash, debt, shares, current_price):
    growth_rates = np.linspace(start_growth, end_growth, years)

    projected_fcfs = []
    fcf = base_fcf
    for growth in growth_rates:
        fcf = fcf * (1 + growth)
        projected_fcfs.append(fcf)

    discount_factors = []
    pv_fcfs = []
    for i, fcf in enumerate(projected_fcfs, start=1):
        discount_factor = 1 / ((1 + wacc) ** i)
        discount_factors.append(discount_factor)
        pv_fcfs.append(fcf * discount_factor)

    terminal_value = projected_fcfs[-1] * (1 + terminal_growth) / (wacc - terminal_growth)
    pv_terminal_value = terminal_value / ((1 + wacc) ** years)

    enterprise_value = sum(pv_fcfs) + pv_terminal_value
    net_debt = debt - cash
    equity_value = enterprise_value - net_debt
    implied_share_price = equity_value / shares
    upside_downside = implied_share_price / current_price - 1

    if upside_downside > 0.10:
        signal = "UNDERVALUED"
        emoji = "🟢"
        verdict_class = "verdict-green"
    elif upside_downside < -0.10:
        signal = "OVERVALUED"
        emoji = "🔴"
        verdict_class = "verdict-red"
    else:
        signal = "FAIRLY VALUED"
        emoji = "🟡"
        verdict_class = "verdict-yellow"

    return {
        "growth_rates": growth_rates,
        "projected_fcfs": projected_fcfs,
        "discount_factors": discount_factors,
        "pv_fcfs": pv_fcfs,
        "terminal_value": terminal_value,
        "pv_terminal_value": pv_terminal_value,
        "enterprise_value": enterprise_value,
        "net_debt": net_debt,
        "equity_value": equity_value,
        "implied_share_price": implied_share_price,
        "upside_downside": upside_downside,
        "signal": signal,
        "emoji": emoji,
        "verdict_class": verdict_class,
    }


def run_monte_carlo(base_fcf, years, cash, debt, shares, current_price, growth_mean, growth_sd, wacc_mean, wacc_sd, tg_mean, tg_sd, sims):
    rng = np.random.default_rng(123)
    prices = []

    for _ in range(sims):
        g = rng.normal(growth_mean, growth_sd)
        w = max(0.02, rng.normal(wacc_mean, wacc_sd))
        tg = rng.normal(tg_mean, tg_sd)

        if tg >= w:
            tg = w - 0.005

        try:
            result = run_dcf(
                base_fcf=base_fcf,
                start_growth=g,
                end_growth=max(tg, g - 0.03),
                years=years,
                wacc=w,
                terminal_growth=tg,
                cash=cash,
                debt=debt,
                shares=shares,
                current_price=current_price,
            )
            price_value = result["implied_share_price"]
            if price_value > 0 and math.isfinite(price_value):
                prices.append(price_value)
        except Exception:
            pass

    return np.array(prices)


# ============================================================
# APP HEADER
# ============================================================
st.markdown(
    """
    <div class="hero">
        <h1>🌈 Equity Valuation DCF Studio</h1>
        <p>
        Type any stock ticker and build a colorful full DCF valuation with Yahoo Finance data,
        WACC, scenarios, sensitivity, Monte Carlo, and a final verdict.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR INPUTS
# ============================================================
st.sidebar.title("🎛️ Valuation Controls")

ticker_symbol = st.sidebar.text_input("🔎 Stock ticker", value="AAPL").upper().strip()

st.sidebar.markdown("---")
st.sidebar.subheader("📈 Growth & DCF")
forecast_years = st.sidebar.slider("Forecast years", 3, 10, 5)
year_1_growth = st.sidebar.number_input("Year 1 FCF growth", value=0.08, step=0.01, format="%.2f")
final_year_growth = st.sidebar.number_input("Final forecast FCF growth", value=0.03, step=0.01, format="%.2f")
terminal_growth = st.sidebar.number_input("Terminal growth", min_value=-0.05, max_value=0.10, value=0.025, step=0.005, format="%.3f")

st.sidebar.markdown("---")
st.sidebar.subheader("🏦 WACC")
use_auto_wacc = st.sidebar.checkbox("Use WACC helper", value=True)
manual_wacc = st.sidebar.number_input("Manual WACC", min_value=0.01, max_value=0.50, value=0.09, step=0.005, format="%.3f")
risk_free_rate = st.sidebar.number_input("Risk-free rate", min_value=0.00, max_value=0.15, value=0.045, step=0.0025, format="%.4f")
market_risk_premium = st.sidebar.number_input("Market risk premium", min_value=0.01, max_value=0.15, value=0.055, step=0.0025, format="%.4f")
pre_tax_cost_debt = st.sidebar.number_input("Pre-tax cost of debt", min_value=0.00, max_value=0.20, value=0.055, step=0.0025, format="%.4f")

st.sidebar.markdown("---")
st.sidebar.subheader("🎲 Scenarios")
bear_haircut = st.sidebar.slider("Bear case haircut", 0.01, 0.10, 0.03, 0.01)
bull_boost = st.sidebar.slider("Bull case boost", 0.01, 0.10, 0.03, 0.01)


# ============================================================
# LOAD DATA
# ============================================================
if not ticker_symbol:
    st.warning("Please enter a ticker.")
    st.stop()

with st.spinner(f"📡 Pulling Yahoo Finance data for {ticker_symbol}..."):
    info, cashflow, balance, income, history = load_yahoo_data(ticker_symbol)

auto = build_auto_inputs(info, cashflow, balance, income, history)

company_name = info.get("longName") or info.get("shortName") or ticker_symbol
sector = info.get("sector", "Unknown sector")
industry = info.get("industry", "Unknown industry")
currency = info.get("financialCurrency") or info.get("currency") or "USD"


# ============================================================
# OVERRIDES AFTER DATA LOAD
# ============================================================
st.sidebar.markdown("---")
st.sidebar.subheader("✍️ Yahoo Auto Inputs")
st.sidebar.caption("Yahoo fills these. Edit if something is missing or unusual.")

base_fcf = st.sidebar.number_input("Free cash flow", value=clean_default(auto["free_cash_flow"]), step=100_000_000.0)
cash = st.sidebar.number_input("Cash", value=clean_default(auto["cash"]), step=100_000_000.0)
debt = st.sidebar.number_input("Debt", value=clean_default(auto["debt"]), step=100_000_000.0)
shares = st.sidebar.number_input("Shares outstanding", value=clean_default(auto["shares"]), step=10_000_000.0)
current_price = st.sidebar.number_input("Current share price", value=clean_default(auto["current_price"]), step=1.0)
beta = st.sidebar.number_input("Beta", value=clean_default(auto["beta"], 1.0), step=0.05, format="%.2f")
tax_rate = st.sidebar.number_input("Tax rate", min_value=0.0, max_value=0.50, value=clean_default(auto["tax_rate"], 0.21), step=0.01, format="%.2f")


# ============================================================
# WACC CALCULATION
# ============================================================
market_cap_for_wacc = auto["market_cap"] if auto["market_cap"] is not None else current_price * shares

auto_wacc, cost_of_equity, after_tax_cost_debt = calculate_wacc(
    market_cap=market_cap_for_wacc,
    debt=debt,
    beta=beta,
    risk_free_rate=risk_free_rate,
    market_risk_premium=market_risk_premium,
    pre_tax_cost_debt=pre_tax_cost_debt,
    tax_rate=tax_rate,
)

wacc = auto_wacc if use_auto_wacc and auto_wacc is not None else manual_wacc


# ============================================================
# VALIDATION
# ============================================================
errors = []

if base_fcf <= 0:
    errors.append("Free cash flow must be positive. Enter normalized FCF in the sidebar.")
if shares <= 0:
    errors.append("Shares outstanding must be positive.")
if current_price <= 0:
    errors.append("Current share price must be positive.")
if wacc <= terminal_growth:
    errors.append("WACC must be greater than terminal growth.")

if errors:
    st.error("⚠️ Please fix these inputs:")
    for error in errors:
        st.write(f"- {error}")
    st.stop()


# ============================================================
# MODEL RUN
# ============================================================
base_case = run_dcf(
    base_fcf=base_fcf,
    start_growth=year_1_growth,
    end_growth=final_year_growth,
    years=forecast_years,
    wacc=wacc,
    terminal_growth=terminal_growth,
    cash=cash,
    debt=debt,
    shares=shares,
    current_price=current_price,
)

bear_case = run_dcf(
    base_fcf=base_fcf,
    start_growth=year_1_growth - bear_haircut,
    end_growth=final_year_growth - bear_haircut,
    years=forecast_years,
    wacc=wacc + bear_haircut,
    terminal_growth=max(-0.02, terminal_growth - bear_haircut),
    cash=cash,
    debt=debt,
    shares=shares,
    current_price=current_price,
)

bull_case = run_dcf(
    base_fcf=base_fcf,
    start_growth=year_1_growth + bull_boost,
    end_growth=final_year_growth + bull_boost,
    years=forecast_years,
    wacc=max(0.01, wacc - bull_boost),
    terminal_growth=terminal_growth + bull_boost,
    cash=cash,
    debt=debt,
    shares=shares,
    current_price=current_price,
)


# ============================================================
# COMPANY SNAPSHOT
# ============================================================
st.markdown(
    f"""
    <div class="glass">
        <h2>🏢 {company_name} ({ticker_symbol})</h2>
        <p class="small-muted">
        Sector: <b>{sector}</b> &nbsp; | &nbsp;
        Industry: <b>{industry}</b> &nbsp; | &nbsp;
        Currency: <b>{currency}</b> &nbsp; | &nbsp;
        Refreshed: <b>{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</b>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4, m5 = st.columns(5)

with m1:
    metric_card("💵 Market Price", fmt_price(current_price), "Yahoo price or override", "blue")
with m2:
    metric_card("🎯 Implied Price", fmt_price(base_case["implied_share_price"]), "Equity value / shares", "purple")
with m3:
    metric_card(
        "📈 Upside / Downside",
        fmt_pct(base_case["upside_downside"]),
        "DCF price vs market price",
        "green" if base_case["upside_downside"] > 0 else "red",
    )
with m4:
    metric_card("🏭 Enterprise Value", fmt_money(base_case["enterprise_value"]), "PV FCF + PV terminal", "yellow")
with m5:
    verdict_color = "green" if base_case["signal"] == "UNDERVALUED" else "red" if base_case["signal"] == "OVERVALUED" else "yellow"
    metric_card(f"{base_case['emoji']} Verdict", base_case["signal"], "+/- 10% threshold", verdict_color)


# ============================================================
# TABS
# ============================================================
tabs = st.tabs(
    [
        "🧭 Workflow",
        "🧮 DCF Output",
        "📡 Yahoo Data",
        "🏦 WACC",
        "📊 Forecast",
        "🎲 Scenarios",
        "🔥 Sensitivity",
        "🎰 Monte Carlo",
        "🎓 Teaching",
        "🏁 Final Verdict",
        "🧾 Raw Data",
    ]
)


with tabs[0]:
    st.header("🧭 Valuation Workflow")

    a, b = st.columns(2)

    with a:
        st.markdown(
            """
            <div class="step-box">
            <h3>1️⃣ Type a Stock</h3>
            <p>Enter any ticker in the sidebar. The app pulls Yahoo Finance data automatically.</p>
            </div>
            <div class="step-box">
            <h3>2️⃣ Review Inputs</h3>
            <p>Yahoo fills FCF, cash, debt, shares, price, beta, and tax rate.</p>
            </div>
            <div class="step-box">
            <h3>3️⃣ Adjust Assumptions</h3>
            <p>Change growth, WACC, terminal growth, or override company inputs.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with b:
        st.markdown(
            """
            <div class="step-box">
            <h3>4️⃣ Run DCF</h3>
            <p>The model discounts projected FCF and terminal value.</p>
            </div>
            <div class="step-box">
            <h3>5️⃣ Bridge EV to Equity</h3>
            <p>Enterprise value minus net debt equals equity value.</p>
            </div>
            <div class="step-box">
            <h3>6️⃣ Get Verdict</h3>
            <p>The app calculates implied share price, upside/downside, and valuation signal.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


with tabs[1]:
    st.header("🧮 DCF Output")

    dcf_table = pd.DataFrame(
        {
            "Line Item": [
                "Base free cash flow",
                "PV of forecast FCF",
                "Terminal value",
                "PV of terminal value",
                "Enterprise value",
                "Cash",
                "Debt",
                "Net debt",
                "Equity value",
                "Shares outstanding",
                "Current price",
                "Implied share price",
                "Upside / downside",
                "Signal",
            ],
            "Value": [
                fmt_money(base_fcf),
                fmt_money(sum(base_case["pv_fcfs"])),
                fmt_money(base_case["terminal_value"]),
                fmt_money(base_case["pv_terminal_value"]),
                fmt_money(base_case["enterprise_value"]),
                fmt_money(cash),
                fmt_money(debt),
                fmt_money(base_case["net_debt"]),
                fmt_money(base_case["equity_value"]),
                f"{shares:,.0f}",
                fmt_price(current_price),
                fmt_price(base_case["implied_share_price"]),
                fmt_pct(base_case["upside_downside"]),
                f"{base_case['emoji']} {base_case['signal']}",
            ],
            "Meaning": [
                "Starting cash flow used in the model",
                "Value today of explicit forecast cash flows",
                "Estimated value after the forecast period",
                "Terminal value discounted to today",
                "Value of the operating business",
                "Cash reduces net debt",
                "Debt reduces equity value",
                "Debt minus cash",
                "Value attributable to shareholders",
                "Used to calculate per-share value",
                "Market comparison price",
                "DCF estimate of fair value per share",
                "Implied return versus current price",
                "Simple model verdict",
            ],
        }
    )

    st.dataframe(dcf_table, use_container_width=True, hide_index=True)

    fig = go.Figure(
        data=[
            go.Pie(
                labels=["PV Forecast FCF", "PV Terminal Value"],
                values=[sum(base_case["pv_fcfs"]), base_case["pv_terminal_value"]],
                hole=0.50,
            )
        ]
    )
    fig.update_layout(title="Enterprise Value Composition")
    st.plotly_chart(fig, use_container_width=True)


with tabs[2]:
    st.header("📡 Yahoo Finance Inputs")

    yahoo_table = pd.DataFrame(
        {
            "Input": [
                "Current price",
                "Market cap",
                "Yahoo enterprise value",
                "Shares outstanding",
                "Cash",
                "Debt",
                "Operating cash flow",
                "Capital expenditures",
                "Estimated free cash flow",
                "Revenue",
                "EBIT",
                "EBITDA",
                "Beta",
                "Trailing P/E",
                "Forward P/E",
                "EV / EBITDA",
            ],
            "Yahoo / Estimate": [
                fmt_price(auto["current_price"]),
                fmt_money(auto["market_cap"]),
                fmt_money(auto["enterprise_value_yahoo"]),
                "N/A" if auto["shares"] is None else f"{auto['shares']:,.0f}",
                fmt_money(auto["cash"]),
                fmt_money(auto["debt"]),
                fmt_money(auto["operating_cash_flow"]),
                fmt_money(auto["capex"]),
                fmt_money(auto["free_cash_flow"]),
                fmt_money(auto["revenue"]),
                fmt_money(auto["ebit"]),
                fmt_money(auto["ebitda"]),
                "N/A" if auto["beta"] is None else f"{auto['beta']:.2f}",
                "N/A" if auto["trailing_pe"] is None else f"{auto['trailing_pe']:.2f}x",
                "N/A" if auto["forward_pe"] is None else f"{auto['forward_pe']:.2f}x",
                "N/A" if auto["ev_to_ebitda"] is None else f"{auto['ev_to_ebitda']:.2f}x",
            ],
            "Used in Model": [
                fmt_price(current_price),
                fmt_money(market_cap_for_wacc),
                fmt_money(base_case["enterprise_value"]),
                f"{shares:,.0f}",
                fmt_money(cash),
                fmt_money(debt),
                fmt_money(auto["operating_cash_flow"]),
                fmt_money(auto["capex"]),
                fmt_money(base_fcf),
                fmt_money(auto["revenue"]),
                fmt_money(auto["ebit"]),
                fmt_money(auto["ebitda"]),
                f"{beta:.2f}",
                "Reference only",
                "Reference only",
                "Reference only",
            ],
        }
    )

    st.dataframe(yahoo_table, use_container_width=True, hide_index=True)
    st.info("💡 If Yahoo data is missing or strange, override the value in the sidebar.")


with tabs[3]:
    st.header("🏦 WACC Builder")

    w1, w2, w3, w4 = st.columns(4)
    with w1:
        st.metric("WACC Used", fmt_pct(wacc))
    with w2:
        st.metric("Cost of Equity", fmt_pct(cost_of_equity))
    with w3:
        st.metric("After-Tax Cost of Debt", fmt_pct(after_tax_cost_debt))
    with w4:
        st.metric("Beta", f"{beta:.2f}")

    wacc_table = pd.DataFrame(
        {
            "Input": [
                "Risk-free rate",
                "Market risk premium",
                "Beta",
                "Pre-tax cost of debt",
                "Tax rate",
                "Market cap used",
                "Debt used",
                "WACC mode",
            ],
            "Value": [
                fmt_pct(risk_free_rate),
                fmt_pct(market_risk_premium),
                f"{beta:.2f}",
                fmt_pct(pre_tax_cost_debt),
                fmt_pct(tax_rate),
                fmt_money(market_cap_for_wacc),
                fmt_money(debt),
                "Auto WACC helper" if use_auto_wacc else "Manual WACC",
            ],
        }
    )

    st.dataframe(wacc_table, use_container_width=True, hide_index=True)


with tabs[4]:
    st.header("📊 Forecast Table")

    forecast_table = pd.DataFrame(
        {
            "Year": [f"Year {i}" for i in range(1, forecast_years + 1)],
            "FCF Growth": [fmt_pct(x) for x in base_case["growth_rates"]],
            "Projected FCF": [fmt_money(x) for x in base_case["projected_fcfs"]],
            "Discount Factor": [f"{x:.3f}" for x in base_case["discount_factors"]],
            "PV of FCF": [fmt_money(x) for x in base_case["pv_fcfs"]],
        }
    )

    st.dataframe(forecast_table, use_container_width=True, hide_index=True)

    chart_df = pd.DataFrame(
        {
            "Year": list(range(1, forecast_years + 1)),
            "Projected FCF": base_case["projected_fcfs"],
            "PV of FCF": base_case["pv_fcfs"],
        }
    )

    fig = go.Figure()
    fig.add_trace(go.Bar(x=chart_df["Year"], y=chart_df["Projected FCF"], name="Projected FCF"))
    fig.add_trace(go.Scatter(x=chart_df["Year"], y=chart_df["PV of FCF"], mode="lines+markers", name="PV of FCF"))
    fig.update_layout(title="Projected FCF vs Present Value", xaxis_title="Year", yaxis_title="Cash Flow")
    st.plotly_chart(fig, use_container_width=True)


with tabs[5]:
    st.header("🎲 Bear / Base / Bull Scenarios")

    scenario_table = pd.DataFrame(
        {
            "Scenario": ["🐻 Bear", "⚖️ Base", "🐂 Bull"],
            "Implied Share Price": [
                fmt_price(bear_case["implied_share_price"]),
                fmt_price(base_case["implied_share_price"]),
                fmt_price(bull_case["implied_share_price"]),
            ],
            "Upside / Downside": [
                fmt_pct(bear_case["upside_downside"]),
                fmt_pct(base_case["upside_downside"]),
                fmt_pct(bull_case["upside_downside"]),
            ],
            "Enterprise Value": [
                fmt_money(bear_case["enterprise_value"]),
                fmt_money(base_case["enterprise_value"]),
                fmt_money(bull_case["enterprise_value"]),
            ],
            "Equity Value": [
                fmt_money(bear_case["equity_value"]),
                fmt_money(base_case["equity_value"]),
                fmt_money(bull_case["equity_value"]),
            ],
            "Signal": [
                f"{bear_case['emoji']} {bear_case['signal']}",
                f"{base_case['emoji']} {base_case['signal']}",
                f"{bull_case['emoji']} {bull_case['signal']}",
            ],
        }
    )

    st.dataframe(scenario_table, use_container_width=True, hide_index=True)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=["Bear", "Base", "Bull"],
            y=[
                bear_case["implied_share_price"],
                base_case["implied_share_price"],
                bull_case["implied_share_price"],
            ],
            name="Implied Share Price",
        )
    )
    fig.add_hline(y=current_price, line_dash="dash", annotation_text="Current Price")
    fig.update_layout(title="Scenario Implied Price vs Current Price", yaxis_title="Share Price")
    st.plotly_chart(fig, use_container_width=True)


with tabs[6]:
    st.header("🔥 Sensitivity Analysis")

    st.caption("Rows are WACC. Columns are terminal growth. Cells show implied share price.")

    wacc_values = np.round(np.arange(max(0.01, wacc - 0.02), wacc + 0.025, 0.005), 4)
    tg_values = np.round(np.arange(max(-0.02, terminal_growth - 0.01), terminal_growth + 0.0125, 0.005), 4)

    sens_table = pd.DataFrame(index=[fmt_pct(x) for x in wacc_values], columns=[fmt_pct(x) for x in tg_values])
    heat_values = []

    for w in wacc_values:
        row = []
        for tg in tg_values:
            if w <= tg:
                value = np.nan
            else:
                temp = run_dcf(
                    base_fcf=base_fcf,
                    start_growth=year_1_growth,
                    end_growth=final_year_growth,
                    years=forecast_years,
                    wacc=w,
                    terminal_growth=tg,
                    cash=cash,
                    debt=debt,
                    shares=shares,
                    current_price=current_price,
                )
                value = temp["implied_share_price"]

            row.append(value)
            sens_table.loc[fmt_pct(w), fmt_pct(tg)] = "N/A" if np.isnan(value) else fmt_price(value)

        heat_values.append(row)

    st.dataframe(sens_table, use_container_width=True)

    heatmap = go.Figure(
        data=go.Heatmap(
            z=heat_values,
            x=[fmt_pct(x) for x in tg_values],
            y=[fmt_pct(x) for x in wacc_values],
            colorbar=dict(title="Price"),
        )
    )
    heatmap.update_layout(title="Implied Share Price Heatmap", xaxis_title="Terminal Growth", yaxis_title="WACC")
    st.plotly_chart(heatmap, use_container_width=True)


with tabs[7]:
    st.header("🎰 Monte Carlo Simulation")

    simulations = st.slider("Number of simulations", 250, 5000, 1000, 250)
    growth_volatility = st.slider("Growth volatility", 0.005, 0.08, 0.025, 0.005)
    wacc_volatility = st.slider("WACC volatility", 0.005, 0.06, 0.015, 0.005)
    terminal_growth_volatility = st.slider("Terminal growth volatility", 0.0025, 0.04, 0.010, 0.0025)

    mc_prices = run_monte_carlo(
        base_fcf=base_fcf,
        years=forecast_years,
        cash=cash,
        debt=debt,
        shares=shares,
        current_price=current_price,
        growth_mean=year_1_growth,
        growth_sd=growth_volatility,
        wacc_mean=wacc,
        wacc_sd=wacc_volatility,
        tg_mean=terminal_growth,
        tg_sd=terminal_growth_volatility,
        sims=simulations,
    )

    if len(mc_prices) == 0:
        st.warning("Monte Carlo could not generate valid prices. Try lowering volatility.")
    else:
        p10, p50, p90 = np.percentile(mc_prices, [10, 50, 90])
        probability_above_market = np.mean(mc_prices > current_price)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("10th Percentile", fmt_price(p10))
        c2.metric("Median", fmt_price(p50))
        c3.metric("90th Percentile", fmt_price(p90))
        c4.metric("Probability Above Market", fmt_pct(probability_above_market))

        fig = go.Figure()
        fig.add_trace(go.Histogram(x=mc_prices, nbinsx=45, name="Simulated Prices"))
        fig.add_vline(x=current_price, line_dash="dash", annotation_text="Current Price")
        fig.add_vline(x=base_case["implied_share_price"], line_dash="dot", annotation_text="Base DCF")
        fig.update_layout(title="Monte Carlo Distribution of Implied Share Prices", xaxis_title="Implied Price", yaxis_title="Frequency")
        st.plotly_chart(fig, use_container_width=True)


with tabs[8]:
    st.header("🎓 Teaching Mode")

    st.markdown(
        """
        ### 1️⃣ Free Cash Flow
        The app estimates free cash flow from Yahoo Finance:

        `Free Cash Flow = Operating Cash Flow + Capital Expenditures`

        Capital expenditures are usually negative, so adding capex normally subtracts investment spending.

        ### 2️⃣ Forecast Cash Flow
        The model grows free cash flow from your Year 1 growth assumption to the final forecast growth assumption.

        ### 3️⃣ Discount the Cash Flows
        Future cash is worth less than cash today:

        `PV = Future Cash Flow / (1 + WACC)^Year`

        ### 4️⃣ Terminal Value
        Terminal value estimates all cash flows after the explicit forecast period:

        `Terminal Value = Final FCF × (1 + Terminal Growth) / (WACC − Terminal Growth)`

        ### 5️⃣ Enterprise Value
        `Enterprise Value = PV of Forecast FCF + PV of Terminal Value`

        ### 6️⃣ Equity Value
        `Equity Value = Enterprise Value − Net Debt`

        where:

        `Net Debt = Debt − Cash`

        ### 7️⃣ Implied Share Price
        `Implied Share Price = Equity Value / Shares Outstanding`

        ### 8️⃣ Upside / Downside
        `Upside / Downside = Implied Share Price / Current Share Price − 1`

        ### 9️⃣ Signal
        - More than +10% upside: **Undervalued**
        - More than -10% downside: **Overvalued**
        - Between those: **Fairly Valued**
        """
    )


with tabs[9]:
    st.header("🏁 Final Verdict")

    st.markdown(
        f"""
        <div class="verdict {base_case['verdict_class']}">
            {base_case['emoji']} {ticker_symbol} appears {base_case['signal']} by this DCF
        </div>
        """,
        unsafe_allow_html=True,
    )

    v1, v2, v3 = st.columns(3)
    v1.metric("Current Price", fmt_price(current_price))
    v2.metric("DCF Implied Price", fmt_price(base_case["implied_share_price"]))
    v3.metric("Upside / Downside", fmt_pct(base_case["upside_downside"]))

    st.markdown(
        f"""
        ### 🧠 Plain-English Takeaway

        Based on your assumptions, **{company_name}** has a DCF implied share price of
        **{fmt_price(base_case["implied_share_price"])}** compared with the current market price of
        **{fmt_price(current_price)}**.

        That implies **{fmt_pct(base_case["upside_downside"])}** upside/downside.

        **Model verdict:** {base_case["emoji"]} **{base_case["signal"]}**
        """
    )

    st.warning("This model is for education only and is not investment advice.")


with tabs[10]:
    st.header("🧾 Raw Yahoo Finance Data")

    with st.expander("Cash Flow Statement"):
        st.dataframe(cashflow, use_container_width=True)

    with st.expander("Balance Sheet"):
        st.dataframe(balance, use_container_width=True)

    with st.expander("Income Statement"):
        st.dataframe(income, use_container_width=True)

    with st.expander("Company Info"):
        if info:
            st.dataframe(pd.DataFrame(list(info.items()), columns=["Field", "Value"]), use_container_width=True, hide_index=True)
        else:
            st.write("No company info returned by Yahoo Finance.")


st.caption(
    "📌 Data note: This app uses yfinance as a Yahoo Finance wrapper. Data may be missing, delayed, or inconsistent. "
    "Use overrides for serious analysis."
)
