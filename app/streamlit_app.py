"""POC web interface: forecast, inputs, accuracy, learning and simulator views.

Run:  streamlit run app/streamlit_app.py
Reads the files written by `heatforecast simulate` and `heatforecast backtest`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heatforecast.calendar import hourly_calendar  # noqa: E402
from heatforecast.config import load_config  # noqa: E402

DATA = ROOT / "data" / "demo"
CFG = load_config(ROOT / "config" / "demo_site.yaml")
TZ = CFG.timezone
INK, BAND, ACT, BASE = "#1f5fbf", "rgba(31,95,191,0.15)", "#222222", "#999999"

st.set_page_config(page_title="Heat demand forecast POC", layout="wide")


@st.cache_data
def load():
    fc = pd.read_parquet(DATA / "backtest_forecasts.parquet")
    log = pd.read_parquet(DATA / "backtest_learning_log.parquet")
    scores = pd.read_parquet(DATA / "backtest_scores.parquet")
    truth = pd.read_parquet(DATA / "truth.parquet")
    weather = pd.read_parquet(DATA / "weather.parquet")
    return fc, log, scores, truth, weather


if not (DATA / "backtest_forecasts.parquet").exists():
    st.error("No results yet. Run `heatforecast simulate` and `heatforecast backtest` first.")
    st.stop()

fc, log, scores, truth, weather = load()
area_names = {"plant": "Plant total"} | {a.id: a.name for a in CFG.areas}

st.sidebar.title("Heat demand forecast")
st.sidebar.caption(f"{CFG.name} · simulated data · POC")
view = st.sidebar.radio("View", ["Forecast", "Inputs", "Accuracy", "Learning", "Simulator"])
area = st.sidebar.selectbox("Area", list(area_names), format_func=area_names.get)

issues = sorted(fc["issue_time"].unique())


def shade_calendar(fig, start, end):
    idx = pd.date_range(start, end, freq="h", tz="UTC")
    cal = hourly_calendar(idx, TZ)
    for col, color in (("is_holiday", "rgba(220,80,60,0.12)"), ("is_squeeze_day", "rgba(240,160,40,0.15)"),
                       ("is_school_vacation", "rgba(120,180,90,0.10)")):
        on = cal[col].astype(bool)
        blocks = (on != on.shift()).cumsum()[on]
        for _, g in blocks.groupby(blocks):
            fig.add_vrect(x0=g.index[0].tz_convert(TZ), x1=(g.index[-1] + pd.Timedelta(hours=1)).tz_convert(TZ),
                          fillcolor=color, line_width=0, layer="below")


if view == "Forecast":
    st.header(f"Forecast · {area_names[area]}")
    pick = st.select_slider("Issue time (replay any past forecast)", options=issues,
                            value=issues[min(len(issues) - 1, 20)],
                            format_func=lambda t: pd.Timestamp(t).tz_convert(TZ).strftime("%a %d %b %Y %H:%M"))
    f = fc[(fc["issue_time"] == pick) & (fc["area"] == area)].copy()
    f["t"] = f["target_time"].dt.tz_convert(TZ)
    col = area if area == "plant" else area
    hist_start = pd.Timestamp(pick) - pd.Timedelta(days=3)
    past = truth.loc[hist_start:pd.Timestamp(pick), col]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f["t"], y=f["p_hi"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=f["t"], y=f["p_lo"], fill="tonexty", fillcolor=BAND, line=dict(width=0),
                             name="10-90 % band"))
    fig.add_trace(go.Scatter(x=f["t"], y=f["baseline"], name="Physics baseline", line=dict(color=BASE, dash="dot")))
    fig.add_trace(go.Scatter(x=f["t"], y=f["forecast"], name="Forecast", line=dict(color=INK, width=2.5)))
    fig.add_trace(go.Scatter(x=f["t"], y=f["actual"], name="Actual (known later)", line=dict(color=ACT, width=1.5)))
    fig.add_trace(go.Scatter(x=past.index.tz_convert(TZ), y=past, name="Actual before issue",
                             line=dict(color=ACT, width=1.5, dash="dash")))
    fig.add_vline(x=pd.Timestamp(pick).tz_convert(TZ), line_dash="dash", line_color="#c0392b")
    fig.add_annotation(x=pd.Timestamp(pick).tz_convert(TZ), y=1.02, yref="paper", text="issued", showarrow=False)
    shade_calendar(fig, hist_start, f["target_time"].max())
    fig.update_layout(height=480, yaxis_title="MW", hovermode="x unified", margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    st.caption("Shading: red = public holiday, orange = squeeze day between holiday and weekend, green = school vacation. "
               "The band widens with horizon because weather forecast error grows.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Validity", f["validity"].iloc[0])
    c2.metric("Peak forecast", f"{f['forecast'].max():.1f} MW")
    c3.metric("Energy next 24 h", f"{f.loc[f['horizon_h'] <= 24, 'forecast'].sum():.0f} MWh")
    c4.metric("Short-term correction", f"{f['correction_pct'].iloc[0]:+.1f} %" if "correction_pct" in f and f['correction_pct'].notna().any() else "n/a")
    st.caption(f"Model: {f['model_version'].iloc[0]}")

elif view == "Inputs":
    st.header("Inputs: weather and calendar")
    rng = st.slider("Period", min_value=weather.index.min().to_pydatetime(), max_value=weather.index.max().to_pydatetime(),
                    value=(pd.Timestamp("2025-12-15", tz="UTC").to_pydatetime(), pd.Timestamp("2026-01-01", tz="UTC").to_pydatetime()))
    w = weather.loc[rng[0]:rng[1]]
    col = area
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w.index.tz_convert(TZ), y=truth.loc[rng[0]:rng[1], col], name="Demand (MW)", yaxis="y1",
                             line=dict(color=ACT)))
    fig.add_trace(go.Scatter(x=w.index.tz_convert(TZ), y=w["temp_c"], name="Outdoor temperature (C)", yaxis="y2",
                             line=dict(color="#d35400")))
    shade_calendar(fig, rng[0], rng[1])
    fig.update_layout(height=420, yaxis=dict(title="MW"), yaxis2=dict(title="C", overlaying="y", side="right"),
                      hovermode="x unified", margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=w.index.tz_convert(TZ), y=w["wind_ms"], name="Wind (m/s)"))
    fig2.add_trace(go.Scatter(x=w.index.tz_convert(TZ), y=w["solar_wm2"] / 100, name="Solar (100 W/m2)"))
    fig2.update_layout(height=260, hovermode="x unified", margin=dict(t=10))
    st.plotly_chart(fig2, width="stretch")
    idx = pd.date_range(rng[0], rng[1], freq="D", tz="UTC")
    cal = hourly_calendar(idx, TZ)[["is_off", "is_holiday", "work_run_len", "off_period_if_bridged", "is_squeeze_day",
                                    "is_school_vacation"]]
    cal.index = cal.index.tz_convert(TZ).date
    st.dataframe(cal, width="stretch")

elif view == "Accuracy":
    st.header("Accuracy by horizon (backtest, only information known at issue time)")
    s = scores.copy()
    fig = go.Figure()
    for a in area_names:
        g = s[s["area"] == a]
        fig.add_trace(go.Scatter(x=g["horizon"].astype(str), y=g["wape_pct"], mode="lines+markers", name=area_names[a],
                                 line=dict(width=3 if a == "plant" else 1.5)))
    fig.update_layout(height=380, yaxis_title="WAPE %", xaxis_title="Forecast horizon", margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(s[s["area"] == area].set_index("horizon").round(2), width="stretch")
    f = fc[fc["area"] == area].dropna(subset=["actual"]).copy()
    f["month"] = f["target_time"].dt.tz_convert(TZ).dt.strftime("%Y-%m")
    f["day_ahead"] = f["horizon_h"].between(13, 36)
    m = f[f["day_ahead"]].groupby("month").apply(
        lambda g: 100 * (g["forecast"] - g["actual"]).abs().sum() / g["actual"].sum(), include_groups=False)
    st.subheader("Day-ahead WAPE by month")
    st.bar_chart(m)

elif view == "Learning":
    st.header("Self-learning: retraining, validation gate and drift alerts")
    lg = log.copy()
    lg["time"] = pd.to_datetime(lg["time"]).dt.tz_convert(TZ)
    if area != "plant":
        lg = lg[lg["area"] == area]
    counts = lg["kind"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Models trained", int(counts.get("trained", 0)))
    c2.metric("Accepted", int(counts.get("accepted", 0)))
    c3.metric("Rejected by gate", int(counts.get("rejected", 0)))
    c4.metric("Drift alerts", int(counts.get("drift_alert", 0)))
    f = fc[fc["area"] == area].dropna(subset=["actual"])
    f = f[f["horizon_h"] <= 48]
    daily = f.groupby(f["target_time"].dt.tz_convert(TZ).dt.date).apply(
        lambda g: 100 * (g["forecast"] - g["actual"]).abs().sum() / g["actual"].sum(), include_groups=False)
    fig = go.Figure(go.Scatter(x=list(daily.index), y=daily.rolling(7, min_periods=1).mean(), name="7-day WAPE, 0-48 h"))
    for _, r in lg[lg["kind"].isin(["accepted", "drift_alert"])].iterrows():
        fig.add_vline(x=r["time"], line_color="#27ae60" if r["kind"] == "accepted" else "#c0392b",
                      line_dash="dot" if r["kind"] == "accepted" else "solid", opacity=0.6)
    for ev in CFG.simulation.get("events", []):
        fig.add_vrect(x0=pd.Timestamp(ev["start"]), x1=pd.Timestamp(ev["start"]) + pd.Timedelta(days=ev.get("days", 2)),
                      fillcolor="rgba(240,160,40,0.15)", line_width=0, annotation_text=ev["type"], annotation_position="top left")
    fig.update_layout(height=380, yaxis_title="WAPE %", margin=dict(t=30))
    st.plotly_chart(fig, width="stretch")
    st.caption("Green dotted = new model accepted, red = drift alert, orange = simulated event.")
    st.dataframe(lg.sort_values("time", ascending=False), width="stretch", hide_index=True)

else:
    st.header("Simulator")
    st.write("The simulated plant has three distribution areas, each read through a different meter type, "
             "and scripted events that test whether the model notices and adapts.")
    st.dataframe(pd.DataFrame([a.__dict__ for a in CFG.areas]).set_index("id"), width="stretch")
    st.subheader("Scripted events")
    st.dataframe(pd.DataFrame(CFG.simulation.get("events", [])), width="stretch", hide_index=True)
    st.info("To change the scenario, edit config/demo_site.yaml, then run `heatforecast simulate` and "
            "`heatforecast backtest`. Interactive event injection from this page is the next step.")
