"""Data loading, validation, and business calculations for the dashboard."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Walmart_Sales.csv"
REQUIRED = ["Store", "Date", "Weekly_Sales", "Holiday_Flag", "Temperature", "Fuel_Price", "CPI", "Unemployment"]
NUMERIC = ["Weekly_Sales", "Holiday_Flag", "Temperature", "Fuel_Price", "CPI", "Unemployment"]
NAVY = "#041e42"
BLUE = "#0071ce"
LIGHT_BLUE = "#eaf4ff"
YELLOW = "#ffc220"
PLOT = dict(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, Arial, sans-serif", color="#25364b", size=11),
            margin=dict(l=22, r=18, t=42, b=38), hoverlabel=dict(bgcolor="#041e42", font_color="#ffffff"))


def load_data():
    df = pd.read_csv(DATA_PATH)
    missing_columns = sorted(set(REQUIRED) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")
    nulls = df[REQUIRED].isna().sum()
    if nulls.any():
        raise ValueError("Missing values found: " + ", ".join(f"{k}={v}" for k, v in nulls.items() if v))
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="raise")
    df["Store"] = df["Store"].astype(int)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="raise")
    if not set(df.Holiday_Flag.unique()).issubset({0, 1}):
        raise ValueError("Holiday_Flag must contain only 0 or 1")
    if df.duplicated(["Store", "Date"]).any():
        raise ValueError("Duplicate Store/Date records found")
    return df.sort_values(["Date", "Store"]).reset_index(drop=True)


DF = load_data()
DATE_MIN, DATE_MAX = DF.Date.min(), DF.Date.max()


def filtered(stores, dates, holiday):
    d = DF
    if stores:
        d = d[d.Store.isin(stores)]
    if dates and len(dates) == 2 and all(dates):
        d = d[d.Date.between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))]
    if holiday == "holiday":
        d = d[d.Holiday_Flag == 1]
    elif holiday == "regular":
        d = d[d.Holiday_Flag == 0]
    return d


def money(value, decimals=0):
    return f"${value:,.{decimals}f}"


def empty_fig(message="No records match the selected filters"):
    fig = go.Figure()
    fig.add_annotation(text=message, x=.5, y=.5, xref="paper", yref="paper", showarrow=False, font=dict(size=15, color="#98a8bf"))
    fig.update_layout(**PLOT, xaxis=dict(visible=False), yaxis=dict(visible=False), height=350)
    return fig


def finish(fig, height=350, currency_axes=()):
    fig.update_layout(**PLOT, height=height, legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.12, x=0))
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="#dce4ed")
    fig.update_yaxes(gridcolor="#edf1f5", zeroline=False, linecolor="#dce4ed")
    for axis in currency_axes:
        getattr(fig.layout, f"{axis}axis").update(tickprefix="$", tickformat=",.0f")
    return fig


def overview_figures(d):
    if d.empty: return [empty_fig()] * 5
    trend = d.groupby("Date", as_index=False).Weekly_Sales.sum().sort_values("Date")
    trend["4-week average"] = trend.Weekly_Sales.rolling(4, min_periods=1).mean()
    a = go.Figure()
    a.add_trace(go.Scatter(x=trend.Date, y=trend.Weekly_Sales, mode="lines", name="Weekly sales", line=dict(color=BLUE, width=2),
                           hovertemplate="%{x|%d %b %Y}<br>Sales: $%{y:,.0f}<extra></extra>"))
    a.add_trace(go.Scatter(x=trend.Date, y=trend["4-week average"], mode="lines", name="4-week average", line=dict(color=YELLOW, width=3, dash="dash"),
                           hovertemplate="%{x|%d %b %Y}<br>4-week avg: $%{y:,.0f}<extra></extra>"))
    a.update_layout(title="Weekly sales trend", xaxis_title="Week", yaxis_title="Total sales across selected stores")
    by_store = d.groupby("Store", as_index=False).Weekly_Sales.sum().sort_values("Weekly_Sales", ascending=True)
    by_store["Performance"] = "Other stores"
    if len(by_store) > 0: by_store.loc[by_store.index[-1], "Performance"] = "Highest"
    if len(by_store) > 1: by_store.loc[by_store.index[0], "Performance"] = "Lowest"
    b = px.bar(by_store, x="Weekly_Sales", y="Store", orientation="h", color="Performance", title="Sales contribution by store",
               color_discrete_map={"Highest": YELLOW, "Lowest": "#8ca0b7", "Other stores": BLUE}, labels={"Store":"Store", "Weekly_Sales":"Total sales"})
    b.update_traces(hovertemplate="Store %{y}<br>Total sales: $%{x:,.0f}<extra></extra>")
    groups = d.groupby("Holiday_Flag").Weekly_Sales.agg(["mean", "std", "count"]).reindex([0,1]).dropna(subset=["mean"])
    labels = ["Non-holiday" if i == 0 else "Holiday" for i in groups.index]
    c = go.Figure(go.Bar(x=labels, y=groups["mean"], marker_color=[BLUE if i == 0 else YELLOW for i in groups.index],
                         error_y=dict(type="data", array=(groups["std"].fillna(0) / groups["count"].pow(.5)).tolist(), visible=True),
                         customdata=groups["count"], hovertemplate="%{x}<br>Avg: $%{y:,.0f}<br>Store-weeks: %{customdata:,}<extra></extra>"))
    c.update_layout(title="Holiday vs non-holiday average", xaxis_title="Week type", yaxis_title="Average sales per store-week")
    hist = px.histogram(d, x="Weekly_Sales", nbins=32, color_discrete_sequence=[BLUE], title="Store-week sales distribution",
                        labels={"Weekly_Sales":"Weekly sales per store", "count":"Number of store-weeks"})
    hist.update_traces(hovertemplate="Sales range: $%{x:,.0f}<br>Store-weeks: %{y}<extra></extra>")
    month = d.assign(Month=d.Date.dt.to_period("M").dt.to_timestamp()).groupby(["Month"], as_index=False).Weekly_Sales.sum()
    month["Year"] = month.Month.dt.year.astype(str)
    e = px.line(month, x="Month", y="Weekly_Sales", color="Year", markers=True, title="Monthly sales trend",
                labels={"Month":"Month", "Weekly_Sales":"Total sales", "Year":"Year"}, color_discrete_sequence=[BLUE, "#48a9e6", YELLOW])
    e.update_traces(hovertemplate="%{x|%b %Y}<br>Total sales: $%{y:,.0f}<extra></extra>")
    return [finish(a, currency_axes=("y",)), finish(b, currency_axes=("x",)), finish(c, currency_axes=("y",)), finish(hist, currency_axes=("x",)), finish(e, currency_axes=("y",))]


def store_figures(d):
    if d.empty: return [empty_fig()] * 5
    avg = d.groupby("Store", as_index=False).Weekly_Sales.mean().sort_values("Weekly_Sales", ascending=False)
    top_data = avg.head(10).sort_values("Weekly_Sales")
    low_data = avg.tail(10).sort_values("Weekly_Sales")
    top = px.bar(top_data, x="Weekly_Sales", y="Store", orientation="h", title="Top 10 by average weekly sales", color_discrete_sequence=[BLUE], labels={"Weekly_Sales":"Avg. weekly sales"})
    bottom = px.bar(low_data, x="Weekly_Sales", y="Store", orientation="h", title="Bottom 10 by average weekly sales", color_discrete_sequence=[YELLOW], labels={"Weekly_Sales":"Avg. weekly sales"})
    average = px.bar(avg.sort_values("Weekly_Sales"), x="Weekly_Sales", y="Store", orientation="h", title="Average weekly sales across stores", color="Weekly_Sales", color_continuous_scale=[[0,"#dceeff"],[1,BLUE]], labels={"Weekly_Sales":"Avg. weekly sales"})
    for fig in (top, bottom, average):
        fig.update_traces(hovertemplate="Store %{y}<br>Average weekly sales: $%{x:,.0f}<extra></extra>")
    trend_stores = avg.Store.head(8).tolist()
    weekly = d[d.Store.isin(trend_stores)].groupby(["Date", "Store"], as_index=False).Weekly_Sales.sum()
    lines = px.line(weekly, x="Date", y="Weekly_Sales", color="Store", title="Weekly sales trend · top 8 selected stores", markers=False,
                    labels={"Date":"Week", "Weekly_Sales":"Weekly sales"}, color_discrete_sequence=[BLUE, "#35a6d9", YELLOW, "#588157", "#8b6ca8", "#df835e", "#597b9f", "#bb9a21"])
    lines.update_traces(hovertemplate="%{x|%d %b %Y}<br>Store %{fullData.name}<br>Sales: $%{y:,.0f}<extra></extra>")
    box = px.box(d, x="Store", y="Weekly_Sales", points=False, title="Weekly sales distribution by store", color_discrete_sequence=[BLUE], labels={"Store":"Store", "Weekly_Sales":"Weekly sales"})
    box.update_traces(hovertemplate="Store %{x}<br>Weekly sales: $%{y:,.0f}<extra></extra>")
    return [finish(top, currency_axes=("x",)), finish(bottom, currency_axes=("x",)), finish(average, currency_axes=("x",)), finish(lines, currency_axes=("y",)), finish(box, currency_axes=("y",))]


def holiday_figures(d):
    if d.empty: return [empty_fig()] * 4
    labels = {0: "Non-holiday", 1: "Holiday"}
    q = d.copy(); q["Week type"] = q.Holiday_Flag.map(labels)
    avg = q.groupby("Week type", as_index=False).Weekly_Sales.mean()
    a = px.bar(avg, x="Week type", y="Weekly_Sales", color="Week type", title="Holiday vs non-holiday sales", color_discrete_map={"Non-holiday": BLUE, "Holiday": YELLOW}, labels={"Weekly_Sales":"Average sales per store-week"})
    a.update_traces(hovertemplate="%{x}<br>Average sales: $%{y:,.0f}<extra></extra>")
    b = px.box(q, x="Week type", y="Weekly_Sales", color="Week type", points=False, title="Holiday sales distribution", color_discrete_map={"Non-holiday": BLUE, "Holiday": YELLOW}, labels={"Weekly_Sales":"Weekly sales per store"})
    b.update_traces(hovertemplate="%{x}<br>Weekly sales: $%{y:,.0f}<extra></extra>")
    by = q.groupby(["Store", "Week type"], as_index=False).Weekly_Sales.mean()
    c = px.line(by, x="Store", y="Weekly_Sales", color="Week type", markers=True, title="Average holiday sales by store", color_discrete_map={"Non-holiday": BLUE, "Holiday": YELLOW}, labels={"Weekly_Sales":"Avg. weekly sales"})
    c.update_traces(hovertemplate="Store %{x}<br>%{fullData.name}: $%{y:,.0f}<extra></extra>")
    total = q.groupby(["Date", "Week type"], as_index=False).Weekly_Sales.sum().sort_values("Date")
    week = px.line(total, x="Date", y="Weekly_Sales", color="Week type", markers=True, title="Weekly sales during holiday periods", color_discrete_map={"Non-holiday": "#b7c9db", "Holiday": YELLOW}, labels={"Date":"Week", "Weekly_Sales":"Total sales"})
    week.update_traces(hovertemplate="%{x|%d %b %Y}<br>%{fullData.name}: $%{y:,.0f}<extra></extra>")
    return [finish(a, currency_axes=("y",)), finish(b, currency_axes=("y",)), finish(c, currency_axes=("y",)), finish(week, currency_axes=("y",))]


def economic_figures(d):
    if d.empty: return [empty_fig()] * 5
    titles = {"Temperature": "Temperature", "Fuel_Price": "Fuel price", "CPI": "CPI", "Unemployment": "Unemployment"}
    figs = []
    for col, title in titles.items():
        f = px.scatter(d, x=col, y="Weekly_Sales", opacity=.55, trendline="ols" if d[col].nunique() > 1 and len(d) > 2 else None,
                       color_discrete_sequence=[BLUE], title=f"Weekly sales vs {title}", custom_data=["Store", "Date"],
                       labels={col:title, "Weekly_Sales":"Weekly sales"})
        f.update_traces(hovertemplate=f"Store %{{customdata[0]}} · %{{customdata[1]|%d %b %Y}}<br>{title}: %{{x:,.2f}}<br>Weekly sales: $%{{y:,.0f}}<extra></extra>")
        f.update_layout(xaxis_title=title, yaxis_title="Weekly sales per store")
        figs.append(finish(f, currency_axes=("y",)))
    corr = d[NUMERIC].corr(numeric_only=True)
    corr = corr.rename(columns={"Weekly_Sales":"Weekly sales", "Holiday_Flag":"Holiday flag", "Temperature":"Temperature", "Fuel_Price":"Fuel price", "Unemployment":"Unemployment", "CPI":"CPI"}, index={"Weekly_Sales":"Weekly sales", "Holiday_Flag":"Holiday flag", "Temperature":"Temperature", "Fuel_Price":"Fuel price", "Unemployment":"Unemployment", "CPI":"CPI"})
    heat_labels = [[f"{value:.2f}" if pd.notna(value) else "N/A" for value in row] for row in corr.to_numpy()]
    h = go.Figure(go.Heatmap(z=corr.to_numpy(), x=corr.columns, y=corr.index, text=heat_labels, texttemplate="%{text}",
                             customdata=heat_labels, zmin=-1, zmax=1,
                             colorscale=[[0,"#7ab8ec"],[.5,"#ffffff"],[1,YELLOW]], colorbar=dict(title="Pearson r"),
                             hovertemplate="%{y} / %{x}<br>Correlation: %{customdata}<extra></extra>"))
    h.update_layout(title="Correlation matrix", xaxis_title="Variable", yaxis_title="Variable")
    figs.append(finish(h))
    return figs


def insights(d):
    if d.empty: return ["No records match the current filters."]
    out = []
    weekly = d.groupby("Date").Weekly_Sales.sum()
    if len(weekly) > 1:
        delta = (weekly.iloc[-1] - weekly.iloc[0]) / weekly.iloc[0] * 100 if weekly.iloc[0] else 0
        out.append(f"Across {len(weekly):,} weeks, total sales changed {delta:+.1f}% from the first to last selected week.")
    h = d.groupby("Holiday_Flag").Weekly_Sales.mean()
    if 0 in h.index and 1 in h.index:
        gap = (h[1] / h[0] - 1) * 100 if h[0] else 0
        out.append(f"Holiday weeks averaged {gap:+.1f}% sales per store-week versus non-holiday weeks in this selection.")
    if d.Store.nunique() > 1:
        sums = d.groupby("Store").Weekly_Sales.sum()
        out.append(f"Store {int(sums.idxmax())} had the highest selected-period total; Store {int(sums.idxmin())} had the lowest. This is a volume comparison, not a contextual performance assessment.")
    return out
