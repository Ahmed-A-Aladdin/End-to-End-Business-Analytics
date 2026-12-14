from dash import Dash, Input, Output, State, dcc, html
import dash_bootstrap_components as dbc
import plotly.graph_objects as go

from analytics import (
    BLUE,
    DF,
    DATE_MAX,
    DATE_MIN,
    YELLOW,
    economic_figures,
    filtered,
    finish,
    holiday_figures,
    insights,
    money,
    overview_figures,
    store_figures,
)
from ml.predictor import VALID_STORES, get_evaluation_summary, predict_weekly_sales

app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP], title="Walmart | Sales Intelligence", suppress_callback_exceptions=True)
server = app.server

PAGES = [
    ("/", "Executive overview", "▦"),
    ("/stores", "Store performance", "▤"),
    ("/holidays", "Holiday analysis", "◷"),
    ("/economics", "Economic factors", "⌁"),
    ("/ml", "Sales prediction", "◈"),
]

def card(title, value, note, icon, tone="blue"):
    return html.Div([
        html.Div([html.Div(title, className="kpi-label"), html.Span(icon, className=f"kpi-icon {tone}")], className="kpi-top"),
        html.Div(value, className="kpi-value"), html.Div(note, className="kpi-note")
    ], className="kpi-card")

def chart(title, question, figure, wide=False):
    fig = figure.to_dict()
    fig.setdefault("layout", {})["title"] = None
    return html.Div([
        html.Div([html.Div(title, className="chart-eyebrow"), html.P(question, className="question")], className="chart-heading"),
        dcc.Graph(figure=fig, config={"displayModeBar": "hover", "displaylogo": False,
                                      "scrollZoom": True, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}, responsive=True)
    ], className="chart-card wide" if wide else "chart-card")

def build_actual_vs_predicted_fig(eval_data):
    y_test = eval_data["y_test"]
    y_pred = eval_data["y_pred"]
    lo = float(min(y_test.min(), y_pred.min()))
    hi = float(max(y_test.max(), y_pred.max()))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_test, y=y_pred, mode="markers", name="Test observations",
        marker=dict(color=BLUE, size=6, opacity=0.5),
        hovertemplate="Actual: $%{x:,.0f}<br>Predicted: $%{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect prediction (y = x)",
        line=dict(color=YELLOW, width=2.5, dash="dash"),
        hoverinfo="skip",
    ))
    fig.update_layout(xaxis_title="Actual Weekly Sales", yaxis_title="Predicted Weekly Sales")
    return finish(fig, currency_axes=("x", "y"))

def ml_page_content():
    eval_data = get_evaluation_summary()
    defaults = eval_data["defaults"]
    kpis = [
        card("Test R² score", f"{eval_data['r2']:.4f}", f"{eval_data['algorithm']} ({eval_data['n_estimators']} trees)", "R²", "blue"),
        card("Mean Absolute Error", money(eval_data["mae"]), "Average test-set error", "±", "yellow"),
        card("Root Mean Squared Error", money(eval_data["rmse"]), "Test-set RMSE", "σ", "blue"),
        card("Prediction Accuracy", f"{eval_data['accuracy_pct']:.2f}%", "100% − MAPE on test split", "✓", "yellow"),
    ]
    model_overview = html.Div([
        html.H3("Model overview & training data"),
        html.Div([
            html.Div([html.Span("•", className="insight-dot"), html.Span(f"Algorithm: {eval_data['algorithm']} (n_estimators={eval_data['n_estimators']}, random_state={eval_data['random_state']}) targeting {eval_data['target']}.")]),
            html.Div([html.Span("•", className="insight-dot"), html.Span(f"Training data: {eval_data['total_rows']:,} store-weeks across {eval_data['n_stores']} stores (80/20 split: {eval_data['train_rows']:,} train / {eval_data['test_rows']:,} test).")]),
            html.Div([html.Span("•", className="insight-dot"), html.Span(f"Features ({eval_data['n_features']}): Holiday_Flag, Temperature, Fuel_Price, CPI, Unemployment, Month & Week (from Date), plus one-hot Store_1..45.")]),
        ], className="insight-box"),
    ], className="insight-panel")

    form_card = html.Div([
        html.Div([
            html.Div("WEEKLY SALES PREDICTOR", className="chart-eyebrow"),
            html.P("Enter store, date, holiday status, and economic indicators matching the trained pipeline.", className="question"),
        ], className="chart-heading"),
        html.Div([
            html.Div([
                html.Label("Store"),
                dcc.Dropdown(
                    id="ml-store",
                    options=[{"label": f"Store {s}", "value": s} for s in VALID_STORES],
                    value=defaults["store"],
                    clearable=False,
                ),
            ], className="ml-field"),
            html.Div([
                html.Label("Date (extracts Month & Week)"),
                dcc.DatePickerSingle(
                    id="ml-date",
                    date=defaults["date"],
                    display_format="DD MMM YYYY",
                ),
            ], className="ml-field"),
            html.Div([
                html.Label("Holiday Flag"),
                dcc.Dropdown(
                    id="ml-holiday",
                    options=[{"label": "0 — Non-holiday week", "value": 0}, {"label": "1 — Holiday week", "value": 1}],
                    value=defaults["holiday_flag"],
                    clearable=False,
                ),
            ], className="ml-field"),
            html.Div([
                html.Label("Temperature (°F)"),
                dcc.Input(id="ml-temp", type="number", value=defaults["temperature"], step=0.1, className="ml-input"),
            ], className="ml-field"),
            html.Div([
                html.Label("Fuel Price ($/gal)"),
                dcc.Input(id="ml-fuel", type="number", value=defaults["fuel_price"], step=0.01, min=0, className="ml-input"),
            ], className="ml-field"),
            html.Div([
                html.Label("CPI"),
                dcc.Input(id="ml-cpi", type="number", value=defaults["cpi"], step=0.01, min=0.01, className="ml-input"),
            ], className="ml-field"),
            html.Div([
                html.Label("Unemployment (%)"),
                dcc.Input(id="ml-unemp", type="number", value=defaults["unemployment"], step=0.01, min=0, max=100, className="ml-input"),
            ], className="ml-field"),
        ], className="ml-form-grid"),
        html.Div([
            html.Button("Predict Weekly Sales", id="ml-predict-btn", n_clicks=0, className="ml-btn"),
        ], className="ml-actions"),
        html.Div(id="ml-prediction-output", className="ml-result-wrap"),
    ], className="chart-card ml-form-card")

    eval_chart = chart(
        "ACTUAL VS PREDICTED (TEST SET)",
        f"Verified model predictions vs actual Weekly_Sales across {eval_data['test_rows']:,} held-out test records.",
        build_actual_vs_predicted_fig(eval_data),
    )
    return html.Div([
        html.Div(kpis, className="kpi-grid"),
        model_overview,
        html.Div([form_card, eval_chart], className="chart-grid"),
    ], className="page-wrap")

def layout():
    return html.Div([
        dcc.Location(id="url"),
        html.Aside([
            html.Div([html.Img(src="/assets/walmart_logo.png", className="brand-logo"), html.Div([html.Div("Walmart", className="brand-title"), html.Div("SALES INTELLIGENCE", className="brand-sub")])], className="brand"),
            html.Div("ANALYTICS", className="nav-caption"),
            html.Nav([dcc.Link([html.Span(icon, className="nav-icon"), html.Span(label)], href=path, className="nav-link", id=f"nav-{i}") for i,(path,label,icon) in enumerate(PAGES)]),
            html.Div([html.Div("DATASET", className="nav-caption"), html.Div([html.Span(className="status-dot"), "Verified data"], className="data-status"), html.Div(f"{len(DF):,} store-weeks", className="side-stat"), html.Div(f"{DF.Store.nunique()} stores", className="side-sub"), html.Div(f"{DATE_MIN:%b %Y} – {DATE_MAX:%b %Y}", className="side-sub")], className="side-footer")
        ], className="sidebar"),
        html.Main([
          html.Header([html.Div([html.Div("WALMART STORES  /  SALES PERFORMANCE", className="eyebrow"), html.H1(id="page-title")]), html.Div([html.Span(className="live-dot"), html.Span("Filters update all charts", id="header-tag-text")], className="header-tag")], className="topbar"),
          html.Div([
            html.Div([html.Label("Store selection"), dcc.Dropdown(id="store-filter", options=[{"label":"All stores", "value":-1}]+[{"label":f"Store {s}","value":int(s)} for s in sorted(DF.Store.unique())], value=[-1], multi=True, clearable=False)], className="filter-item store-select"),
            html.Div([html.Label("Reporting period"), dcc.DatePickerRange(id="date-filter", min_date_allowed=DATE_MIN, max_date_allowed=DATE_MAX, start_date=DATE_MIN, end_date=DATE_MAX, display_format="DD MMM YYYY", minimum_nights=0)], className="filter-item"),
            html.Div([html.Label("Week classification"), dcc.Dropdown(id="holiday-filter", options=[{"label":"All weeks","value":"all"},{"label":"Holiday weeks","value":"holiday"},{"label":"Non-holiday weeks","value":"regular"}], value="all", clearable=False)], className="filter-item holiday-select")
          ], id="filters-bar", className="filters"),
          html.Div(id="page-content")], className="main")], className="app-shell")

app.layout = layout

@app.callback(
    Output("page-content", "children"),
    Output("page-title", "children"),
    Output("filters-bar", "style"),
    Output("header-tag-text", "children"),
    Output("nav-0", "className"),
    Output("nav-1", "className"),
    Output("nav-2", "className"),
    Output("nav-3", "className"),
    Output("nav-4", "className"),
    Input("url", "pathname"),
    Input("store-filter", "value"),
    Input("date-filter", "start_date"),
    Input("date-filter", "end_date"),
    Input("holiday-filter", "value"),
)
def render(path, stores, start, end, holiday):
    names = dict((p, n) for p, n, _ in PAGES)
    active = path if path in names else "/"
    nav_classes = ["nav-link active" if p == active else "nav-link" for p, _, _ in PAGES]

    if active == "/ml":
        return ml_page_content(), names[active], {"display": "none"}, "Random Forest inference", *nav_classes

    stores = stores or [-1]
    if -1 in stores:
        if stores[-1] == -1:
            stores = None
        else:
            stores = [s for s in stores if s != -1]
    d = filtered(stores, [start, end], holiday)
    if d.empty:
        kpis = [card("Total sales", "$0", "Selected period", "$", "blue"), card("Avg. weekly sales / store", "$0", "Per store-week", "↗", "yellow"), card("Highest weekly sales", "$0", "Single store-week", "★", "blue"), card("Stores included", "0", "No matching records", "▦", "yellow")]
        content = html.Div([html.Div(kpis, className="kpi-grid"), html.Div("No records match these filters. Adjust the store, date range, or week type.", className="empty-state")], className="page-wrap")
        return content, names[active], {}, "Filters update all charts", *nav_classes
    total = d.Weekly_Sales.sum(); avg = d.Weekly_Sales.mean(); high = d.Weekly_Sales.max(); nstores = d.Store.nunique()
    kpis = [card("Total sales", money(total), f"{len(d):,} store-weeks", "∑", "blue"), card("Avg. weekly sales / store", money(avg), "Mean of selected store-weeks", "↗", "yellow"), card("Highest weekly sales", money(high), f"Store {int(d.loc[d.Weekly_Sales.idxmax(),'Store'])}", "★", "blue"), card("Stores included", f"{nstores}", "In current selection", "▦", "yellow")]
    bullets = html.Div([html.Div([html.Span("•", className="insight-dot"), html.Span(x)]) for x in insights(d)], className="insight-box")
    if active == "/":
        figs = overview_figures(d)
        charts = [chart("WEEKLY SALES TREND", "Total sales across selected stores, with a rolling four-week average.", figs[0], True), chart("STORE CONTRIBUTION", "Stores ranked by total sales in the selected period.", figs[1]), chart("HOLIDAY LIFT", "Mean store-week sales by holiday classification; bars show standard error.", figs[2]), chart("SALES DISTRIBUTION", "How many store-weeks fall into each sales range?", figs[3]), chart("MONTHLY SALES", "Monthly totals grouped by year for seasonal and year-over-year comparison.", figs[4], True)]
    elif active == "/stores":
        figs = store_figures(d)
        charts = [chart("TOP 10 STORES", "Ranked by mean weekly sales across the selected period.", figs[0]), chart("BOTTOM 10 STORES", "Ranked by mean weekly sales; review store context before drawing conclusions.", figs[1]), chart("STORE COMPARISON", "Mean sales per store-week across all stores in the selection.", figs[2], True), chart("WEEKLY STORE TRENDS", "Weekly trend for the eight highest-volume selected stores.", figs[3], True), chart("STORE SALES DISTRIBUTION", "Median, quartiles, and range of weekly sales by store.", figs[4], True)]
    elif active == "/holidays":
        figs = holiday_figures(d)
        charts = [chart("AVERAGE SALES COMPARISON", "Mean sales for flagged holiday weeks versus regular weeks.", figs[0]), chart("WEEKLY SALES DISTRIBUTION", "Compare the spread and median for each week classification.", figs[1]), chart("STORE-LEVEL HOLIDAY COMPARISON", "Holiday and regular week averages for each selected store.", figs[2], True), chart("HOLIDAY PERIOD TIMELINE", "Weekly totals over time; holiday-flagged weeks are highlighted.", figs[3], True)]
    else:
        figs = economic_figures(d)
        charts = [chart("TEMPERATURE", "Observed temperature and weekly store sales; association does not establish cause.", figs[0]), chart("FUEL PRICE", "Fuel price and weekly sales for each filtered store-week.", figs[1]), chart("CONSUMER PRICE INDEX", "CPI values and weekly sales for each filtered store-week.", figs[2]), chart("UNEMPLOYMENT", "Unemployment and weekly sales for each filtered store-week.", figs[3]), chart("ECONOMIC CORRELATIONS", "Pearson correlations for sales and economic variables; correlation is not causation.", figs[4], True)]
    content = html.Div([html.Div(kpis, className="kpi-grid"), html.Div([html.H3("Selection insights"), bullets], className="insight-panel"), html.Div(charts, className="chart-grid")], className="page-wrap")
    return content, names[active], {}, "Filters update all charts", *nav_classes

@app.callback(
    Output("ml-prediction-output", "children"),
    Input("ml-predict-btn", "n_clicks"),
    State("ml-store", "value"),
    State("ml-date", "date"),
    State("ml-holiday", "value"),
    State("ml-temp", "value"),
    State("ml-fuel", "value"),
    State("ml-cpi", "value"),
    State("ml-unemp", "value"),
)
def run_prediction(n_clicks, store, date, holiday_flag, temperature, fuel_price, cpi, unemployment):
    if not n_clicks:
        return html.Div("Configure the inputs above and click Predict Weekly Sales.", className="ml-hint")
    try:
        pred, meta = predict_weekly_sales(store, date, holiday_flag, temperature, fuel_price, cpi, unemployment)
        note = f"Store {int(store)} · {meta['date']} (Month {meta['month']}, Week {meta['week']})"
        return card("Predicted Weekly Sales", money(pred, decimals=2), note, "$", "blue")
    except ValueError as exc:
        return html.Div(str(exc), className="ml-error")
    except Exception as exc:
        return html.Div(f"Prediction failed: {exc}", className="ml-error")

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
