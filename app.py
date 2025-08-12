from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from backend.volume_profile import generate_volume_profile_plot, get_market_signals
from datetime import date, datetime, timedelta
import pandas as pd
import yfinance as yf
from pytz import timezone
import time
import plotly.graph_objects as go
from pymongo import MongoClient
import requests
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import time
from datetime import datetime
import talib
import numpy as np
import mplfinance as mpf
import os
import base64

# Initialize FinBERT
tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
model.eval()

def analyze_sentiment(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    scores = outputs[0][0].softmax(dim=0)
    labels = ['negative', 'neutral', 'positive']
    return labels[scores.argmax()]

def get_news(symbol, from_date, to_date):
    API_KEY = 'd0m06bhr01qpni31p7agd0m06bhr01qpni31p7b0'
    headers = {'X-Finnhub-Token': API_KEY}
    url = f'https://finnhub.io/api/v1/company-news?symbol={symbol}&from={from_date}&to={to_date}'
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Error fetching news: {response.status_code}")
        return []

app = Flask(__name__, static_folder='static')
app.secret_key = 'your_secret_key_here'

@app.context_processor
@app.context_processor
def inject_request():
    return dict(request=request)

def generate_commentary(income_df):
    if income_df is None or income_df.empty:
        return "Financial commentary is unavailable due to lack of data."

    try:
        df = income_df.copy()
        df.columns = df.columns.astype(str)
        df.index = df.index.astype(str)

        # Try to match common variations of Total Revenue and Net Income
        revenue_labels = ["Total Revenue", "TotalRevenue", "Revenue"]
        net_income_labels = ["Net Income", "NetIncome", "Net Income Common Stockholders"]

        def find_label(possible_labels, df_index):
            for label in possible_labels:
                for idx in df_index:
                    if label.lower() in idx.lower():
                        return idx
            return None

        revenue_row = find_label(revenue_labels, df.index)
        net_income_row = find_label(net_income_labels, df.index)

        if not revenue_row or not net_income_row:
            return "Could not identify revenue or net income in the data."

        recent_period = df.columns[-1]
        prior_period = df.columns[-2]

        revenue_now = df.at[revenue_row, recent_period]
        revenue_prior = df.at[revenue_row, prior_period]
        net_now = df.at[net_income_row, recent_period]
        net_prior = df.at[net_income_row, prior_period]

        growth = ((revenue_now - revenue_prior) / revenue_prior) * 100 if revenue_prior else 0
        net_margin = (net_now / revenue_now) * 100 if revenue_now else 0

        verdict = "excellent" if net_margin > 20 else "moderate" if net_margin > 10 else "concerning"

        return f"""
        📊 In the most recent period (<b>{recent_period}</b>), the company reported revenue of <b>${revenue_now:,.0f}</b> 
        and net income of <b>${net_now:,.0f}</b>, resulting in a net margin of <b>{net_margin:.2f}%</b>.

        🧮 Revenue grew by <b>{growth:.2f}%</b> compared to the previous period (<b>{prior_period}</b>).

        ✅ Based on these figures, the company's profitability appears <b>{verdict}</b>.
        """
    except Exception as e:
        return f"Could not generate insights due to an error: {e}"


# static credentials
username = 'Titania'
password = 'Mahadev'
db_name  = 'stocks_5_mins_data'
col_name = 'United_States_Market'

# map each ticker to its cluster URL
CLUSTER_MAP = {
    **dict.fromkeys(['CSCO', 'TSLA', 'AAPL', 'CAT', 'WMT'],
                    'titaniacluster.fwxe9u5.mongodb.net'),
    **dict.fromkeys(['GE', 'XOM', 'AXP', 'BA', 'DD', 'HD', 'CVX', 'GS'],
                    'cluster0.92qtk1m.mongodb.net'),
    **dict.fromkeys(['MCD', 'JPM', 'IBM', 'INTC', 'KO', 'MMM', 'JNJ'],
                    'cluster0.xm6ytet.mongodb.net'),
    **dict.fromkeys(['NKE', 'MRK', 'PG', 'TRV', 'UNH', 'MSFT', 'PFE'],
                    'cluster0.izbxvtf.mongodb.net'),
    'V': 'cluster0.igqnlsy.mongodb.net'
}

@app.route('/historical_data')
def historical_data():
    # 1) grab params
    selected_stock = request.args.get("selected_stock", "AAPL")
    start_str      = request.args.get("start_date", "2021-01-01")
    end_str        = request.args.get("end_date",   "2022-01-01")

    # 2) pick the right cluster for this ticker (default to Titania cluster)
    cluster_url = CLUSTER_MAP.get(selected_stock,
        'titaniacluster.fwxe9u5.mongodb.net'
    )
    uri = (
        f"mongodb+srv://{username}:{password}"
        f"@{cluster_url}/{db_name}?retryWrites=true&w=majority"
    )

    # 3) connect & select col
    client = MongoClient(uri)
    col    = client[db_name][col_name]

    # 4) parse dates
    start_dt = datetime.fromisoformat(start_str)
    end_dt   = datetime.fromisoformat(end_str)

    # 5) fetch OHLC via aggregation
    pipeline = [
        {'$match': {
            'stock': selected_stock,
            'DateTime': {'$gte': start_dt, '$lt': end_dt}
        }},
        {'$sort': {'DateTime': 1}},
        {'$project': {
            '_id':      0,
            'DateTime': 1,
            'Open':     1,
            'High':     1,
            'Low':      1,
            'Close':    1
        }}
    ]
    cursor = col.aggregate(pipeline, allowDiskUse=True)
    df     = pd.DataFrame(cursor)

    # 6) build Plotly graph or show “no data”
    if df.empty:
        graph_div = "<p>No data for that range.</p>"
    else:
        df['DateTime'] = pd.to_datetime(df['DateTime'])
        df.set_index('DateTime', inplace=True)

        fig = go.Figure([go.Candlestick(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name=selected_stock
        )])
        fig.update_layout(
            title=f'{selected_stock} 5-Min Candles: {start_str} → {end_str}',
            xaxis_title='Datetime',
            yaxis_title='Price (USD)',
            xaxis_rangeslider_visible=False
        )
        fig.update_xaxes(
            rangebreaks=[
                dict(bounds=["sat","mon"]),
                dict(bounds=[15.9167, 9.5], pattern="hour")
            ]
        )
        graph_div = fig.to_html(full_html=False, include_plotlyjs='cdn')

    # 7) render page
    return render_template(
        'historical_data.html',
        selected_stock=selected_stock,
        start_date=start_str,
        end_date=end_str,
        graph_div=graph_div
    )


@app.route('/news_data')
def news_data():
    selected_stock = request.args.get("selected_stock", "AAPL")
    # TODO: Add logic to fetch news
    return render_template('news_data.html', selected_stock=selected_stock)


# @app.route('/options_activity')
# def options_activity():
#     selected_stock = request.args.get("selected_stock", "AAPL")
#     selected_expiry = request.args.get("expiry", None)

#     ticker = yf.Ticker(selected_stock)
#     expiry_dates = ticker.options

#     if not expiry_dates:
#         return render_template("options_activity.html",
#                                selected_stock=selected_stock,
#                                expiry_dates=[],
#                                selected_expiry=None,
#                                calls=None)

#     if not selected_expiry:
#         selected_expiry = expiry_dates[0]

#     try:
#         opt_chain = ticker.option_chain(selected_expiry)
#         calls = opt_chain.calls

#         # Clean up and format
#         calls = calls.drop(columns=["contractSize", "currency", "inTheMoney"])
#         calls["lastTradeDate"] = calls["lastTradeDate"].astype(str)
#         calls["impliedVolatility"] = (calls["impliedVolatility"] * 100).round(2).astype(str) + "%"
#         calls = calls.fillna(0)

#         calls_records = calls.to_dict(orient='records')
#     except Exception as e:
#         print(f"Error fetching options chain: {e}")
#         calls_records = []

#     return render_template("options_activity.html",
#                            selected_stock=selected_stock,
#                            expiry_dates=expiry_dates,
#                            selected_expiry=selected_expiry,
#                            calls=calls_records)

def interpolate_color(value):
    """Interpolate color from red (low) to green (high)"""
    # Clamp between 0 and 100
    value = max(0, min(100, value))
    r = int(255 * (100 - value) / 100)
    g = int(255 * (value) / 100)
    return f"rgb({r},{g},0)"

@app.route('/options_activity')
def options_activity():
    est = timezone("US/Eastern")
    selected_stock = request.args.get("selected_stock", "AAPL")
    selected_expiry = request.args.get("expiry", None)

    ticker = yf.Ticker(selected_stock)
    expiry_dates = ticker.options

    if not expiry_dates:
        return render_template("options_activity.html",
                               selected_stock=selected_stock,
                               expiry_dates=[],
                               selected_expiry=None,
                               merged=None,
                               max_pain=None)

    if not selected_expiry:
        selected_expiry = expiry_dates[0]

    try:
        opt_chain = ticker.option_chain(selected_expiry)
        calls = opt_chain.calls
        puts = opt_chain.puts

        # Clean up
        for df in [calls, puts]:
            time.sleep(1)
            df.drop(columns=["contractSize", "currency", "inTheMoney"], inplace=True, errors='ignore')
            df["lastTradeDate"] = pd.to_datetime(df["lastTradeDate"]).dt.tz_convert("US/Eastern").dt.strftime('%Y-%m-%d %H:%M:%S %Z')
            df["impliedVolatility"] = (df["impliedVolatility"] * 100).round(2).astype(str) + "%"
            df["change"] = df["change"].round(2)
            df["percentChange"] = df["percentChange"].round(2)
            df["volume"] = df["volume"].fillna(0).astype(int)
            df["openInterest"] = df["openInterest"].fillna(0).astype(int)

        # Merge
        calls = calls.add_prefix("call_")
        puts = puts.add_prefix("put_")
        merged = pd.merge(calls, puts, left_on="call_strike", right_on="put_strike", how="outer").fillna("-")

        # Fix numeric types
        merged["call_strike"] = pd.to_numeric(merged["call_strike"], errors="coerce")
        merged["put_strike"] = pd.to_numeric(merged["put_strike"], errors="coerce")
        merged["strike"] = merged["call_strike"].combine_first(merged["put_strike"])

        for col in ["call_volume", "put_volume", "call_openInterest", "put_openInterest"]:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0).astype(int)

        # Max Pain calculation
        unique_strikes = merged["strike"].dropna().unique()


        # Max Pain breakdown: calls, puts, total
        call_pain = {}
        put_pain = {}
        total_pain = {}

        for strike in unique_strikes:
            calls_at_loss = merged[merged["strike"] < strike]
            puts_at_loss = merged[merged["strike"] > strike]
            cpain = (calls_at_loss["call_openInterest"] * (strike - calls_at_loss["strike"])).sum()
            ppain = (puts_at_loss["put_openInterest"] * (puts_at_loss["strike"] - strike)).sum()
            call_pain[strike] = cpain
            put_pain[strike] = ppain
            total_pain[strike] = cpain + ppain

        max_pain_strike = min(total_pain, key=total_pain.get) if total_pain else None

        sorted_strikes = sorted(total_pain.keys())
        pain_chart_data = {
            "strikes": [str(s) for s in sorted_strikes],
            "call_pain": [call_pain[s] for s in sorted_strikes],
            "put_pain": [put_pain[s] for s in sorted_strikes],
            "total_pain": [total_pain[s] for s in sorted_strikes],
            "max_pain": str(max_pain_strike) if max_pain_strike else None
        }

        # Color normalization
        for side in ['call', 'put']:
            vol_col = f'{side}_volume'
            oi_col = f'{side}_openInterest'
            merged[f'{side}_vol_color'] = ((merged[vol_col] - merged[vol_col].min()) /
                                           (merged[vol_col].max() - merged[vol_col].min()) * 100).fillna(0).astype(int)
            merged[f'{side}_oi_color'] = ((merged[oi_col] - merged[oi_col].min()) /
                                          (merged[oi_col].max() - merged[oi_col].min()) * 100).fillna(0).astype(int)
            merged[f'{side}_vol_fg'] = merged[f'{side}_vol_color'].apply(interpolate_color)
            merged[f'{side}_oi_fg'] = merged[f'{side}_oi_color'].apply(interpolate_color)

        merged_records = merged.to_dict(orient="records")

    except Exception as e:
        print(f"Error fetching options chain: {e}")
        merged_records = []
        max_pain_strike = None

    return render_template("options_activity.html",
                           selected_stock=selected_stock,
                           expiry_dates=expiry_dates,
                           selected_expiry=selected_expiry,
                           merged=merged_records,
                           max_pain=max_pain_strike,
                           pain_chart=pain_chart_data)

@app.route("/get_option_chart_data")
def get_option_chart_data():
    # breakpoint()
    call_symbol = request.args.get("call")
    put_symbol = request.args.get("put")

    def fetch_prices(symbol):
        try:
            print(symbol)
            ticker = yf.Ticker(symbol)
            # hist = ticker.history(interval="5m", period="1d")
            hist = ticker.history()
            if hist.empty:
                return [], []
            # timestamps = hist.index.strftime('%H:%M').tolist()
            timestamps = hist.index.strftime('%Y-%m-%d').tolist()
            prices = hist["Close"].round(2).fillna(method='ffill').tolist()
            return timestamps, prices
        except Exception as e:
            print(f"Error fetching {symbol}: {e}")
            return [], []

    call_times, call_prices = fetch_prices(call_symbol)
    put_times, put_prices = fetch_prices(put_symbol)
    timestamps = call_times if call_times else put_times

    return jsonify({
        "timestamps": timestamps,
        "calls": call_prices,
        "puts": put_prices
    })

@app.route('/financials')
def financials():
    selected_stock = request.args.get("selected_stock", "AAPL")
    view_type = request.args.get("view", "annual")  # 'annual' or 'quarterly'

    ticker = yf.Ticker(selected_stock)

    try:
        financials = {
            "income": ticker.financials.T if view_type == "annual" else ticker.quarterly_financials.T,
            "balance": ticker.balance_sheet.T if view_type == "annual" else ticker.quarterly_balance_sheet.T,
            "cashflow": ticker.cashflow.T if view_type == "annual" else ticker.quarterly_cashflow.T,
        }

        for key in financials:
            financials[key].index = financials[key].index.astype(str)
    except Exception as e:
        print(f"Failed to fetch financials: {e}")
        financials = {}

    commentary = generate_commentary(financials.get("income", pd.DataFrame()))

    return render_template("financials.html",
                           selected_stock=selected_stock,
                           view_type=view_type,
                           income_df=financials.get("income"),
                           balance_df=financials.get("balance"),
                           cashflow_df=financials.get("cashflow"),
                           commentary=commentary)

# Simulated user store
users = {
    "admin@gmail.com": {"first_name": "Admin", "last_name": "User", "password": "Admin123"},
    "user1@gmail.com": {"first_name": "User", "last_name": "One", "password": "User123"}
}

@app.route('/', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        if email in users and users[email]['password'] == password:
            flash('Login successful!', 'success')
            return redirect(url_for('faq'))
        else:
            flash('Invalid email or password', 'danger')
            return redirect(url_for('login'))
    return render_template('index.html')

@app.route("/realtime_trader")
def realtime_trader():
    selected_stock = request.args.get("selected_stock", "AAPL")
    return render_template("realtime_trader.html", symbol=selected_stock)

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/blog')
def blog():
    blog_cards = [
        "Introduction to Options",
        "Introduction to Futures",
        "Call/Put Options Buying",
        "Call/Put Options Selling",
        "Options Greek - Delta",
        "Options Greek - Vega",
        "Options Greek - Theta",
        "Options Greek - Gamma",
        "Greeks Calculation Python/R",
        "Buying Strategies Automation",
        "Selling Strategies Automation",
        "Risk Management"
    ]
    return render_template('blog.html', blog_cards=blog_cards)

@app.route('/faq')
def faq():
    return render_template('faq.html')

@app.route('/strategies')
def strategies():
    strategies_cards = [
        "Reds Brahmos", "Reds Rocket", "Sweths Violation", "Gap up", "Gap down",
        "5 Candle ABC", "3 Candle ABC", "Volume Breakout", "Calendar spread",
        "9:20 straddle", "IV Premium Eater", "Long/Short Straddle"
    ]
    return render_template('strategies.html', strategies_cards=strategies_cards)

@app.route('/volume-profile', methods=['GET'])
def volume_profile():
    ticker = request.args.get('ticker', 'AAPL')
    start_date_str = request.args.get('start_date', datetime.today().strftime('%Y-%m-%d'))
    start_date = datetime.strptime(start_date_str, '%Y-%m-%d').date()

    candle_html, profile_html, market_signals_df = generate_volume_profile_plot(ticker, start_date)
    market_signals = market_signals_df.to_dict('records') if not market_signals_df.empty else []
    for signal in market_signals:
        signal['Value'] = round(signal['Value'], 2)

    # Smart Money Concepts Summary
    timeframes = {"5m": "7d", "15m": "30d", "1h": "60d", "1d": "10y"}
    resampling_frequencies = {"5m": "5T", "15m": "15T", "1h": "1H", "1d": "D"}
    smc_summary = []

    for tf, period in timeframes.items():
        data = yf.download(ticker, interval=tf, period=period, progress=False)
        if not data.empty:
            ohlc = data[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
            ohlc.columns = ['open', 'high', 'low', 'close', 'volume']
            ohlc.reset_index(inplace=True)
            ohlc.rename(columns={ohlc.columns[0]: 'datetime'}, inplace=True)
            ohlc['datetime'] = pd.to_datetime(ohlc['datetime'])
            ohlc.set_index('datetime', inplace=True)

            close_price = ohlc['close'].iloc[-1]
            swing_points = smc.swing_highs_lows(ohlc)

            result = {
                "Timeframe": tf,
                "Close Price": round(close_price, 2),
                "Levels": []
            }

            indicators = {
                "Fair Value Gaps": smc.fvg(ohlc, join_consecutive=False),
                "Swing Highs and Lows": swing_points,
                "BOS/CHOCH": smc.bos_choch(ohlc, swing_points, close_break=True),
                "Order Blocks": smc.ob(ohlc, swing_points, close_mitigation=False),
                "Liquidity": smc.liquidity(ohlc, swing_points, range_percent=0.01),
                "Previous Highs and Lows": smc.previous_high_low(ohlc, time_frame=resampling_frequencies[tf])
            }

            for name, df in indicators.items():
                if isinstance(df, pd.DataFrame) and not df.empty:
                    col = 'Level' if 'Level' in df.columns else df.columns[0]
                    upper = df[df[col] > close_price][col].min()
                    lower = df[df[col] < close_price][col].max()
                    result["Levels"].append({
                        "Indicator": name,
                        "Upper": round(upper, 2) if pd.notna(upper) else "N/A",
                        "Lower": round(lower, 2) if pd.notna(lower) else "N/A"
                    })
            smc_summary.append(result)

    return render_template('volume_profile.html',
                       candle_html=candle_html,
                       profile_html=profile_html,
                       market_signals=market_signals,
                       ticker=ticker,
                       start_date_str=start_date_str,
                       smc_summary=smc_summary)

@app.route('/valuation', methods=['GET'])
def valuation():
    print("inside us_get_infobox_data")
    selected_stock = request.args.get("selected_stock", "AAPL")
    print(selected_stock)

    try:
        symbol = selected_stock
        ticker = yf.Ticker(symbol)
        info = ticker.info  # or ticker.get_info() in newer yfinance versions

        print("Fetched data from Yahoo Finance")

        data = {
            'About': info.get('longBusinessSummary', 'N/A'),
            'CEO': info.get('companyOfficers', [{}])[0].get('name', 'N/A') if info.get('companyOfficers') else 'N/A',
            'Employees': info.get('fullTimeEmployees', 'N/A'),
            'Headquarters': f"{info.get('city', 'N/A')}, {info.get('state', 'N/A')}",
            'Founded': info.get('founded', 'N/A'),
            'Market Cap': info.get('marketCap', 'N/A'),
            'PE Ratio': info.get('trailingPE', 'N/A'),
            'Avg Volume': info.get('averageVolume', 'N/A'),
            'High Today': info.get('dayHigh', 'N/A'),
            'Low Today': info.get('dayLow', 'N/A'),
            'Open Price': info.get('open', 'N/A'),
            'Volume': info.get('volume', 'N/A'),
            '52 Week High': info.get('fiftyTwoWeekHigh', 'N/A'),
            '52 Week Low': info.get('fiftyTwoWeekLow', 'N/A')
        }
    except Exception as e:
        print(f"Error fetching data: {e}")
        data = {}

    return render_template('valuation.html', data=data, selected_stock=selected_stock)

@app.route('/company_overview')
def company_overview():
    selected_stock = request.args.get("selected_stock", "AAPL")
    return render_template('company_overview.html', selected_stock=selected_stock)


@app.route('/ict_trading')
def ict_trading():
    selected_date = request.args.get("selected_date", datetime.now().strftime("%Y-%m-%d"))

    # MongoDB connection
    mongo_uri = "mongodb+srv://titaniatraders7:Mahadev_143@cluster0.kafx1p4.mongodb.net/"
    client = MongoClient(mongo_uri)
    db = client["Market_Alerts"]
    collection = db["ICT_Signals_Daily"]

    # Parse selected date
    date_obj = datetime.strptime(selected_date, "%Y-%m-%d")
    start_dt = datetime(date_obj.year, date_obj.month, date_obj.day)
    end_dt = start_dt + timedelta(days=1)

    # Convert to string if MongoDB stores it as string
    start_str = start_dt.strftime("%Y-%m-%d")
    
    # Use regex or range filter on ISO string
    query = {
        "Datetime": {"$regex": f"^{start_str}"}
    }

    # cursor = collection.find(query, {"_id": 0, "Stock": 1, "Strategy": 1, "Signal": 1, "Datetime": 1})
    cursor = collection.find(query, {"_id": 0})  

    signals = []
    for doc in cursor:
        # If string, convert to datetime
        if isinstance(doc['Datetime'], str):
            try:
                doc['Datetime'] = datetime.fromisoformat(doc['Datetime'])
            except:
                doc['Datetime'] = datetime.strptime(doc['Datetime'], "%Y-%m-%d %H:%M:%S")
        signals.append(doc)

    # Sort by datetime descending
    signals.sort(key=lambda x: x['Datetime'], reverse=True)

    return render_template(
        'ict_trading.html',
        selected_date=selected_date,
        signals=signals
    )

# @app.route('/candle_stick_research')
# def candle_stick_research():
#     selected_stock = request.args.get("selected_stock", "AAPL")
#     return render_template('candle_stick_research.html', selected_stock=selected_stock)


# @app.route('/traditional_signals')
# def traditional_signals():

#     # 1) grab the stock/tab if you need it
#     selected_stock = request.args.get("selected_stock", "AAPL")

#     # 2) determine today and the date filter
#     today = date.today().isoformat()
#     selected_date = request.args.get("selected_date", today)

#     # 3) connect directly to your single cluster
#     username    = 'Titania'
#     password    = 'Mahadev'
#     cluster_url = 'cluster0.zq3w2cn.mongodb.net'
#     db_name     = 'United_States_Titania_Trading'
#     col_name    = 'final_orders_raw_data'

#     uri = (
#         f"mongodb+srv://{username}:{password}"
#         f"@{cluster_url}/{db_name}"
#         f"?retryWrites=true&w=majority"
#     )
#     client = MongoClient(uri)
#     col = client[db_name][col_name]

#     # 4) pull only that date’s orders
#     cursor = col.find({'execution_date': selected_date})
#     df = pd.DataFrame(list(cursor))

#     # 5) clean up & convert timezone
#     if not df.empty:
#         df = df.drop(columns=['_id'], errors='ignore')
#         if 'Datetime' in df.columns:
#             # assume your stored Datetime is UTC-naive or UTC; force UTC then convert
#             df['Datetime'] = (
#                 pd.to_datetime(df['Datetime'], utc=True)
#                   .dt.tz_convert('US/Eastern')
#                   .dt.strftime('%Y-%m-%d %H:%M:%S')
#             )

#     # 6) render as an HTML table for DataTables
#     table_html = ""
#     if not df.empty:
#         table_html = df.to_html(
#             classes="display",
#             table_id="signals_table",
#             index=False,
#             na_rep=""
#         )

#     # 7) render your single template
#     return render_template(
#         'traditional_signals.html',
#         selected_stock=selected_stock,
#         today=today,
#         selected_date=selected_date,
#         table_html=table_html
#     )

@app.route('/traditional_signals')
def traditional_signals():
    selected_stock = request.args.get('selected_stock', 'AAPL')
    selected_date = request.args.get('selected_date', '')
    max_date = datetime.now().strftime('%Y-%m-%d')

    # MongoDB connection details
    username = 'Titania'
    password = 'Mahadev'
    cluster_url = 'cluster0.zq3w2cn.mongodb.net'
    database_name = 'United_States_Titania_Trading'
    collection_name = 'final_orders_raw_data'

    # Connect to MongoDB
    uri = f"mongodb+srv://{username}:{password}@{cluster_url}/{database_name}?retryWrites=true&w=majority"
    client = MongoClient(uri)
    collection = client[database_name][collection_name]

    # Query based on selected date if provided
    if selected_date:
        cursor = collection.find({'execution_date': selected_date})
        df = pd.DataFrame(list(cursor))
    else:
        df = pd.DataFrame()

    # Drop _id column if present
    if '_id' in df.columns:
        df = df.drop(columns=['_id'])

    # Make sure the column name is exactly “Datetime” (case-sensitive)
    if not df.empty and 'Datetime' in df.columns:
        # 1) Parse as UTC, force tz-awareness
        df['Datetime'] = pd.to_datetime(df['Datetime'], utc=True)

        # Quick sanity-check: show dtype and a sample value in UTC
        print("🚀 BEFORE TZ_CONVERT:", df['Datetime'].dtype, df['Datetime'].iloc[0])

        # 2) Convert to US/Eastern
        df['Datetime'] = df['Datetime'].dt.tz_convert('US/Eastern')

        df = df.sort_values('Datetime',ascending=True)

    # Convert DataFrame to HTML
    data_html = df.to_html(classes='display', table_id='signals_table', index=False) if not df.empty else ""

    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')

    if start_date and end_date:
        historical_df = fetch_signals(selected_stock, start_date, end_date)
        historical_data_html = historical_df.to_html(classes='display', table_id='historical_signals_table', index=False) if not historical_df.empty else "<p>No historical data available for the selected date range.</p>"
    else:
        historical_data_html = ""

    return render_template(
        "traditional_signals.html",
        selected_stock=selected_stock,
        selected_date=selected_date,
        max_date=max_date,
        data_html=data_html,
        historical_data_html=historical_data_html
    )


def fetch_signals(stock, start_date, end_date):
    """
    Fetch records from Traditional_Signals collection based on stock and date range.

    stock: string, stock symbol to filter
    start_date: string, e.g. '2025-05-01'
    end_date: string, e.g. '2025-05-31'
    """
    try:
        # MongoDB connection details
        username = "titaniatraders7"
        password = "Mahadev_143"
        cluster_url = "cluster0.kafx1p4.mongodb.net"
        database_name = "five_minute_signals"
        collection_name = "Traditional_Signals"

        # MongoDB connection URI
        uri = f"mongodb+srv://{username}:{password}@{cluster_url}/?retryWrites=true&w=majority"

        # Connect to MongoDB
        client = MongoClient(uri)
        db = client[database_name]
        collection = db[collection_name]

        # Convert start and end to pandas Timestamps
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)

        # Build query
        query = {
            "Stock": stock,
            # "Datetime": {
            #     "$gte": start_dt.isoformat(),
            #     "$lte": end_dt.isoformat()
            # }
        }

        # Fetch matching documents
        cursor = collection.find(query)

        # Convert to DataFrame
        data = list(cursor)
        df = pd.DataFrame(data)
        
        # Drop MongoDB internal ID if present
        if "_id" in df.columns:
            df.drop(columns=["_id"], inplace=True)

            df = df.sort_values('DateTime',ascending=True)

        return df
    except Exception as e:
        print(f"Error fetching historical signals: {e}")
        return pd.DataFrame()
    
@app.route('/historical_traditional_signals')
def historical_traditional_signals():
    selected_stock = request.args.get('selected_stock', 'AAPL')
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    max_date = datetime.now().strftime('%Y-%m-%d')

    historical_df = pd.DataFrame()
    if start_date and end_date:
        historical_df = fetch_signals(selected_stock, start_date, end_date)


        historical_df = historical_df.tail(10)
    
    historical_data_html = historical_df.to_html(classes='display', table_id='historical_signals_table', index=False) if not historical_df.empty else "<p>No historical data available for the selected date range.</p>"

    return render_template(
        "historical_traditional_signals.html",
        selected_stock=selected_stock,
        historical_data_html=historical_data_html,
        start_date=start_date,
        end_date=end_date,
        max_date=max_date
    )


# get list of all TA-Lib pattern recognition functions
PATTERN_FUNCS = talib.get_function_groups()['Pattern Recognition']



# List of candlestick patterns available in TA-Lib with explanations and suggestions
patterns = {
    'CDL2CROWS': (talib.CDL2CROWS, "Two Crows: Potential bearish reversal pattern.", "Sell stock"),
    'CDL3BLACKCROWS': (talib.CDL3BLACKCROWS, "Three Black Crows: Indicates strong bearish sentiment.", "Sell stock"),
    'CDL3INSIDE': (talib.CDL3INSIDE, "Three Inside Up/Down: Potential trend reversal.", "Watch closely"),
    'CDL3LINESTRIKE': (talib.CDL3LINESTRIKE, "Three-Line Strike: Continuation pattern.", "Hold stock"),
    'CDL3OUTSIDE': (talib.CDL3OUTSIDE, "Three Outside Up/Down: Strong trend reversal.", "Watch closely"),
    'CDL3STARSINSOUTH': (talib.CDL3STARSINSOUTH, "Three Stars In The South: Bullish reversal.", "Buy stock"),
    'CDL3WHITESOLDIERS': (talib.CDL3WHITESOLDIERS, "Three White Soldiers: Indicates strong bullish sentiment.", "Buy stock"),
    'CDLABANDONEDBABY': (talib.CDLABANDONEDBABY, "Abandoned Baby: Strong reversal signal.", "Watch closely"),
    'CDLADVANCEBLOCK': (talib.CDLADVANCEBLOCK, "Advance Block: Potential bearish reversal.", "Sell stock"),
    'CDLBELTHOLD': (talib.CDLBELTHOLD, "Belt-hold: Trend reversal pattern.", "Watch closely"),
    'CDLBREAKAWAY': (talib.CDLBREAKAWAY, "Breakaway: Potential reversal.", "Watch closely"),
    'CDLCLOSINGMARUBOZU': (talib.CDLCLOSINGMARUBOZU, "Closing Marubozu: Continuation pattern.", "Hold stock"),
    'CDLCONCEALBABYSWALL': (talib.CDLCONCEALBABYSWALL, "Concealing Baby Swallow: Bullish reversal.", "Buy stock"),
    'CDLCOUNTERATTACK': (talib.CDLCOUNTERATTACK, "Counterattack: Reversal pattern.", "Watch closely"),
    'CDLDARKCLOUDCOVER': (talib.CDLDARKCLOUDCOVER, "Dark Cloud Cover: Bearish reversal.", "Sell stock"),
    'CDLDOJI': (talib.CDLDOJI, "Doji: Indicates indecision.", "Watch closely"),
    'CDLDOJISTAR': (talib.CDLDOJISTAR, "Doji Star: Potential reversal.", "Watch closely"),
    'CDLDRAGONFLYDOJI': (talib.CDLDRAGONFLYDOJI, "Dragonfly Doji: Bullish reversal.", "Buy stock"),
    'CDLENGULFING': (talib.CDLENGULFING, "Engulfing: Strong reversal pattern.", "Watch closely"),
    'CDLEVENINGDOJISTAR': (talib.CDLEVENINGDOJISTAR, "Evening Doji Star: Bearish reversal.", "Sell stock"),
    'CDLEVENINGSTAR': (talib.CDLEVENINGSTAR, "Evening Star: Bearish reversal.", "Sell stock"),
    'CDLGAPSIDESIDEWHITE': (talib.CDLGAPSIDESIDEWHITE, "Up/Down-gap side-by-side white lines: Continuation pattern.", "Hold stock"),
    'CDLGRAVESTONEDOJI': (talib.CDLGRAVESTONEDOJI, "Gravestone Doji: Bearish reversal.", "Sell stock"),
    'CDLHAMMER': (talib.CDLHAMMER, "Hammer: Bullish reversal.", "Buy stock"),
    'CDLHANGINGMAN': (talib.CDLHANGINGMAN, "Hanging Man: Bearish reversal.", "Sell stock"),
    'CDLHARAMI': (talib.CDLHARAMI, "Harami: Reversal pattern.", "Watch closely"),
    'CDLHARAMICROSS': (talib.CDLHARAMICROSS, "Harami Cross: Stronger reversal pattern.", "Watch closely"),
    'CDLHIGHWAVE': (talib.CDLHIGHWAVE, "High-Wave: Indicates indecision.", "Watch closely"),
    'CDLHIKKAKE': (talib.CDLHIKKAKE, "Hikkake: Continuation pattern.", "Hold stock"),
    'CDLHIKKAKEMOD': (talib.CDLHIKKAKEMOD, "Modified Hikkake: Continuation pattern.", "Hold stock"),
    'CDLHOMINGPIGEON': (talib.CDLHOMINGPIGEON, "Homing Pigeon: Bullish reversal.", "Buy stock"),
    'CDLIDENTICAL3CROWS': (talib.CDLIDENTICAL3CROWS, "Identical Three Crows: Strong bearish reversal.", "Sell stock"),
    'CDLINNECK': (talib.CDLINNECK, "In-Neck: Continuation pattern.", "Hold stock"),
    'CDLINVERTEDHAMMER': (talib.CDLINVERTEDHAMMER, "Inverted Hammer: Bullish reversal.", "Buy stock"),
    'CDLKICKING': (talib.CDLKICKING, "Kicking: Strong trend reversal.", "Watch closely"),
    'CDLKICKINGBYLENGTH': (talib.CDLKICKINGBYLENGTH, "Kicking by length: Reversal pattern.", "Watch closely"),
    'CDLLADDERBOTTOM': (talib.CDLLADDERBOTTOM, "Ladder Bottom: Bullish reversal.", "Buy stock"),
    'CDLLONGLEGGEDDOJI': (talib.CDLLONGLEGGEDDOJI, "Long Legged Doji: Indicates indecision.", "Watch closely"),
    'CDLLONGLINE': (talib.CDLLONGLINE, "Long Line Candle: Indicates strong sentiment.", "Watch closely"),
    'CDLMARUBOZU': (talib.CDLMARUBOZU, "Marubozu: Strong continuation.", "Hold stock"),
    'CDLMATCHINGLOW': (talib.CDLMATCHINGLOW, "Matching Low: Bullish reversal.", "Buy stock"),
    'CDLMATHOLD': (talib.CDLMATHOLD, "Mat Hold: Continuation pattern.", "Hold stock"),
    'CDLMORNINGDOJISTAR': (talib.CDLMORNINGDOJISTAR, "Morning Doji Star: Bullish reversal.", "Buy stock"),
    'CDLMORNINGSTAR': (talib.CDLMORNINGSTAR, "Morning Star: Bullish reversal.", "Buy stock"),
    'CDLONNECK': (talib.CDLONNECK, "On-Neck: Continuation pattern.", "Hold stock"),
    'CDLPIERCING': (talib.CDLPIERCING, "Piercing: Bullish reversal.", "Buy stock"),
    'CDLRICKSHAWMAN': (talib.CDLRICKSHAWMAN, "Rickshaw Man: Indicates indecision.", "Watch closely"),
    'CDLRISEFALL3METHODS': (talib.CDLRISEFALL3METHODS, "Rising/Falling Three Methods: Continuation pattern.", "Hold stock"),
    'CDLSEPARATINGLINES': (talib.CDLSEPARATINGLINES, "Separating Lines: Continuation pattern.", "Hold stock"),
    'CDLSHOOTINGSTAR': (talib.CDLSHOOTINGSTAR, "Shooting Star: Bearish reversal.", "Sell stock"),
    'CDLSHORTLINE': (talib.CDLSHORTLINE, "Short Line Candle: Indicates weak sentiment.", "Watch closely"),
    'CDLSPINNINGTOP': (talib.CDLSPINNINGTOP, "Spinning Top: Indicates indecision.", "Watch closely"),
    'CDLSTALLEDPATTERN': (talib.CDLSTALLEDPATTERN, "Stalled Pattern: Reversal pattern.", "Watch closely"),
    'CDLSTICKSANDWICH': (talib.CDLSTICKSANDWICH, "Stick Sandwich: Bullish reversal.", "Buy stock"),
    'CDLTAKURI': (talib.CDLTAKURI, "Takuri (Dragonfly Doji with very long lower shadow): Bullish reversal.", "Buy stock"),
    'CDLTASUKIGAP': (talib.CDLTASUKIGAP, "Tasuki Gap: Continuation pattern.", "Hold stock"),
    'CDLTHRUSTING': (talib.CDLTHRUSTING, "Thrusting Pattern: Continuation.", "Hold stock"),
    'CDLTRISTAR': (talib.CDLTRISTAR, "Tristar Pattern: Reversal.", "Watch closely"),
    'CDLUNIQUE3RIVER': (talib.CDLUNIQUE3RIVER, "Unique Three River Bottom: Bullish reversal.", "Buy stock"),
    'CDLUPSIDEGAP2CROWS': (talib.CDLUPSIDEGAP2CROWS, "Upside Gap Two Crows: Bearish reversal.", "Sell stock"),
    'CDLXSIDEGAP3METHODS': (talib.CDLXSIDEGAP3METHODS, "Upside/Downside Gap Three Methods: Continuation pattern.", "Hold stock")
}


# @app.route('/candle_stick_research', methods=['GET', 'POST'])
# def candle_stick_research():
#     print("🚀 Starting candlestick analysis")

#     # Default date range: last 3 months
#     end_date = datetime.today().date()
#     start_date = end_date - timedelta(days=90)

#     if request.method == 'POST':
#         try:
#             start_date = datetime.strptime(request.form.get('start_date'), '%Y-%m-%d').date()
#             end_date = datetime.strptime(request.form.get('end_date'), '%Y-%m-%d').date()
#         except Exception as e:
#             print(f"⚠️ Date parse fallback: {e}")

#     interval = request.form.get('interval', '1d')
#     selected_explanations = request.form.getlist('selected_explanation')

#     if not selected_explanations:
#         selected_explanations = ['Buy stock', 'Sell stock']

#     print(f"📅 Interval: {interval}")
#     print(f"📅 Date Range: {start_date} to {end_date}")
#     print(f"📌 Explanation Filters: {selected_explanations}")

#     # Load CSV
#     try:
#         us30_df = pd.read_csv('US_30_Stocks.csv')
#         us30_df = us30_df.head(5)  # Optional: limit to top 5 for debugging
#         print(f"📈 Loaded {len(us30_df)} symbols from CSV")
#     except Exception as e:
#         return f"❌ CSV load failed: {e}"

#     results = []
#     ohlc_fields = ['Open', 'High', 'Low', 'Close']

#     # Load all known pattern functions from your patterns dict
#     pattern_funcs = talib.get_function_groups()['Pattern Recognition']
#     selected_patterns = {p: patterns[p] for p in pattern_funcs if p in patterns}
#     print(f"🔍 Loaded {len(selected_patterns)} candlestick patterns")

#     for _, row in us30_df.iterrows():
#         symbol = row['Yahoo Symbol']
#         name = row['Name']
#         print(f"\n📡 Processing: {symbol} - {name}")

#         try:
#             df = yf.download(symbol, start=start_date, end=end_date, interval=interval, progress=False)
#             print(f"📊 {symbol} → Downloaded {len(df)} rows")

#             if df.empty or not all(col in df.columns for col in ohlc_fields):
#                 print(f"❌ {symbol} → Missing OHLC columns")
#                 continue

#             df = df[ohlc_fields].dropna()
#             o = df['Open'].to_numpy().flatten()
#             h = df['High'].to_numpy().flatten()
#             l = df['Low'].to_numpy().flatten()
#             c = df['Close'].to_numpy().flatten()

#             print(f"🧪 {symbol} → OHLC shapes: {o.shape}, {h.shape}, {l.shape}, {c.shape}")

#             for pattern, (func, explanation, suggestion) in selected_patterns.items():
#                 try:
#                     result = func(o, h, l, c)
#                     signal = pd.Series(result, index=df.index)
#                     hits = signal[signal != 0]

#                     if not hits.empty:
#                         print(f"✅ {symbol} matched {pattern} on {len(hits)} bars")

#                     for dt in hits.index:
#                         if suggestion in selected_explanations:
#                             results.append({
#                                 'symbol': symbol,
#                                 'name': name,
#                                 'date': dt.strftime('%Y-%m-%d'),
#                                 'pattern': pattern,
#                                 'explanation': explanation,
#                                 'suggestion': suggestion
#                             })
#                 except Exception as e:
#                     print(f"🔥 {symbol} - {pattern} → TA-Lib error: {e}")
#                     continue

#         except Exception as e:
#             print(f"💥 {symbol} download failed: {e}")
#             continue

#     results.sort(key=lambda x: x['date'], reverse=True)
#     print(f"\n📦 Total matched patterns: {len(results)}")

#     return render_template(
#         'candle_stick_research.html',
#         analysis_results=results,
#         interval=interval,
#         selected_explanations=selected_explanations,
#         start_date=start_date.strftime('%Y-%m-%d'),
#         end_date=end_date.strftime('%Y-%m-%d')
#     )

@app.route('/candle_stick_research', methods=['GET', 'POST'])
def candle_stick_research():
    selected_stock = request.args.get("selected_stock", "AAPL")

    if request.method == 'POST':
        interval = request.form.get('interval', '1d')
        selected_patterns = request.form.getlist('patterns')
    else:
        interval = request.args.get('interval', '1d')
        selected_patterns = PATTERN_FUNCS.copy()

    # Validate interval
    if interval not in ['15m', '1h', '1d', '1wk']:
        interval = '1d'

    analysis_results = []
    if selected_patterns:
        try:
            # Fetch real-time data
            ticker = yf.Ticker(selected_stock)
            df = ticker.history(period="1y", interval=interval)
            df = df[['Open', 'High', 'Low', 'Close']].dropna()

            # Timezone fix for intraday
            if interval in ['15m', '1h']:
                if df.index.tz is None:
                    df.index = df.index.tz_localize('UTC').tz_convert('America/New_York')
                else:
                    df.index = df.index.tz_convert('America/New_York')

            # Flatten arrays
            o = df['Open'].astype(float).to_numpy().ravel()
            h = df['High'].astype(float).to_numpy().ravel()
            l = df['Low'].astype(float).to_numpy().ravel()
            c = df['Close'].astype(float).to_numpy().ravel()

            for pattern in selected_patterns:
                func = getattr(talib, pattern, None)
                if not func:
                    continue

                try:
                    raw = func(o, h, l, c)
                    series = pd.Series(raw, index=df.index)
                    hits = series[series != 0]

                    for dt in hits.index:
                        expl, sugg = patterns.get(pattern, ("", ""))[1:]
                        analysis_results.append({
                            'date': dt,
                            'pattern': pattern,
                            'explanation': expl,
                            'suggestion': sugg
                        })
                except Exception as e:
                    print(f"Error applying pattern {pattern}: {e}")

            analysis_results.sort(key=lambda x: x['date'], reverse=True)

        except Exception as e:
            print(f"Error fetching data or applying patterns: {e}")
            analysis_results = []

    return render_template(
        'candle_stick_research.html',
        selected_stock=selected_stock,
        pattern_funcs=PATTERN_FUNCS,
        selected_patterns=selected_patterns,
        analysis_results=analysis_results,
        interval=interval
    )



# # supported timeframes and labels
# TIMEFRAMES = [
#     ('1wk', '1 Week'),
#     ('1d',  '1 Day'),
#     ('4h',  '4 Hour'),
#     ('1h',  '1 Hour'),
#     ('15m','15 Minutes')
# ]

# @app.route('/candle_stick_research', methods=['GET', 'POST'])
# def candle_stick_research():
#     selected_stock = request.args.get('selected_stock', 'AAPL').upper()

#     # handle patterns selection
#     if request.method == 'POST':
#         selected_patterns = request.form.getlist('patterns')
#     else:
#         selected_patterns = PATTERN_FUNCS.copy()

#     # handle interval selection
#     if request.method == 'POST':
#         selected_interval = request.form.get('interval', '1d')
#     else:
#         selected_interval = request.args.get('interval', '1d')
#         if selected_interval not in dict(TIMEFRAMES):
#             selected_interval = '1d'

#     analysis_results = []

#     if selected_patterns:
#         # fetch data for 1 year at chosen interval
#         df = yf.download(selected_stock, period='1y', interval=selected_interval, progress=False)
#         df = df[['Open','High','Low','Close']].dropna()

#         # apply each selected pattern
#         for pattern in selected_patterns:
#             func = getattr(talib, pattern)
#             open_arr  = np.asarray(df['Open'],  dtype=float).flatten()
#             high_arr  = np.asarray(df['High'],  dtype=float).flatten()
#             low_arr   = np.asarray(df['Low'],   dtype=float).flatten()
#             close_arr = np.asarray(df['Close'], dtype=float).flatten()
#             try:
#                 raw = func(open_arr, high_arr, low_arr, close_arr)
#             except Exception:
#                 continue

#             series = pd.Series(raw, index=df.index, name=pattern)
#             hits = series[series != 0]
#             for dt in hits.index:
#                 analysis_results.append({'date': dt, 'pattern': pattern})

#         # sort descending by date
#         analysis_results.sort(key=lambda x: x['date'], reverse=True)

#     return render_template(
#         'candle_stick_research.html',
#         selected_stock=selected_stock,
#         timeframes=TIMEFRAMES,
#         selected_interval=selected_interval,
#         pattern_funcs=PATTERN_FUNCS,
#         selected_patterns=selected_patterns,
#         analysis_results=analysis_results
#     )



@app.route('/news_sentiment')
def news_sentiment():
    ticker = request.args.get("ticker", "AAPL")
    start_date = request.args.get("start_date", "2025-01-01")
    end_date = request.args.get("end_date", "2025-05-20")

    news_items = get_news(ticker, start_date, end_date)
    news_data = []

    for item in news_items:
        headline = item.get('headline', '')
        datetime_obj = datetime.fromtimestamp(item['datetime'])
        date_str = datetime_obj.strftime("%Y-%m-%d")
        time_str = datetime_obj.strftime("%H:%M:%S")
        sentiment = analyze_sentiment(headline)
        news_data.append({
            'date': date_str,
            'time': time_str,
            'headline': headline,
            'sentiment': sentiment
        })

    return render_template(
        'news_sentiment.html',
        ticker=ticker,
        start_date=start_date,
        end_date=end_date,
        news_data=news_data
    )

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        first_name = request.form['first_name']
        last_name = request.form['last_name']
        email = request.form['email']
        password = request.form['password']

        if email in users:
            flash('Email already exists. Try logging in.', 'warning')
            return redirect(url_for('signup'))

        users[email] = {
            'first_name': first_name,
            'last_name': last_name,
            'password': password
        }
        flash('Account created! Please log in.', 'success')
        return redirect(url_for('login'))

    return render_template('signup.html')



if __name__ == '__main__':
    app.run(debug=True)

from pymongo import MongoClient
import pandas as pd

# MongoDB connection details
username = "titaniatraders7"
password = "Mahadev_143"
cluster_url = "cluster0.kafx1p4.mongodb.net"
database_name = "five_minute_signals"
collection_name = "Traditional_Signals"

# MongoDB connection URI
uri = f"mongodb+srv://{username}:{password}@{cluster_url}/?retryWrites=true&w=majority"

# Connect to MongoDB
client = MongoClient(uri)
db = client[database_name]
collection = db[collection_name]

# Function to fetch data for a specific stock and datetime range
def fetch_signals(stock, start_date, end_date):
    """
    Fetch records from Traditional_Signals collection based on stock and date range.

    stock: string, stock symbol to filter
    start_date: string, e.g. '2025-05-01'
    end_date: string, e.g. '2025-05-31'
    """
    # Convert start and end to pandas Timestamps
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)

    # Build query
    query = {
        "Stock": stock,
        "Datetime": {
            "$gte": start_dt.isoformat(),
            "$lte": end_dt.isoformat()
        }
    }

    # Fetch matching documents
    cursor = collection.find(query)

    # Convert to DataFrame
    data = list(cursor)
    df = pd.DataFrame(data)
    
    # Drop MongoDB internal ID if present
    if "_id" in df.columns:
        df.drop(columns=["_id"], inplace=True)

    return df

# Example usage
stock = "AAPL"
start_date = "2025-05-01"
end_date = "2025-05-31"

result_df = fetch_signals(stock, start_date, end_date)
print(result_df)
