import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.stats import skew, kurtosis
from plotly.offline import plot
from pymongo import MongoClient
from datetime import datetime, time
import pytz
import alpaca_trade_api as tradeapi
from alpaca_trade_api.rest import TimeFrame

EASTERN_TZ = pytz.timezone("America/New_York")

# Alpaca API credentials
ALPACA_API_KEY = 'PK4G9U8AH29CX2B79TYT'
ALPACA_SECRET_KEY = 'mc6GmIXVKQQ0AUD0bXRBcKYndT32YJAISP0xvhXq'
BASE_URL = 'https://paper-api.alpaca.markets'

def calculate_volume_profile(data, row_layout):
    price_min = data['Low'].min()
    price_max = data['High'].max()
    bins = row_layout
    bin_edges = np.linspace(price_min, price_max, bins)
    volume_profile = pd.DataFrame(index=bin_edges[:-1], columns=['Total Volume'])
    volume_profile['Total Volume'] = 0

    for _, row in data.iterrows():
        bin_indices = np.digitize([row['Low'], row['High']], bin_edges) - 1
        bin_indices = [max(0, min(bins - 2, b)) for b in bin_indices]
        volume_profile.iloc[bin_indices[0]:bin_indices[1] + 1, 0] += row['Volume']

    return volume_profile

def calculate_vah_val_poc(volume_profile):
    total_volume = volume_profile['Total Volume'].sum()
    cumulative_volume = volume_profile['Total Volume'].cumsum()
    poc = volume_profile['Total Volume'].idxmax()
    vah = volume_profile.index[cumulative_volume >= 0.7 * total_volume].min()
    val = volume_profile.index[cumulative_volume <= 0.3 * total_volume].max()
    return vah, val, poc

def quick_identify_profile_shape(vah, val, poc):
    if poc > vah:
        return "P-shape (Bullish Accumulation)"
    elif poc < val:
        return "b-shape (Bearish Accumulation)"
    elif vah > poc > val:
        return "D-shape (Balanced Market)"
    else:
        return "B-shape (Double Distribution)"

def refine_with_skew_kurtosis(volume_profile, shape_guess):
    volumes = volume_profile['Total Volume'].values
    skewness = skew(volumes)
    kurt_val = kurtosis(volumes)
    if shape_guess == "P-shape" and skewness < 0:
        return "b-shape (Bearish Accumulation)"
    if shape_guess == "b-shape" and skewness > 0:
        return "P-shape (Bullish Accumulation)"
    if shape_guess == "D-shape" and abs(skewness) > 0.5 and kurt_val > 0:
        return "B-shape (Double Distribution)"
    return shape_guess

def get_market_signals(ticker, start_date):
    mongo_uri = "mongodb+srv://titaniatraders7:Mahadev_143@cluster0.kafx1p4.mongodb.net/"
    client = MongoClient(mongo_uri)
    db = client["Market_Alerts"]
    collection = db["ICT_Signals_Daily"]

    input_datetime = datetime.combine(start_date, datetime.min.time())
    query = {"Stock": ticker}
    records = list(collection.find(query, {"_id": 0, "Datetime": 1, "Stock": 1, "Strategy": 1, "Signal": 1, "Value": 1, "Details": 1}))

    if records:
        df = pd.DataFrame(records)
        df["Datetime"] = pd.to_datetime(df["Datetime"], utc=True).dt.tz_convert('US/Eastern').dt.tz_localize(None)
        df = df[df["Datetime"] >= input_datetime]
        return df.sort_values("Datetime", ascending=False)
    else:
        return pd.DataFrame()

def generate_volume_profile_plot(ticker, start_date):
    api = tradeapi.REST(ALPACA_API_KEY, ALPACA_SECRET_KEY, BASE_URL, api_version='v2')
    start_datetime = datetime.combine(start_date, time(9, 30)).astimezone(EASTERN_TZ)
    start_iso = start_datetime.isoformat()

    minute_data = api.get_bars(
        symbol=ticker,
        timeframe=TimeFrame.Minute,
        start=start_iso,
        feed='iex'
    ).df

    if minute_data.empty:
        return "<p>No data available.</p>", "<p>No data available.</p>", pd.DataFrame()

    minute_data.index = minute_data.index.tz_convert(EASTERN_TZ)
    minute_data = minute_data.rename(columns={
        "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"
    })
    minute_data["Datetime"] = minute_data.index

    temp_data = minute_data.copy()
    data = minute_data.copy()

    def calculate_cvd(data):
        data['delta'] = data['Close'] - data['Open']
        data['buy_volume'] = data['Volume'] * (data['delta'] > 0).astype(int)
        data['sell_volume'] = data['Volume'] * (data['delta'] < 0).astype(int)
        data['cvd'] = (data['buy_volume'] - data['sell_volume']).cumsum()
        return data

    def identify_support_resistance(data, start_time, end_time):
        time_frame = data.between_time(start_time, end_time).copy()
        time_frame = calculate_cvd(time_frame)

        if time_frame.empty:
            return {}

        support_idx = time_frame['cvd'].idxmin()
        support_level = time_frame.loc[support_idx, 'Close']
        support_time = support_idx

        resistance_idx = time_frame['cvd'].idxmax()
        resistance_level = time_frame.loc[resistance_idx, 'Close']
        resistance_time = resistance_idx

        return {
            "support_level": round(support_level, 2),
            "support_time": support_time,
            "resistance_level": round(resistance_level, 2),
            "resistance_time": resistance_time
        }

    cvd_data = temp_data.between_time("09:30", "16:00").copy()
    cvd_data = calculate_cvd(cvd_data)

    sr_stats = identify_support_resistance(temp_data, "09:30", "10:30")
    support_level = sr_stats.get("support_level")
    resistance_level = sr_stats.get("resistance_level")
    support_time = sr_stats.get("support_time")
    resistance_time = sr_stats.get("resistance_time")

    # Handle cases where support/resistance time isn't in index
    first_buy = pd.DataFrame()
    first_sell = pd.DataFrame()

    if resistance_time in cvd_data.index:
        first_buy = cvd_data[(cvd_data['Close'] > resistance_level) & (cvd_data['cvd'] > cvd_data.loc[resistance_time, 'cvd'])].iloc[:1]

    if support_time in cvd_data.index:
        first_sell = cvd_data[(cvd_data['Close'] < support_level) & (cvd_data['cvd'] < cvd_data.loc[support_time, 'cvd'])].iloc[:1]

    candle_fig = go.Figure()
    candle_fig.add_trace(go.Candlestick(
        x=cvd_data.index,
        open=cvd_data['Open'],
        high=cvd_data['High'],
        low=cvd_data['Low'],
        close=cvd_data['Close'],
        name='Candlestick'
    ))

    candle_fig.add_trace(go.Scatter(
        x=cvd_data.index,
        y=cvd_data['cvd'],
        mode='lines',
        name='CVD',
        line=dict(color='orange'),
        yaxis='y2'
    ))

    candle_fig.add_shape(type="line", x0=cvd_data.index.min(), x1=cvd_data.index.max(), y0=support_level, y1=support_level,
                         line=dict(color="blue", dash="dot"))
    candle_fig.add_shape(type="line", x0=cvd_data.index.min(), x1=cvd_data.index.max(), y0=resistance_level, y1=resistance_level,
                         line=dict(color="red", dash="dot"))

    if not first_buy.empty:
        candle_fig.add_trace(go.Scatter(x=first_buy.index, y=first_buy['Close'], mode='markers', name='First Buy Signal',
                                        marker=dict(symbol='triangle-up', color='green', size=10)))
    if not first_sell.empty:
        candle_fig.add_trace(go.Scatter(x=first_sell.index, y=first_sell['Close'], mode='markers', name='First Sell Signal',
                                        marker=dict(symbol='triangle-down', color='red', size=10)))

    candle_fig.update_layout(
        title="Candlestick Chart with CVD, Support/Resistance and Signals",
        xaxis_title="Time",
        yaxis_title="Price",
        yaxis2=dict(title="CVD", overlaying='y', side='right'),
        template="plotly_dark",
        hovermode="x unified"
    )

    candle_html = plot(candle_fig, output_type='div', include_plotlyjs=False)

    volume_profile = calculate_volume_profile(minute_data, row_layout=24)
    vah, val, poc = calculate_vah_val_poc(volume_profile)
    initial_shape = quick_identify_profile_shape(vah, val, poc)
    refined_shape = refine_with_skew_kurtosis(volume_profile, initial_shape)

    profile_fig = go.Figure()
    profile_fig.add_trace(go.Bar(
        y=volume_profile.index,
        x=volume_profile['Total Volume'],
        orientation='h',
        name='Volume',
        marker=dict(color='blue', opacity=0.6)
    ))

    for level, color, label in [(vah, "green", "VAH"), (val, "red", "VAL"), (poc, "orange", "POC")]:
        profile_fig.add_shape(type="line", y0=level, y1=level, x0=0, x1=1, line=dict(color=color, dash="dash"))
        profile_fig.add_annotation(xref="paper", yref="y", x=1, y=level, text=f"{label}: {level:.2f}", showarrow=False)

    profile_fig.update_layout(
        title=f"{ticker} Volume Profile ({initial_shape} ➔ {refined_shape})",
        xaxis_title="Volume",
        yaxis_title="Price",
        template="plotly_dark",
        height=600
    )

    profile_html = plot(profile_fig, output_type='div', include_plotlyjs=False)
    market_signals_df = get_market_signals(ticker, start_date)
    return candle_html, profile_html, market_signals_df