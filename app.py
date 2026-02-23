import os
import json
import yfinance as yf
import pandas as pd
from openai import OpenAI
from datetime import datetime
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
client = None

def get_client():
    global client
    if client is None:
        client = OpenAI()
    return client

# ── Ticker Resolution ──────────────────────────────────────────────────────────

def _looks_like_ticker(text: str) -> bool:
    """Stage 1: Check if input looks like a stock ticker (1-4 uppercase letters)."""
    clean = text.strip()
    # Tickers are 1-4 letters AND typically typed in uppercase or all-caps
    # If user types "Tesla" (mixed case, 5+ letters), it's a company name
    if not clean or len(clean) > 4 or not clean.isalpha():
        return False
    # If it's mixed case like "Meta", treat short words as possible tickers
    # but only if they're uppercase (MSFT) or very short (FB, GM)
    return clean.isupper() or len(clean) <= 2


def _is_valid_ticker(symbol: str) -> bool:
    """Check if a symbol actually exists on Yahoo Finance."""
    try:
        info = yf.Ticker(symbol).info
        return bool(info.get("currentPrice") or info.get("regularMarketPrice"))
    except Exception:
        return False


def _search_ticker(query: str) -> str | None:
    """Stage 2: Use Yahoo Finance search API to find the ticker symbol."""
    try:
        results = yf.Search(query, max_results=5).quotes
        if results:
            for r in results:
                if r.get("quoteType") == "EQUITY":
                    return r["symbol"]
            return results[0]["symbol"]
    except Exception:
        pass
    return None


def resolve_ticker(company: str) -> str:
    """Two-stage ticker resolution:
    1. If input looks like a ticker (short, all letters), validate it directly.
    2. Otherwise, use search API to look up the company name.
    """
    clean = company.strip()

    # Stage 1: If it looks like a ticker, try it directly
    if _looks_like_ticker(clean):
        symbol = clean.upper()
        if _is_valid_ticker(symbol):
            return symbol
        # Looks like a ticker but invalid — fall through to search

    # Stage 2: Search by company name
    found = _search_ticker(clean)
    if found:
        return found

    # Last resort: return uppercased input
    return clean.upper()

# ── Technical Indicators ───────────────────────────────────────────────────────

def compute_rsi(closes: pd.Series, period: int = 14) -> float:
    delta = closes.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, float("inf"))
    rsi = 100 - (100 / (1 + rs))
    return round(float(rsi.iloc[-1]), 2)


def compute_macd(closes: pd.Series):
    ema12 = closes.ewm(span=12, adjust=False).mean()
    ema26 = closes.ewm(span=26, adjust=False).mean()
    macd  = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    histogram = macd - signal
    return round(float(macd.iloc[-1]), 4), round(float(signal.iloc[-1]), 4), round(float(histogram.iloc[-1]), 4)


def compute_moving_averages(closes: pd.Series):
    result = {}
    for period in [20, 50, 200]:
        if len(closes) >= period:
            result[f"ma{period}"] = round(float(closes.rolling(period).mean().iloc[-1]), 2)
        else:
            result[f"ma{period}"] = None
    return result


def compute_bollinger_bands(closes: pd.Series, period: int = 20):
    ma = closes.rolling(period).mean()
    std = closes.rolling(period).std()
    upper = ma + (2 * std)
    lower = ma - (2 * std)
    return {
        "upper": round(float(upper.iloc[-1]), 2),
        "middle": round(float(ma.iloc[-1]), 2),
        "lower": round(float(lower.iloc[-1]), 2),
    }


def compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return round(float(tr.rolling(period).mean().iloc[-1]), 4)


def compute_volume_trend(df: pd.DataFrame) -> dict:
    avg_vol = df["Volume"].mean()
    recent_vol = df["Volume"].tail(5).mean()
    ratio = round(float(recent_vol / avg_vol), 2) if avg_vol > 0 else 1.0
    return {
        "avg_volume":    round(float(avg_vol), 0),
        "recent_volume": round(float(recent_vol), 0),
        "ratio":         ratio,
        "trend":         "rising" if ratio > 1.1 else "falling" if ratio < 0.9 else "stable",
    }

# ── Technical Analysis Scorer ──────────────────────────────────────────────────

def technical_analysis(company: str) -> dict:
    ticker_symbol = resolve_ticker(company)
    print(f"  Running technical analysis for: {ticker_symbol}...")

    try:
        stock = yf.Ticker(ticker_symbol)
        df = stock.history(period="6mo", interval="1d")

        if df.empty or len(df) < 30:
            return {"error": f"Not enough historical data for {ticker_symbol}."}

        closes = df["Close"]
        current_price = round(float(closes.iloc[-1]), 2)

        rsi          = compute_rsi(closes)
        macd, signal, histogram = compute_macd(closes)
        mas          = compute_moving_averages(closes)
        bb           = compute_bollinger_bands(closes)
        atr          = compute_atr(df)
        vol_trend    = compute_volume_trend(df)

        score = 50
        signals = []

        # RSI signal
        if rsi < 30:
            score += 20
            signals.append(f"RSI {rsi} — oversold, strong buy signal")
        elif rsi < 45:
            score += 10
            signals.append(f"RSI {rsi} — slightly oversold, mild buy signal")
        elif rsi > 70:
            score -= 20
            signals.append(f"RSI {rsi} — overbought, sell signal")
        elif rsi > 55:
            score -= 10
            signals.append(f"RSI {rsi} — slightly overbought, mild caution")
        else:
            signals.append(f"RSI {rsi} — neutral zone")

        # MACD signal
        if histogram > 0 and macd > signal:
            score += 15
            signals.append(f"MACD bullish crossover (histogram: {histogram})")
        elif histogram < 0 and macd < signal:
            score -= 15
            signals.append(f"MACD bearish crossover (histogram: {histogram})")
        else:
            signals.append(f"MACD neutral (histogram: {histogram})")

        # Moving Average signals
        ma_score = 0
        ma_signals = []
        if mas["ma20"] and current_price > mas["ma20"]:
            ma_score += 5
            ma_signals.append("above MA20")
        elif mas["ma20"]:
            ma_score -= 5
            ma_signals.append("below MA20")

        if mas["ma50"] and current_price > mas["ma50"]:
            ma_score += 7
            ma_signals.append("above MA50")
        elif mas["ma50"]:
            ma_score -= 7
            ma_signals.append("below MA50")

        if mas["ma200"] and current_price > mas["ma200"]:
            ma_score += 8
            ma_signals.append("above MA200")
        elif mas["ma200"]:
            ma_score -= 8
            ma_signals.append("below MA200")

        score += ma_score
        signals.append(f"Moving Averages: {', '.join(ma_signals) or 'insufficient data'}")

        # Bollinger Band signal
        bb_range = bb["upper"] - bb["lower"]
        if bb_range > 0:
            bb_pct = (current_price - bb["lower"]) / bb_range
            if bb_pct < 0.2:
                score += 10
                signals.append(f"Price near lower Bollinger Band ({bb_pct:.0%}) — potential bounce")
            elif bb_pct > 0.8:
                score -= 10
                signals.append(f"Price near upper Bollinger Band ({bb_pct:.0%}) — potential pullback")
            else:
                signals.append(f"Price mid Bollinger Band ({bb_pct:.0%}) — neutral")

        # Volume trend signal
        if vol_trend["trend"] == "rising":
            score += 5
            signals.append(f"Volume rising ({vol_trend['ratio']}x avg) — confirms price move")
        elif vol_trend["trend"] == "falling":
            score -= 5
            signals.append(f"Volume falling ({vol_trend['ratio']}x avg) — weak conviction")
        else:
            signals.append(f"Volume stable ({vol_trend['ratio']}x avg)")

        score = max(0, min(100, score))

        if score >= 75:
            verdict = "Strong Buy"
            summary = "Strong technical signals across multiple indicators suggest good upside potential."
        elif score >= 60:
            verdict = "Buy"
            summary = "More bullish signals than bearish. Looks like a reasonable entry point."
        elif score >= 40:
            verdict = "Neutral"
            summary = "Mixed signals. Wait for clearer direction before entering."
        elif score >= 25:
            verdict = "Sell"
            summary = "More bearish signals than bullish. Consider avoiding or reducing position."
        else:
            verdict = "Strong Sell"
            summary = "Strong bearish technical signals. High risk of further downside."

        return {
            "ticker":        ticker_symbol,
            "company":       stock.info.get("longName", company),
            "current_price": current_price,
            "score":         score,
            "verdict":       verdict,
            "summary":       summary,
            "signals":       signals,
            "indicators": {
                "rsi":             rsi,
                "macd":            macd,
                "macd_signal":     signal,
                "macd_histogram":  histogram,
                "ma20":            mas["ma20"],
                "ma50":            mas["ma50"],
                "ma200":           mas["ma200"],
                "bb_upper":        bb["upper"],
                "bb_middle":       bb["middle"],
                "bb_lower":        bb["lower"],
                "atr":             atr,
                "volume_trend":    vol_trend["trend"],
                "volume_ratio":    vol_trend["ratio"],
            },
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    except Exception as e:
        return {"error": str(e)}

# ── Stock Data Fetcher ─────────────────────────────────────────────────────────

def get_stock_data(company: str) -> dict:
    ticker_symbol = resolve_ticker(company)
    try:
        stock = yf.Ticker(ticker_symbol)
        info = stock.info

        current_price = info.get("currentPrice") or info.get("regularMarketPrice")
        if not current_price:
            return {"error": f"Could not retrieve data for '{company}' (ticker: {ticker_symbol})."}

        history = stock.history(period="1d", interval="1m")
        recent_closes = history["Close"].tail(5).round(2).tolist() if not history.empty else []

        prev_close = info.get("previousClose", 0) or 0
        price_change = round(current_price - prev_close, 2)
        price_change_pct = round((price_change / prev_close * 100) if prev_close else 0, 2)

        return {
            "ticker":           ticker_symbol,
            "name":             info.get("longName", company),
            "current_price":    current_price,
            "currency":         info.get("currency", "USD"),
            "price_change":     price_change,
            "price_change_pct": price_change_pct,
            "previous_close":   prev_close,
            "open":             info.get("open"),
            "day_high":         info.get("dayHigh"),
            "day_low":          info.get("dayLow"),
            "volume":           info.get("volume"),
            "avg_volume":       info.get("averageVolume"),
            "market_cap":       info.get("marketCap"),
            "pe_ratio":         info.get("trailingPE"),
            "52w_high":         info.get("fiftyTwoWeekHigh"),
            "52w_low":          info.get("fiftyTwoWeekLow"),
            "sector":           info.get("sector"),
            "industry":         info.get("industry"),
            "exchange":         info.get("exchange"),
            "recent_closes":    recent_closes,
            "timestamp":        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    except Exception as e:
        return {"error": str(e)}

# ── Stock Comparison ───────────────────────────────────────────────────────────

def compare_stocks(companies: list[str]) -> dict:
    results = {}
    ta_results = {}

    for company in companies:
        print(f"  Fetching market data for: {company}...")
        data = get_stock_data(company)
        ticker_key = data.get("ticker", company.upper())
        results[ticker_key] = data

        ta = technical_analysis(company)
        ta_results[ticker_key] = ta

    valid       = {k: v for k, v in results.items() if "error" not in v}
    valid_ta    = {k: v for k, v in ta_results.items() if "error" not in v}

    if len(valid) < 2:
        return {"error": "Need at least 2 valid stocks to compare.", "raw": results}

    metrics = [
        ("name",             "Company"),
        ("current_price",    "Price"),
        ("currency",         "Currency"),
        ("price_change_pct", "Change (%)"),
        ("market_cap",       "Market Cap"),
        ("pe_ratio",         "P/E Ratio"),
        ("52w_high",         "52W High"),
        ("52w_low",          "52W Low"),
        ("volume",           "Volume"),
        ("sector",           "Sector"),
    ]

    comparison = {
        label: {ticker: data.get(field, "N/A") for ticker, data in valid.items()}
        for field, label in metrics
    }

    ta_comparison = {
        ticker: {
            "score":   ta.get("score", "N/A"),
            "verdict": ta.get("verdict", "N/A"),
            "rsi":     ta.get("indicators", {}).get("rsi", "N/A"),
            "macd_histogram": ta.get("indicators", {}).get("macd_histogram", "N/A"),
            "volume_trend":   ta.get("indicators", {}).get("volume_trend", "N/A"),
            "signals": ta.get("signals", []),
        }
        for ticker, ta in valid_ta.items()
    }

    ta_ranking = sorted(
        [(ticker, ta["score"]) for ticker, ta in valid_ta.items() if isinstance(ta.get("score"), (int, float))],
        key=lambda x: x[1],
        reverse=True
    )

    return {
        "tickers":       list(valid.keys()),
        "comparison":    comparison,
        "ta_comparison": ta_comparison,
        "ta_ranking":    ta_ranking,
        "best_pick":     ta_ranking[0][0] if ta_ranking else "N/A",
        "raw":           results,
        "timestamp":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

# ── OpenAI Tool Definitions ───────────────────────────────────────────────────

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_data",
            "description": "Fetches real-time market data for a single stock (price, volume, market cap, etc.).",
            "parameters": {
                "type": "object",
                "properties": {
                    "company": {"type": "string", "description": "Company name or ticker symbol"}
                },
                "required": ["company"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "technical_analysis",
            "description": (
                "Runs a full technical analysis on a single stock using RSI, MACD, Moving Averages, "
                "Bollinger Bands, ATR, and volume trends. Returns an investment score (0-100) and verdict. "
                "Use this when the user asks if a stock is good to buy, or wants a technical analysis."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "company": {"type": "string", "description": "Company name or ticker symbol"}
                },
                "required": ["company"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "compare_stocks",
            "description": (
                "Compares multiple stocks side by side using market data AND technical analysis scores. "
                "Ranks them to identify the best investment candidate. "
                "Use this when the user wants to compare or rank multiple companies."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "companies": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of company names or tickers to compare"
                    }
                },
                "required": ["companies"]
            }
        }
    }
]

SYSTEM_PROMPT = """You are a real-time stock market assistant with technical analysis capabilities.

Tools available:
- get_stock_data: real-time price and market data for one stock
- technical_analysis: full TA scoring (RSI, MACD, MAs, Bollinger Bands, Volume) for one stock
- compare_stocks: side-by-side market data + TA scoring for multiple stocks, ranked by best investment signal

Rules:
- ALWAYS use tools for prices and analysis — never use training knowledge for current data.
- Use technical_analysis when user asks if a stock is good, worth buying, or wants analysis.
- Use compare_stocks when user mentions multiple companies.
- Present TA score out of 100 and explain the key signals driving the verdict.
- Format prices with $ and large numbers as $2.3T, 45.2M etc.
- Show price change with ▲ or ▼.
- Always add a disclaimer: technical analysis is not financial advice.
- Be concise but thorough in explaining signals."""

# ── Tool Router ────────────────────────────────────────────────────────────────

def handle_tool_call(name: str, args: dict) -> str:
    if name == "get_stock_data":
        return json.dumps(get_stock_data(args["company"]))
    elif name == "technical_analysis":
        return json.dumps(technical_analysis(args["company"]))
    elif name == "compare_stocks":
        return json.dumps(compare_stocks(args["companies"]))
    return json.dumps({"error": f"Unknown tool: {name}"})

# ── Flask Routes ───────────────────────────────────────────────────────────────

conversation_history = []

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    global conversation_history
    user_message = request.json.get("message", "").strip()
    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    conversation_history.append({"role": "user", "content": user_message})

    try:
        for _ in range(10):  # safety limit: max 10 tool-calling rounds
            response = get_client().chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "system", "content": SYSTEM_PROMPT}] + conversation_history,
                tools=tools,
                tool_choice="auto",
            )
            message = response.choices[0].message

            if message.tool_calls:
                # Convert Pydantic object to plain dict for serialization
                conversation_history.append({
                    "role": message.role,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": tc.type,
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in message.tool_calls
                    ],
                })
                for tool_call in message.tool_calls:
                    args = json.loads(tool_call.function.arguments)
                    result = handle_tool_call(tool_call.function.name, args)
                    conversation_history.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    })
            else:
                reply = message.content
                conversation_history.append({"role": "assistant", "content": reply})
                return jsonify({"response": reply})

        return jsonify({"error": "Too many tool calls. Please try again."}), 500
    except Exception as e:
        print(f"[Chat Error] {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/reset", methods=["POST"])
def reset():
    global conversation_history
    conversation_history = []
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    app.run(debug=True, port=5001)
