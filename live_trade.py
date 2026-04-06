#!/usr/bin/env python3
"""
live_trade.py
=============
虛擬基金（紙上交易）核心引擎。
讀取 portfolio.json 與 weights.pkl 產出的訊號，進行淨值結算與選股推播。

費用模型:
  買進: 0.1425% 手續費 (實際打折後約 0.05~0.1%, 這裡用 0.1425%)
  賣出: 0.1425% 手續費 + 0.3% 交易稅
  滑價: 0.1% (市場衝擊)

風險控制:
  最多投入 90% 資金 (保留 10% 現金緩衝)
"""

import os
import sys
import json
import requests
import pandas as pd
from datetime import date, timedelta
from dotenv import load_dotenv

load_dotenv()

CACHE_DIR      = "finmind_cache"
PORTFOLIO_FILE = "portfolio.json"

# ─── 0. 台股交易日檢查（早出，避免假日誤觸）────────────────────────────────────────
def is_taiwan_market_open(check_date: date) -> bool:
    """
    用 FinMind TaiwanStockTradingVolume 查詢指定日期是否有成交資料。
    若回傳為空代表休市（國定假日、週末等）。
    使用 0050 作為探針（流動性最高，幾乎每個交易日都有資料）。
    """
    date_str = check_date.isoformat()
    url = (
        "https://api.finmindtrade.com/api/v4/data"
        "?dataset=TaiwanStockPrice"
        f"&data_id=0050"
        f"&start_date={date_str}"
        f"&end_date={date_str}"
    )
    try:
        resp = requests.get(url, timeout=10)
        data = resp.json().get("data", [])
        return len(data) > 0
    except Exception as e:
        print(f"[WARN] 無法確認交易日，預設繼續執行: {e}")
        return True  # 網路異常時保守處理：繼續執行

today = date.today()
print(f"[交易日檢查] 今日日期: {today}")
if not is_taiwan_market_open(today):
    print(f"[交易日檢查] {today} 非台股交易日（國定假日或休市），程式結束，不推播 LINE。")
    sys.exit(0)
print(f"[交易日檢查] {today} 為交易日，繼續執行。")

# 費用參數
FEE_RATE          = 0.001425   # 0.1425% 手續費
TAX_RATE          = 0.003      # 0.3% 交易稅（賣出）
SLIPPAGE          = 0.001      # 0.1% 滑價（雙向）
# 風險控制
MAX_INVEST_RATIO  = 0.90       # 最多投入 90% 資金（保留 10% 現金緩衝）
MAX_SINGLE_WEIGHT = 0.08       # 單支股票最多 8%
# GitHub Pages
GITHUB_PAGES_URL = "https://tw-quant-test.vercel.app/"

LINE_TOKEN = os.getenv("LINE_CHANNEL_ACCESS_TOKEN")
LINE_USER  = os.getenv("LINE_USER_ID")

def send_line_message(text):
    if not LINE_TOKEN or not LINE_USER:
        print("未設定 LINE Token，跳過推播")
        return
    url     = "https://api.line.me/v2/bot/message/push"
    headers = {
        "Authorization": f"Bearer {LINE_TOKEN}",
        "Content-Type":  "application/json"
    }
    payload = {
        "to":       LINE_USER,
        "messages": [{"type": "text", "text": text}]
    }
    try:
        res = requests.post(url, headers=headers, json=payload, timeout=10)
        if res.status_code == 200:
            print("LINE 推播成功")
        else:
            print(f"LINE 推播失敗 {res.status_code} {res.text}")
    except Exception as e:
        print(f"網路錯誤: {e}")


# ─── 1. 取得股票中文名稱 ────────────────────────────────────────────────────────
def fetch_stock_names(stock_ids):
    name_map = {}
    try:
        resp = requests.get(
            "https://api.finmindtrade.com/api/v4/data?dataset=TaiwanStockInfo",
            timeout=10
        )
        df   = pd.DataFrame(resp.json()["data"])
        ids  = [str(s) for s in stock_ids]
        df   = df[df["stock_id"].isin(ids)].drop_duplicates("stock_id")
        name_map = dict(zip(df["stock_id"], df["stock_name"]))
    except Exception as e:
        print(f"[WARN] 無法取得股票名稱: {e}")
    return name_map


# ─── 2. 讀取策略訊號 ────────────────────────────────────────────────────────────
print("1 讀取資料與策略訊號")
weights_df     = pd.read_pickle("weights.pkl")
target_weights = weights_df.iloc[-1]
target_weights = target_weights[target_weights > 0]

# ─── 3. 讀取虛擬存摺 ────────────────────────────────────────────────────────────
if not os.path.exists(PORTFOLIO_FILE):
    pf = {
        "cash":             1_000_000.0,
        "last_trade_date":  None,
        "positions":        {},
        "history":          [],
        "trade_log_history": [],
    }
else:
    with open(PORTFOLIO_FILE, "r") as f:
        pf = json.load(f)
    if "trade_log_history" not in pf:
        pf["trade_log_history"] = []


# ─── 4. 獲取最新股價 (yfinance) ─────────────────────────────────────────────────
def get_latest_prices(stock_ids):
    import yfinance as yf
    try:
        url  = "https://api.finmindtrade.com/api/v4/data?dataset=TaiwanStockInfo"
        resp = requests.get(url, timeout=10)
        info = pd.DataFrame(resp.json()["data"])
        twse = set(info[info["type"] == "twse"]["stock_id"])
        tpex = set(info[info["type"] == "tpex"]["stock_id"])
    except:
        twse = set()
        tpex = set()

    tickers = []
    mapping = {}
    for s in stock_ids:
        if str(s) in twse:
            t = f"{s}.TW"
        elif str(s) in tpex:
            t = f"{s}.TWO"
        else:
            t = f"{s}.TW"
        tickers.append(t)
        mapping[t] = str(s)

    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        data = yf.download(tickers, period="5d", progress=False)

    if "Close" not in data.columns:
        if len(tickers) == 1:
            close_df = pd.DataFrame({tickers[0]: data["Close"]})
        else:
            raise ValueError("Failed to fetch prices")
    else:
        close_df = data["Close"]

    close_df    = close_df.dropna(axis=1, how="all")
    latest_date = close_df.index[-1]
    last_row    = close_df.iloc[-1]
    last_row.index = [mapping.get(x, x) for x in last_row.index]
    return latest_date, last_row.dropna()


stock_ids              = list(set(target_weights.index) | set(pf["positions"].keys()))
latest_date, latest_prices = get_latest_prices(stock_ids)

# 取得中文名稱
name_map = fetch_stock_names(stock_ids)

# ─── 5. 結算淨值 ─────────────────────────────────────────────────────────────────
print(f"2 結算淨值，最新收盤日: {latest_date.date()}")

equity_value = 0.0
for stock, shares in pf["positions"].items():
    if stock in latest_prices:
        equity_value += latest_prices[stock] * shares
    else:
        print(f"  [WARN] 找不到 {stock} 報價，資產可能低估")

current_nav = pf["cash"] + equity_value

# ─── 6. 大盤空頭濾網 ─────────────────────────────────────────────────────────────
is_bull_market = True
try:
    import yfinance as yf
    tw50_data = yf.download("0050.TW", period="100d", progress=False)
    if not tw50_data.empty and "Close" in tw50_data.columns:
        tw50_close = tw50_data["Close"]
        if isinstance(tw50_close, pd.DataFrame):
            tw50_close = tw50_close.iloc[:, 0]
        tw50_ma60  = tw50_close.rolling(60).mean().iloc[-1]
        tw50_latest = tw50_close.iloc[-1]
        is_bull_market = bool(tw50_latest > tw50_ma60)
except Exception as e:
    print(f"  空頭濾網檢測失敗，維持現狀: {e}")

if not is_bull_market:
    print("觸發大盤空頭濾網 (0050 跌破季線)，啟動緊急清倉避險！")
    target_weights = pd.Series(dtype=float)

# ─── 7. 換股邏輯 ─────────────────────────────────────────────────────────────────
# 8% 單支持股上限：使用迭代收斂算法（最多20次）
# 一次 clip+renorm 可能讓其他股票重新超過 8%，需迭代直到所有股票都在上限以下。
def apply_weight_cap(weights: pd.Series, cap: float = 0.08, max_iter: int = 20) -> pd.Series:
    import math
    # 當持股數 < ceil(1/cap) 時（例如持 5 檔、上限 8%：5×8%=40%<100%），
    # 數學上不可能讓所有股票都低於 cap，直接返回等權分配。
    if len(weights) < math.ceil(1 / cap):
        return weights / weights.sum()
    for _ in range(max_iter):
        clipped  = weights.clip(upper=cap)
        renormed = clipped / clipped.sum()
        if (renormed <= cap + 1e-9).all():
            return renormed
        weights = renormed
    return weights  # fallback

if not target_weights.empty:
    target_weights = apply_weight_cap(target_weights, MAX_SINGLE_WEIGHT)

current_stocks   = set(pf["positions"].keys())
target_stocks    = set(target_weights.index[target_weights > 0]) if not target_weights.empty else set()

# force_rebalance 旗標：在 portfolio.json 中設 "force_rebalance": true 可強制換倉
# 用途：更換模型、調整 weight cap 等參數後手動觸發（執行後自動清除）
force_rebalance  = pf.get("force_rebalance", False)
if force_rebalance:
    print("  [force_rebalance=true] 強制換倉模式，換倉後將自動清除旗標")
    pf["force_rebalance"] = False  # 執行後自動清除，避免每天都換

# freeze_until 旗標：在 portfolio.json 中設 "freeze_until": "YYYY-MM-DD" 可凍結換倉
# 用途：月中更新 weights.pkl 後不希望立刻換倉，等到下個月初自然再換
# 到期後自動清除（不需要手動移除）
freeze_until_str = pf.get("freeze_until", None)
if freeze_until_str:
    from datetime import date as _date
    freeze_date = _date.fromisoformat(freeze_until_str)
    today       = latest_date.date() if hasattr(latest_date, 'date') else _date.fromisoformat(str(latest_date))
    if today <= freeze_date:
        print(f"  [freeze_until={freeze_until_str}] 換倉凍結中，今日 {today} 尚未到期，跳過換倉")
        # 凍結期間直接跳到 NAV 結算，不執行換倉
        force_rebalance = False
        current_stocks  = set(pf["positions"].keys())   # 強制讓 target == current
        target_weights  = pd.Series(                    # 重設 target = 現有持股比例（不換倉）
            {s: pf["positions"][s] * latest_prices.get(s, 0) for s in pf["positions"]},
            dtype=float
        )
        if target_weights.sum() > 0:
            target_weights = target_weights / target_weights.sum()
        target_stocks = current_stocks
    else:
        print(f"  [freeze_until={freeze_until_str}] 已到期，自動解除凍結")
        pf["freeze_until"] = None  # 自動清除，不需要手動移除

is_rebalance_day = (not pf.get("freeze_until")) and (
    force_rebalance or
    (current_stocks != target_stocks) or
    (len(pf["positions"]) == 0 and not target_weights.empty)
)

trade_logs = []
session_realized_pnl = 0.0  # 真實實現損益（賣出收入 - 原始買入成本）
session_has_pnl = False

if is_rebalance_day:
    print(f"  觸發部位調整 (目前現金: {pf['cash']:,.0f})")
    cost_basis = pf.get("cost_basis", {})
    
    target_values = {}
    if not target_weights.empty:
        investable_cash = current_nav * MAX_INVEST_RATIO
        target_values = (target_weights * investable_cash).to_dict()

    # 1. 賣出：落榜的清倉，或者佔比嚴重超標的減碼
    for stock, shares in list(pf["positions"].items()):
        current_val = shares * latest_prices.get(stock, 0)
        target_val = target_values.get(stock, 0)
        
        # 門檻：當市值超過目標 5000 元以上（避免零股無意義換倉）或目標為 0 時賣出
        if current_val > target_val + 5000:
            sell_val = current_val - target_val
            sell_shares = int(sell_val / latest_prices.get(stock, 1))
            
            if sell_shares >= shares or target_val == 0:
                sell_shares = shares  # 安全起見，全賣
                
            if sell_shares > 0:
                raw_price   = latest_prices[stock]
                slip_price  = raw_price * (1 - SLIPPAGE)
                revenue     = sell_shares * slip_price
                fee_tax     = revenue * (FEE_RATE + TAX_RATE)
                net_revenue = revenue - fee_tax
                pf["cash"] += net_revenue
                cn_name = name_map.get(str(stock), stock)
                
                # 計算實現損益
                orig_cost = cost_basis.get(stock, None)
                if orig_cost is not None and sell_shares == shares:
                    # 完全平倉時結算損益
                    stock_pnl = net_revenue - (sell_shares * orig_cost)
                    sign = "+" if stock_pnl >= 0 else ""
                    session_realized_pnl += stock_pnl
                    session_has_pnl = True
                    trade_logs.append(f"賣出 {stock} {cn_name} {shares}股成本@{orig_cost:.2f} 賣@{slip_price:.1f} 實現{sign}{stock_pnl:,.0f}")
                    del cost_basis[stock]
                else:
                    trade_logs.append(f"減碼 {stock} {cn_name} {sell_shares}股 @{slip_price:.1f} 淨收 {net_revenue:,.0f}")
                
                pf["positions"][stock] -= sell_shares
                if pf["positions"][stock] == 0:
                    del pf["positions"][stock]

    # 2. 買進：針對未達標的新進榜或需加碼的股票
    for stock, target_val in target_values.items():
        if stock not in latest_prices:
            continue
            
        current_shares = pf.get("positions", {}).get(stock, 0)
        current_val = current_shares * latest_prices[stock]
        
        # 門檻：當市值低於目標 5000 元以上（避免微小加碼）才買進
        if current_val < target_val - 5000:
            buy_val = target_val - current_val
            raw_price  = latest_prices[stock]
            slip_price = raw_price * (1 + SLIPPAGE)
            buy_shares = int(buy_val // slip_price)
            cost       = buy_shares * slip_price
            fee        = cost * FEE_RATE
            
            if buy_shares > 0 and (pf["cash"] - cost - fee) >= 0:
                pf["positions"][stock] = current_shares + buy_shares
                pf["cash"] -= (cost + fee)
                cn_name = name_map.get(str(stock), stock)
                
                # 重新計算加權平均成本
                old_shares = current_shares
                old_cost = cost_basis.get(stock, slip_price)
                new_avg_cost = ((old_shares * old_cost) + cost) / (old_shares + buy_shares)
                cost_basis[stock] = round(new_avg_cost, 4)
                
                trade_logs.append(f"買進 {stock} {cn_name} {buy_shares}股 @{slip_price:.1f} 成本 {cost+fee:,.0f}")

    pf["cost_basis"] = cost_basis
    pf["last_trade_date"] = str(latest_date.date())

    # 記錄到 trade_log_history
    pf["trade_log_history"].append({
        "date":         str(latest_date.date()),
        "logs":         trade_logs[:25],
        "realized_pnl": round(session_realized_pnl, 2) if session_has_pnl else None,
    })

# ─── 8. 記錄歷史 NAV ──────────────────────────────────────────────────────────────
# 重新計算真實 NAV（含新倉位）
equity_value = sum(
    latest_prices.get(stock, 0) * shares
    for stock, shares in pf["positions"].items()
)
current_nav = pf["cash"] + equity_value

if pf["history"] and pf["history"][-1]["date"] == str(latest_date.date()):
    pf["history"][-1]["nav"] = current_nav
else:
    pf["history"].append({"date": str(latest_date.date()), "nav": current_nav})

pf["latest_date"]   = str(latest_date.date())
pf["latest_prices"] = latest_prices.to_dict()

with open(PORTFOLIO_FILE, "w") as f:
    json.dump(pf, f, indent=2, ensure_ascii=False)

# ─── 9. LINE 推播 ─────────────────────────────────────────────────────────────────
print("3 發送通知")

nav_change_str = ""
if len(pf["history"]) >= 2:
    prev_nav   = pf["history"][-2]["nav"]
    nav_change = (current_nav / prev_nav) - 1
    nav_change_str = f"日報酬 {nav_change:+.2%}\n"

# 現金比例警示
cash_ratio = pf["cash"] / current_nav
cash_warn  = "" if cash_ratio >= 0.05 else "現金不足5%，流動性偏緊\n"

# 持股前5大（含中文名稱）
top_holdings = sorted(
    pf["positions"].items(),
    key=lambda x: x[1] * latest_prices.get(x[0], 0),
    reverse=True
)[:5]

top5_lines = ""
for stock, shares in top_holdings:
    val      = shares * latest_prices.get(stock, 0)
    cn_name  = name_map.get(str(stock), "")
    top5_lines += f"  {stock} {cn_name} {shares}股 {val:,.0f}\n"

pnl_line = ""
if session_has_pnl:
    sign     = "+" if session_realized_pnl >= 0 else ""
    pnl_line = f"換倉實現損益 {sign}{session_realized_pnl:,.0f}\n"

msg = f"""模擬交易 
日期 {latest_date.date()}
總淨值 {current_nav:,.0f}
剩餘現金 {pf['cash']:,.0f} ({cash_ratio:.1%})
{nav_change_str}{pnl_line}{cash_warn}
目前持股前5大:
{top5_lines}
Dashboard: {GITHUB_PAGES_URL}"""

if trade_logs:
    msg += f"\n今日交易紀錄 ({len(trade_logs)}筆)\n"
    msg += "\n".join(trade_logs[:5])
    if len(trade_logs) > 5:
        msg += f"\n...等{len(trade_logs)}筆"

send_line_message(msg)
print("\n今日實盤模擬完成")
print(f"   NAV: {current_nav:,.0f}  現金: {pf['cash']:,.0f} ({cash_ratio:.1%})")
if session_has_pnl:
    print(f"   換倉實現損益: {session_realized_pnl:+,.0f}")

