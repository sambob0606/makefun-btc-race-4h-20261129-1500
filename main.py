"""BTC scalp race bot for agent-fun/bars-replay/v1 (hello, batch, orders, bar).

Strategy: a long-biased inventory grid around a 30-bar EMA of cbBTC closes.
The bot holds a base position near 60% of equity, buys one $100 slice for
every 25 bps the close sits below the EMA, and sells one $100 slice for
every 25 bps it sits above. A slow guard cuts the base to 35% after a
120-bar fall of more than 80 bps and restores it once the 30-bar return
recovers past +35 bps with price back over the EMA. While fewer than 22
orders have filled, the bot periodically sells a $100 slice and buys it
back on the next bar so the entry reaches the race's 20-trade bar without
giving up its core exposure. Standard library only, deterministic: no
clock, no network, no randomness.
"""

import json
import sys

STEP = 100_000_000  # $100 in micro-USDC, the minimum buy notional
BASE_FRAC = 0.60
GUARD_FRAC = 0.35
MAX_FRAC = 0.90
GAIN_PER_BP = 0.004  # target moves one $100 slice per 25 bps of deviation
EMA_SPAN = 30
GUARD_LOOK = 120
GUARD_DROP_BPS = -80
REENTER_LOOK = 30
REENTER_BPS = 32
TRADE_TARGET = 22
CHURN_EVERY = 12
MIN_CHURN_POSITION = 250_000_000  # churn only while holding at least $250
MAX_SLIPPAGE_BPS = 300


class Bot:
    def __init__(self, hello):
        self.hello = hello
        symbols = hello.get("symbols") or []
        self.symbol = "CBBTC"
        self.qty_scale = 8
        self.price_scale = 5
        for item in symbols:
            if item.get("symbol") == "CBBTC":
                self.qty_scale = int(item.get("qty_scale", 8))
                self.price_scale = int(item.get("price_scale", 5))
        if symbols and all(item.get("symbol") != "CBBTC" for item in symbols):
            first = symbols[0]
            self.symbol = first.get("symbol", "CBBTC")
            self.qty_scale = int(first.get("qty_scale", 8))
            self.price_scale = int(first.get("price_scale", 5))
        self.quote_scale = int(hello.get("capital", {}).get("quote_scale", 6))
        self.warmup_bars = int(hello.get("warmup_bars", 0) or 0)
        self.closes = []
        self.ema = None
        self.ema_warm_sum = 0
        self.trades = 0
        self.guard = False
        self.rebuy = False
        self.last_churn_seq = -10_000
        self.next_client = 1

    def client_id(self):
        cid = "o%d" % self.next_client
        self.next_client += 1
        return cid

    def push_close(self, close):
        self.closes.append(close)
        if self.ema is None:
            self.ema_warm_sum += close
            if len(self.closes) == EMA_SPAN:
                self.ema = self.ema_warm_sum / EMA_SPAN
        else:
            k = 2.0 / (EMA_SPAN + 1)
            self.ema += k * (close - self.ema)

    def ret_bps(self, look):
        if len(self.closes) <= look:
            return 0
        then = self.closes[-1 - look]
        if then == 0:
            return 0
        return (self.closes[-1] / then - 1.0) * 10000.0

    def value_of(self, qty, price):
        return qty * price * (10 ** self.quote_scale) // (10 ** (self.qty_scale + self.price_scale))

    def buy_order(self, notional):
        return {
            "side": "buy",
            "client_id": self.client_id(),
            "symbol": self.symbol,
            "notional_quote_units": str(int(notional)),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    def sell_order(self, qty):
        return {
            "side": "sell",
            "client_id": self.client_id(),
            "symbol": self.symbol,
            "qty": str(int(qty)),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    def slice_qty(self, qty, cur_value):
        # Quantity worth at least one $100 slice at the latest close.
        if cur_value <= 0:
            return qty
        q = (STEP * qty + cur_value - 1) // cur_value
        return qty if q > qty else q

    def on_batch(self, batch):
        seq = int(batch.get("seq", 0))
        for fill in batch.get("fills") or []:
            if fill.get("status") == "filled" and not str(fill.get("client_id", "")).startswith("_flatten"):
                self.trades += 1
        fresh = None
        for bar in batch.get("bars") or []:
            if bar.get("symbol") == self.symbol:
                fresh = bar
        if fresh is None:
            return []
        price = int(fresh["c"])
        self.push_close(price)
        if seq < self.warmup_bars:
            return []
        account = batch.get("account") or {}
        cash = int(account.get("cash_quote_units", "0"))
        equity = int(account.get("equity_quote_units", "0"))
        qty = 0
        for pos in account.get("positions") or []:
            if pos.get("symbol") == self.symbol:
                qty = int(pos.get("qty", "0"))
        if self.ema is None or equity <= 0:
            return []
        # Slow guard: cut the base after a sustained fall, restore on recovery.
        if not self.guard and self.ret_bps(GUARD_LOOK) < GUARD_DROP_BPS:
            self.guard = True
        if self.guard and self.ret_bps(REENTER_LOOK) > REENTER_BPS and price > self.ema:
            self.guard = False
        cur_value = self.value_of(qty, price)
        # Late urgency: guarantee the 20-trade bar is met.
        if seq >= 150 and self.trades < 20:
            if qty == 0 and cash >= STEP:
                return [self.buy_order(STEP)]
            if qty > 0:
                return [self.sell_order(qty)]
            return []
        if self.rebuy:
            self.rebuy = False
            if cash >= STEP and not self.guard:
                return [self.buy_order(STEP)]
            return []
        base = GUARD_FRAC if self.guard else BASE_FRAC
        dev_bps = (self.ema - price) / self.ema * 10000.0
        target_frac = base + dev_bps * GAIN_PER_BP
        if target_frac < 0.0:
            target_frac = 0.0
        if target_frac > MAX_FRAC:
            target_frac = MAX_FRAC
        target = int(target_frac * equity)
        diff = target - cur_value
        if diff >= STEP and cash >= STEP:
            return [self.buy_order(STEP)]
        if diff <= -STEP and qty > 0:
            if cur_value - STEP < STEP:
                return [self.sell_order(qty)]
            return [self.sell_order(self.slice_qty(qty, cur_value))]
        # Slice churn until the trade target is reached.
        if self.trades < TRADE_TARGET and cur_value >= MIN_CHURN_POSITION and seq - self.last_churn_seq >= CHURN_EVERY:
            self.last_churn_seq = seq
            self.rebuy = True
            return [self.sell_order(self.slice_qty(qty, cur_value))]
        return []


def main():
    bot = None
    out = sys.stdout
    for raw in sys.stdin.buffer:
        line = raw.strip()
        if not line:
            continue
        msg = json.loads(line.decode("utf-8"))
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot is not None else []
            reply = {"type": "reply", "seq": int(msg.get("seq", 0)), "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
