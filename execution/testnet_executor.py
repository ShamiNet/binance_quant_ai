from __future__ import annotations
import math
from strategy.parameters import normalize_symbol

import os
import re
from typing import Any, Callable

import ccxt.async_support as ccxt

from config.settings import settings
from core.logger import get_logger
from notifications.telegram_notifier import TelegramNotifier

logger = get_logger(__name__)


def confirmed_buy_fill(order, symbol):
    """Normalize terminal fill evidence once, preserving base and quote commissions."""
    filled_qty = float(order.get('filled') or 0)
    if (order.get('status') not in ('closed', 'canceled', 'expired') or not order.get('id')
            or not math.isfinite(filled_qty) or filled_qty <= 0):
        raise RuntimeError('Buy outcome uncertain')
    cost = float(order.get('cost') or filled_qty * float(order.get('average') or 0))
    price = float(order.get('average') or cost / filled_qty)
    if not all(math.isfinite(x) and x > 0 for x in (cost, price)):
        raise RuntimeError('Missing buy execution evidence')
    if not math.isclose(cost, price * filled_qty, rel_tol=1e-6, abs_tol=1e-8):
        raise RuntimeError('Inconsistent buy execution evidence')
    fees = order.get('fees') or ([order['fee']] if order.get('fee') else [])
    if not fees:
        raise RuntimeError('Buy commission evidence unavailable')
    base, quote = symbol.split('/')
    commissions = {base: 0., quote: 0.}
    for fee in fees:
        currency, amount = fee.get('currency'), float(fee['cost'])
        if currency not in commissions or not math.isfinite(amount) or amount < 0:
            raise RuntimeError('Buy commission needs reconciliation')
        commissions[currency] += amount
    net = filled_qty - commissions[base]
    spent = cost + commissions[quote]
    if not math.isfinite(spent) or not 0 < net <= filled_qty:
        raise RuntimeError('Buy commission needs reconciliation')
    return dict(status='filled', side='BUY', order_id=str(order['id']), symbol=symbol,
                filled_qty=net, gross_filled_qty=filled_qty, avg_price=price, cost_usdt=spent, fees=fees,
                costs_verified=True)


def confirmed_sell_fill(order, symbol):
    quantity = float(order.get('filled') or 0)
    cost = float(order.get('cost') or 0)
    price = float(order.get('average') or (cost / quantity if quantity > 0 else 0))
    if (order.get('status') not in ('closed', 'canceled', 'expired') or not order.get('id')
            or not all(math.isfinite(x) and x > 0 for x in (quantity, cost, price))
            or not math.isclose(cost, quantity*price, rel_tol=1e-6, abs_tol=1e-8)):
        raise RuntimeError('Sell fill requires reconciliation')
    fees = order.get('fees') or ([order['fee']] if order.get('fee') is not None else [])
    if not fees:
        raise RuntimeError('Sell commission evidence unavailable')
    commission = 0.
    for fee in fees:
        value = float(fee['cost'])
        if fee.get('currency') != symbol.split('/')[1] or not math.isfinite(value) or value < 0:
            raise RuntimeError('Sell commission needs valuation before reconciliation')
        commission += value
    proceeds = cost-commission
    if not math.isfinite(proceeds) or proceeds <= 0:
        raise RuntimeError('Invalid net sell proceeds')
    return dict(status='executed', side='SELL', exchange_status=order['status'],
                order_id=str(order['id']), symbol=symbol, filled_qty=quantity, avg_price=price,
                gross_received_usdt=cost, received_usdt=proceeds, fees=fees, costs_verified=True)


class SpotTestnetExecutor:
    """منفذ أوامر التداول الفوري (Spot Only) على شبكة بايننس التجريبية Testnet."""

    def __init__(self) -> None:
        api_key = (
            getattr(settings, "binance_testnet_api_key", None)
            or getattr(settings, "binance_api_key", None)
            or os.getenv("BINANCE_TESTNET_API_KEY")
            or os.getenv("BINANCE_API_KEY", "")
        )
        api_secret = (
            getattr(settings, "binance_testnet_api_secret", None)
            or getattr(settings, "binance_api_secret", None)
            or os.getenv("BINANCE_TESTNET_API_SECRET")
            or os.getenv("BINANCE_API_SECRET", "")
        )

        if not api_key or not api_secret:
            raise ValueError("مفاتيح Binance API غير مضبوطة في ملف .env")

        self.notifier = TelegramNotifier()
        self.exchange = ccxt.binance(
            {
                "apiKey": api_key,
                "secret": api_secret,
                "enableRateLimit": True,
                "options": {
                    "defaultType": "spot",
                    "adjustForTimeDifference": True,
                },
            }
        )
        self.exchange.set_sandbox_mode(True)

    async def __aenter__(self) -> SpotTestnetExecutor:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.close()

    async def close(self) -> None:
        await self.exchange.close()

    async def get_usdt_balance(self) -> float:
        balance = await self.exchange.fetch_balance()
        usdt_free = balance.get("free", {}).get("USDT", 0.0)
        return float(usdt_free or 0.0)

    async def get_portfolio_holdings(self) -> dict[str, Any]:
        """جلب جميع العملات المملوكة في محفظة Spot Testnet وتقييمها اللحظي دفعة واحدة."""
        await self.exchange.load_markets()
        balance = await self.exchange.fetch_balance()
        free_balances: dict[str, float] = balance.get("free", {}) or {}
        total_balances: dict[str, float] = balance.get("total", {}) or {}

        usdt_free = float(free_balances.get("USDT", 0.0) or 0.0)
        candidate_symbols: list[str] = []
        asset_quantities: dict[str, tuple[float, float]] = {}

        for asset, total_qty in total_balances.items():
            qty = float(total_qty or 0.0)
            free_qty = float(free_balances.get(asset, 0.0) or 0.0)
            if asset == "USDT" or qty <= 0:
                continue
            symbol = f"{asset}/USDT"
            if symbol in self.exchange.markets:
                candidate_symbols.append(symbol)
                asset_quantities[asset] = (qty, free_qty)

        tickers = await self.exchange.fetch_tickers() if candidate_symbols else {}
        holdings: list[dict[str, Any]] = []
        assets_total_usdt = 0.0

        for asset, (qty, free_qty) in asset_quantities.items():
            symbol = f"{asset}/USDT"
            ticker = tickers.get(symbol, {})
            current_price = float(ticker.get("last") or ticker.get("close") or 0.0)
            if current_price <= 0:
                continue

            value_usdt = qty * current_price
            if value_usdt < 1.0:
                continue

            assets_total_usdt += value_usdt
            holdings.append(
                {
                    "asset": asset,
                    "symbol": symbol,
                    "total_qty": qty,
                    "free_qty": free_qty,
                    "current_price": current_price,
                    "value_usdt": round(value_usdt, 2),
                }
            )

        holdings.sort(key=lambda item: item["value_usdt"], reverse=True)
        return {
            "usdt_available": round(usdt_free, 2),
            "assets_value_usdt": round(assets_total_usdt, 2),
            "total_portfolio_usdt": round(usdt_free + assets_total_usdt, 2),
            "holdings": holdings,
        
        }

    async def execute_market_buy(
        self,
        symbol: str,
        usdt_amount: float,
        confirmed: bool = False,
        *,
        validate_price: Callable[[float], None] | None = None,
        client_order_id: str | None = None,
    ) -> dict[str, Any]:
        self.buy_submitted = False
        if not confirmed:
            raise PermissionError("تم رفض التنفيذ: يجب تأكيد أمر الشراء يدوياً (confirmed=True).")
        symbol = normalize_symbol(symbol)
        if not math.isfinite(usdt_amount):
            raise ValueError('Trade amount must be finite.')
        if usdt_amount <= 10.0:
            raise ValueError("الحد الأدنى للشراء التجريبي هو 10 USDT.")
        if client_order_id is not None and not re.fullmatch(r'erq[a-f0-9]{32}', client_order_id):
            raise ValueError('Invalid persisted client order id')

        await self.exchange.load_markets()
        if symbol not in self.exchange.markets:
            raise ValueError(f"الزوج {symbol} غير متاح في سوق بايننس الفوري.")
        if self.exchange.markets[symbol].get('spot') is not True:
            raise ValueError('Only Spot markets are allowed.')

        ticker = await self.exchange.fetch_ticker(symbol)
        last_price = float(ticker["last"])
        if not math.isfinite(last_price) or last_price <= 0:
            raise RuntimeError(f"سعر غير صالح للعملة {symbol}")

        if validate_price is not None:
            validate_price(last_price)
        raw_qty = usdt_amount / last_price
        precise_qty = float(self.exchange.amount_to_precision(symbol, raw_qty))

        if not math.isfinite(precise_qty) or not 0 < precise_qty <= raw_qty:
            raise ValueError("Invalid rounded quantity")
        self.buy_submitted = True
        order = await self.exchange.create_market_buy_order(symbol, precise_qty, *(
            [{'clientOrderId': client_order_id}] if client_order_id is not None else []))
        result = confirmed_buy_fill(order, symbol)
        filled_qty, avg_price, cost_usdt, order_id = (
            result['gross_filled_qty'], result['avg_price'], result['cost_usdt'], result['order_id'])

        try:
            await self.notifier.send_text(
                f"✅ <b>تم تنفيذ صفقة شراء فوري (Spot Testnet)</b>\n"
                f"🪙 <b>الزوج:</b> <code>{symbol}</code>\n"
                f"🆔 <b>رقم الأمر:</b> <code>{order_id}</code>\n"
                f"📦 <b>الكمية:</b> <code>{filled_qty}</code>\n"
                f"💵 <b>السعر:</b> <code>{avg_price:.6g}</code> USDT\n"
                f"💰 <b>التكلفة:</b> <code>{cost_usdt:.2f}</code> USDT"
            )
        except Exception:
            logger.warning("Buy filled; notification delivery failed")

        return result

    async def lookup_buy(self, symbol, client_order_id):
        """Read an existing Spot Testnet order; never submit or cancel one."""
        return await self._lookup_terminal(symbol, client_order_id, 'buy')

    async def lookup_sell(self, symbol, client_order_id):
        return await self._lookup_terminal(symbol, client_order_id, 'sell')

    async def _lookup_terminal(self, symbol, client_order_id, side):
        symbol = normalize_symbol(symbol)
        prefix = 'erq' if side == 'buy' else 'ers'
        if not re.fullmatch(prefix+r'[a-f0-9]{32}', client_order_id):
            raise ValueError('Invalid persisted client order id')
        await self.exchange.load_markets()
        if self.exchange.markets.get(symbol, {}).get('spot') is not True:
            raise ValueError('Only Spot markets are allowed')
        order = await self.exchange.fetch_order(None, symbol, {'origClientOrderId': client_order_id})
        if (order.get('clientOrderId') != client_order_id or order.get('symbol') != symbol
                or order.get('side') != side or not order.get('id')):
            raise RuntimeError('Order identity is unconfirmed')
        if order.get('status') not in ('closed', 'canceled', 'expired', 'rejected'):
            raise RuntimeError('Order remains open; reservation retained')
        filled = float(order.get('filled'))
        if not math.isfinite(filled) or filled < 0:
            raise RuntimeError('Invalid filled quantity')
        if filled == 0:
            return dict(status='confirmed_empty', order_id=str(order['id']))
        trades = await self.exchange.fetch_order_trades(order['id'], symbol)
        if (not trades or any(str(t.get('order')) != str(order['id']) or t.get('symbol') != symbol
                              or t.get('side') != side for t in trades)):
            raise RuntimeError('Missing matching order trades')
        amounts = [float(t['amount']) for t in trades]
        costs = [float(t['cost']) for t in trades]
        if (not all(math.isfinite(v) and v > 0 for v in amounts + costs)
                or not math.isclose(sum(amounts), filled, rel_tol=1e-8)):
            raise RuntimeError('Incomplete order trade evidence')
        fees = []
        for trade in trades:
            reported = trade.get('fees') or ([trade['fee']] if trade.get('fee') is not None else [])
            if not reported:
                raise RuntimeError('Commission evidence unavailable')
            fees.extend(reported)
        normalize = confirmed_buy_fill if side == 'buy' else confirmed_sell_fill
        return normalize(dict(order, cost=sum(costs), average=sum(costs)/filled, fees=fees), symbol)

    async def execute_market_sell(
        self,
        symbol: str,
        quantity: float,
        confirmed: bool = False,
        *, client_order_id: str | None = None,
    ) -> dict[str, Any]:
        """تنفيذ أمر بيع فوري (Market Sell) على Spot Testnet بعد التأكيد اليدوي."""
        self.sell_submitted = False
        if not confirmed:
            raise PermissionError("تم رفض التنفيذ: يجب تأكيد أمر البيع يدوياً (confirmed=True).")
        symbol = normalize_symbol(symbol)
        if not math.isfinite(quantity):
            raise ValueError('Trade quantity must be finite.')
        if quantity <= 0:
            raise ValueError("كمية البيع يجب أن تكون أكبر من الصفر.")
        if client_order_id is not None and not re.fullmatch(r'ers[a-f0-9]{32}', client_order_id):
            raise ValueError('Invalid persisted sell client order id')

        await self.exchange.load_markets()
        if symbol not in self.exchange.markets:
            raise ValueError(f"الزوج {symbol} غير متاح في سوق بايننس الفوري.")
        if self.exchange.markets[symbol].get('spot') is not True:
            raise ValueError('Only Spot markets are allowed.')

        precise_qty = float(self.exchange.amount_to_precision(symbol, quantity))
        if not math.isfinite(precise_qty) or not 0 < precise_qty <= quantity:
            raise ValueError("الكمية بعد التقريب أقل من الحد الأدنى المسموح للتداول.")

        ticker = await self.exchange.fetch_ticker(symbol)
        last_price = float(ticker["last"])

        self.sell_submitted = True
        order = await self.exchange.create_market_sell_order(symbol, precise_qty, *(
            [{'clientOrderId': client_order_id}] if client_order_id is not None else []))
        result = confirmed_sell_fill(order, symbol)
        if result['filled_qty'] > quantity:
            raise RuntimeError('Sell quantity exceeds guarded position')
        filled_qty, avg_price, received_usdt, order_id = (
            result['filled_qty'], result['avg_price'], result['received_usdt'], result['order_id'])

        try:
            await self.notifier.send_text(
                f"🟠 <b>تم تنفيذ صفقة بيع فوري عبر API (Spot Testnet)</b>\n"
                f"🪙 <b>الزوج:</b> <code>{symbol}</code>\n"
                f"🆔 <b>رقم الأمر:</b> <code>{order_id}</code>\n"
                f"📦 <b>الكمية المباعة:</b> <code>{filled_qty}</code>\n"
                f"💵 <b>السعر:</b> <code>{avg_price:.6g}</code> USDT\n"
                f"💰 <b>العائد:</b> <code>{received_usdt:.2f}</code> USDT"
            )
        except Exception:
            logger.warning('Sell filled; notification delivery failed')

        return result
