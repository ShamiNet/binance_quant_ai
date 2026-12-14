from __future__ import annotations
import math
from strategy.parameters import normalize_symbol

import os
from typing import Any

import ccxt.async_support as ccxt

from config.settings import settings
from core.logger import get_logger
from notifications.telegram_notifier import TelegramNotifier

logger = get_logger(__name__)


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
    ) -> dict[str, Any]:
        if not confirmed:
            raise PermissionError("تم رفض التنفيذ: يجب تأكيد أمر الشراء يدوياً (confirmed=True).")
        symbol = normalize_symbol(symbol)
        if not math.isfinite(usdt_amount):
            raise ValueError('Trade amount must be finite.')
        if usdt_amount <= 10.0:
            raise ValueError("الحد الأدنى للشراء التجريبي هو 10 USDT.")

        await self.exchange.load_markets()
        if symbol not in self.exchange.markets:
            raise ValueError(f"الزوج {symbol} غير متاح في سوق بايننس الفوري.")
        if self.exchange.markets[symbol].get('spot') is not True:
            raise ValueError('Only Spot markets are allowed.')

        ticker = await self.exchange.fetch_ticker(symbol)
        last_price = float(ticker["last"])
        if not math.isfinite(last_price) or last_price <= 0:
            raise RuntimeError(f"سعر غير صالح للعملة {symbol}")

        raw_qty = usdt_amount / last_price
        precise_qty = float(self.exchange.amount_to_precision(symbol, raw_qty))

        order = await self.exchange.create_market_buy_order(symbol, precise_qty)
        filled_qty = float(order.get("filled") or precise_qty)
        avg_price = float(order.get("average") or order.get("price") or last_price)
        cost_usdt = float(order.get("cost") or (filled_qty * avg_price))
        order_id = str(order.get("id", "N/A"))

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

        return {
            "status": "filled",
            "side": "BUY",
            "order_id": order_id,
            "symbol": symbol,
            "filled_qty": filled_qty,
            "avg_price": avg_price,
            "cost_usdt": round(cost_usdt, 4),
        }

    async def execute_market_sell(
        self,
        symbol: str,
        quantity: float,
        confirmed: bool = False,
    ) -> dict[str, Any]:
        """تنفيذ أمر بيع فوري (Market Sell) على Spot Testnet بعد التأكيد اليدوي."""
        if not confirmed:
            raise PermissionError("تم رفض التنفيذ: يجب تأكيد أمر البيع يدوياً (confirmed=True).")
        symbol = normalize_symbol(symbol)
        if not math.isfinite(quantity):
            raise ValueError('Trade quantity must be finite.')
        if quantity <= 0:
            raise ValueError("كمية البيع يجب أن تكون أكبر من الصفر.")

        await self.exchange.load_markets()
        if symbol not in self.exchange.markets:
            raise ValueError(f"الزوج {symbol} غير متاح في سوق بايننس الفوري.")
        if self.exchange.markets[symbol].get('spot') is not True:
            raise ValueError('Only Spot markets are allowed.')

        precise_qty = float(self.exchange.amount_to_precision(symbol, quantity))
        if precise_qty <= 0:
            raise ValueError("الكمية بعد التقريب أقل من الحد الأدنى المسموح للتداول.")

        ticker = await self.exchange.fetch_ticker(symbol)
        last_price = float(ticker["last"])

        order = await self.exchange.create_market_sell_order(symbol, precise_qty)
        if order.get('status') not in ('closed', 'canceled', 'expired', 'rejected'):
            raise RuntimeError('Sell order is not terminal; reconcile before retrying')
        filled_qty = float(order.get('filled') or 0)
        avg_price = float(order.get('average') or 0)
        if avg_price <= 0 and filled_qty > 0 and order.get('cost'):
            avg_price = float(order['cost']) / filled_qty
        if not all(math.isfinite(value) and value > 0 for value in (filled_qty, avg_price)):
            raise RuntimeError('Sell submitted but fill is unconfirmed; reconcile before retrying')
        received_usdt = float(order.get("cost") or (filled_qty * avg_price))
        order_id = str(order.get("id", "N/A"))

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

        return {
            "status": "executed",
            "exchange_status": order['status'],
            "side": "SELL",
            "order_id": order_id,
            "symbol": symbol,
            "filled_qty": filled_qty,
            "avg_price": avg_price,
            "received_usdt": received_usdt,
            "fees": order.get('fees') or ([order['fee']] if order.get('fee') else []),
        }
