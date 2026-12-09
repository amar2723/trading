from __future__ import annotations

"""
Independent Risk Governor for XAUUSD Trading.
Holds absolute veto authority over all strategies and models.
Enforces:
1. Capital protection sizing (RiskUSD = Equity * r)
2. Maximum spread constraint
3. Single concurrent position rule
4. Daily drawdown circuit breaker (Max 2R loss / day)
5. Minimum broker lot and volume step verification
"""

import logging
import math
from dataclasses import dataclass
from typing import Literal, Any

logger = logging.getLogger("RiskGovernor")

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None


@dataclass
class RiskApproval:
    approved: bool
    lot_size: float
    risk_usd: float
    risk_pct: float
    veto_reason: str | None = None
    k_vol: float = 1.0
    conviction_factor: float = 1.0
    effective_risk_pct: float = 1.0


class RiskGovernor:
    """
    Independent Risk Governor for XAUUSD Trading.
    Holds absolute veto authority over all strategies and models.
    Enforces:
    1. Strict <= 1.0% Capital Protection Ceiling (RiskUSD <= Equity * max_risk_pct)
    2. Exact Gold Contract Specifications (100 oz/lot, 0.01 lot step, 0.01 min lot)
    3. Mandatory inclusion of spread and slippage execution friction in risk budget
    4. Prohibition of automatic volume bump-ups: if calculated lot < min_lot, REJECT trade
    5. Maximum spread constraint
    6. Single concurrent position rule
    7. Daily drawdown circuit breaker (Max 2R loss / day)
    8. Asian session chop shield (00:00 - 06:00 UTC)

    REAL-MARKET RISK DISCLOSURE:
    While modeled initial stop-loss risk is strictly capped at <= 1.0%, real market conditions
    (e.g., weekend price gaps, black-swan illiquidity, and fast-moving slippage) can cause
    realized exit losses that exceed the modeled stop-loss budget during live market execution.
    """

    def __init__(
        self,
        max_risk_pct: float = 1.0,         # Maximum 1.0% risk per trade
        max_spread_pips: float = 35.0,     # Veto if spread exceeds 35.0 pips ($3.50/oz at $0.10/pip)
        max_open_positions: int = 1,       # Strictly 1 active trade at a time
        max_daily_losses_R: float = 2.0,   # Hard circuit breaker at 2R loss
        contract_size: float = 100.0,      # 100 oz per 1.00 lot for XAUUSD
        min_volume: float = 0.01,          # Minimum broker volume
        max_volume: float = 100.0,         # Maximum broker volume
        volume_step: float = 0.01,         # Broker volume step
        round_trip_slippage_usd: float = 0.10,  # $0.05 entry + $0.05 exit slippage per oz
        commission_per_lot_usd: float = 0.0,    # Round-trip commission per 1.00 lot
        news_filter: Any | None = None,    # Optional NewsCalendarFilter instance
        atr_benchmark: float = 3.50,       # Baseline ATR for volatility targeting
        consecutive_loss_limit: int = 3,   # Cooldown trip limit
        use_empirical_trap_hours: bool = False,  # Empirical Trap-Hour Gate {2, 5, 10, 16, 20, 23} UTC
    ):
        self.max_risk_pct = max_risk_pct
        self.max_spread_pips = max_spread_pips
        self.max_open_positions = max_open_positions
        self.max_daily_losses_R = max_daily_losses_R
        self.contract_size = contract_size
        self.min_volume = min_volume
        self.max_volume = max_volume
        self.volume_step = volume_step
        self.round_trip_slippage_usd = round_trip_slippage_usd
        self.commission_per_lot_usd = commission_per_lot_usd
        self.news_filter = news_filter
        self.atr_benchmark = atr_benchmark
        self.consecutive_loss_limit = consecutive_loss_limit
        self.use_empirical_trap_hours = use_empirical_trap_hours
        self.consecutive_losses = 0

    def record_trade_result(self, pnl_usd: float) -> None:
        """Tracks consecutive losses for institutional cooldown governor."""
        if pnl_usd < 0:
            self.consecutive_losses += 1
            logger.warning(
                "RiskGovernor: Recorded loss. Consecutive losses now: %d", self.consecutive_losses
            )
        else:
            if self.consecutive_losses > 0:
                logger.info("RiskGovernor: Winning/breakeven trade. Consecutive losses reset to 0.")
            self.consecutive_losses = 0

    def reset_consecutive_losses(self) -> None:
        self.consecutive_losses = 0

    def review_trade(
        self,
        equity: float,
        risk_pips: float | None = None,
        stop_dist_usd: float | None = None,
        entry_price: float | None = None,
        sl_price: float | None = None,
        spread_price_usd: float | None = None,
        current_spread_pips: float | None = None,
        open_positions_count: int = 0,
        daily_loss_R: float = 0.0,
        is_reconciled: bool = True,
        session_hour: int | None = None,
        spread_included_in_prices: bool = False,
        atr_current: float | None = None,
        conviction_score: float | None = None,
        news_status: Any | None = None,
        consecutive_losses: int | None = None,
        utc_dt: Any | None = None,
        atr_benchmark: float | None = None,
        strategy_risk_scale: float = 1.0,
        symbol: str = "XAUUSD",
        action: str = "BUY",
        require_mt5_sizing: bool = False,
        max_volume: float | None = None,
    ) -> RiskApproval:
        # Check -3: Fail-closed invalid/stale equity guard
        if equity is None or not math.isfinite(float(equity)) or float(equity) <= 0.0:
            return RiskApproval(
                approved=False,
                lot_size=0.0,
                risk_usd=0.0,
                risk_pct=0.0,
                veto_reason="VETO: INVALID_ACCOUNT_EQUITY (equity must be finite and > 0).",
            )
        # Check -2: Economic News Calendar Blackout Gate
        if self.news_filter is not None:
            n_status = self.news_filter.get_news_status(current_dt=utc_dt)
            if getattr(n_status, "is_locked", False):
                return RiskApproval(
                    approved=False, lot_size=0.0, risk_usd=0.0, risk_pct=0.0,
                    veto_reason=f"VETO: RED-FOLDER NEWS BLACKOUT ({getattr(n_status, 'reason', 'Active news lockout')})"
                )
        elif news_status is not None and getattr(news_status, "is_locked", False):
            reason = getattr(news_status, "reason", "High-impact economic event lockout")
            return RiskApproval(
                approved=False, lot_size=0.0, risk_usd=0.0, risk_pct=0.0,
                veto_reason=f"VETO: RED-FOLDER NEWS BLACKOUT ({reason})"
            )

        # Check -1: Consecutive Loss Cooldown Gate
        eff_losses = consecutive_losses if consecutive_losses is not None else self.consecutive_losses
        if eff_losses >= self.consecutive_loss_limit:
            return RiskApproval(
                approved=False, lot_size=0.0, risk_usd=0.0, risk_pct=0.0,
                veto_reason=f"VETO: Consecutive loss cooldown ({eff_losses} consecutive losses >= limit {self.consecutive_loss_limit}). Stand down active."
            )

        # Check 0: Empirical Trap-Hour Gate vs Legacy Asian session chop shield
        eff_hour = session_hour if session_hour is not None else (utc_dt.hour if utc_dt is not None else None)
        if self.use_empirical_trap_hours:
            trap_hours = {2, 5, 10, 16, 20, 23}
            if eff_hour is not None and eff_hour in trap_hours:
                return RiskApproval(
                    approved=False, lot_size=0.0, risk_usd=0.0, risk_pct=0.0,
                    veto_reason=f"VETO: Empirical Trap-Hour Gate active (Hour {eff_hour:02d}:00 UTC in {sorted(trap_hours)})."
                )
        elif eff_hour is not None and 0 <= eff_hour <= 6:
            return RiskApproval(
                approved=False, lot_size=0.0, risk_usd=0.0, risk_pct=0.0,
                veto_reason=f"VETO: Asian session chop shield active (Hour {eff_hour:02d}:00 UTC). Empirical win rate < 20% in low-liquidity hours."
            )

        # Check 0B: Bank Rollover (DST-aware CME + 21:55-22:15 UTC), Weekend Gap Shield & Day-of-Week Risk Scaling
        dow_factor = 1.0
        if utc_dt is not None:
            from src.session_windows import resolve_session_windows
            sw = resolve_session_windows(utc_dt)
            wd = utc_dt.weekday()  # 4=Fri, 5=Sat, 6=Sun
            hr = utc_dt.hour
            mn = utc_dt.minute
            is_rollover = sw["W_ROLL_CME"] or (hr == 21 and mn >= 55) or (hr == 22 and mn <= 15)
            is_friday_close = (wd == 4) and (hr > 20 or (hr == 20 and mn >= 30))
            if is_rollover:
                return RiskApproval(
                    approved=False, lot_size=0.0, risk_usd=0.0, risk_pct=0.0,
                    veto_reason=f"VETO: Daily bank rollover/CME maintenance illiquidity window ({hr:02d}:{mn:02d} UTC). Spread spike protection active."
                )
            if is_friday_close or sw["W_WKND"]:
                return RiskApproval(
                    approved=False, lot_size=0.0, risk_usd=0.0, risk_pct=0.0,
                    veto_reason=f"VETO: Weekend close/open gap shield ({utc_dt.strftime('%a %H:%M UTC')}). Capital preserved."
                )
            if wd == 4:
                dow_factor = 0.50
        # Check 1: Reconciliation integrity
        if not is_reconciled:
            return RiskApproval(
                approved=False, lot_size=0.0, risk_usd=0.0, risk_pct=0.0,
                veto_reason="VETO: Broker reconciliation is out of sync."
            )

        # Check 2: Daily loss circuit breaker
        if daily_loss_R >= self.max_daily_losses_R:
            return RiskApproval(
                approved=False, lot_size=0.0, risk_usd=0.0, risk_pct=0.0,
                veto_reason=f"VETO: Daily loss limit ({daily_loss_R:.1f}R >= {self.max_daily_losses_R:.1f}R) reached. Circuit breaker engaged."
            )

        # Check 3: Concurrent position limit
        if open_positions_count >= self.max_open_positions:
            return RiskApproval(
                approved=False, lot_size=0.0, risk_usd=0.0, risk_pct=0.0,
                veto_reason=f"VETO: Active position limit ({open_positions_count}/{self.max_open_positions}) reached. No concurrent exposure."
            )

        # Check 4: Authoritative Monetary Spread Handling
        # Standardized quotation: 1 point = $0.01; 1 pip = 10 points = $0.10 per ounce.
        if spread_price_usd is not None and spread_price_usd >= 0:
            spread_usd_per_oz = float(spread_price_usd)
            spread_pips_val = round(spread_usd_per_oz / 0.10, 1)
        elif current_spread_pips is not None and current_spread_pips >= 0:
            spread_pips_val = float(current_spread_pips)
            # Unified conversion: 1 pip = $0.10 price move per ounce
            spread_usd_per_oz = round(spread_pips_val * 0.10, 4)
        else:
            # Default to verified Octa typical spread: 4.2 pips = $0.42/oz
            spread_usd_per_oz = 0.42
            spread_pips_val = 4.2

        if spread_pips_val > self.max_spread_pips:
            return RiskApproval(
                approved=False, lot_size=0.0, risk_usd=0.0, risk_pct=0.0,
                veto_reason=f"VETO: Current spread ({spread_pips_val:.1f} pips / ${spread_usd_per_oz:.2f}) exceeds maximum allowed ({self.max_spread_pips:.1f} pips)."
            )

        # Check 5: Precise Stop Distance Determination
        if entry_price is not None and sl_price is not None:
            dist_usd = abs(entry_price - sl_price)
        elif stop_dist_usd is not None and stop_dist_usd > 0:
            dist_usd = stop_dist_usd
        elif risk_pips is not None and risk_pips > 0:
            dist_usd = risk_pips * 0.10  # 1 pip = $0.10 per ounce on XAUUSD
        else:
            return RiskApproval(
                approved=False, lot_size=0.0, risk_usd=0.0, risk_pct=0.0,
                veto_reason="VETO: Invalid stop loss distance (dist_usd <= 0)."
            )

        if dist_usd <= 0.05:
            return RiskApproval(
                approved=False, lot_size=0.0, risk_usd=0.0, risk_pct=0.0,
                veto_reason="VETO: Stop loss distance too small (dist_usd <= $0.05)."
            )

        # Execution friction modeling per ounce (Double-Counting Prevention)
        # If entry and SL are already priced with Ask/Bid spread, friction only includes slippage
        if spread_included_in_prices:
            friction_usd_per_oz = self.round_trip_slippage_usd
        else:
            friction_usd_per_oz = spread_usd_per_oz + self.round_trip_slippage_usd

        # Total monetary loss per 1.00 standard lot (100 oz) if stop loss is hit
        loss_per_lot_usd = (self.contract_size * (dist_usd + friction_usd_per_oz)) + self.commission_per_lot_usd

        # Optional MT5 broker verification when connected
        if mt5 is not None:
            try:
                from src.mt5_gateway import calc_mt5_loss_per_lot_usd
                eff_entry = float(entry_price) if (entry_price is not None and entry_price > 0) else 2600.0
                eff_sl = (
                    float(sl_price)
                    if (sl_price is not None and sl_price > 0)
                    else (eff_entry - dist_usd if str(action).upper() == "BUY" else eff_entry + dist_usd)
                )
                broker_loss = calc_mt5_loss_per_lot_usd(mt5, symbol, action, eff_entry, eff_sl)
                if broker_loss is not None and broker_loss > 0:
                    loss_per_lot_usd = broker_loss + (self.contract_size * friction_usd_per_oz) + self.commission_per_lot_usd
            except Exception:
                pass

        # Volatility Targeting Scalar (k_vol)
        eff_atr_benchmark = atr_benchmark if (atr_benchmark is not None and atr_benchmark > 0) else self.atr_benchmark
        if atr_current is not None and atr_current > 0:
            k_vol = max(0.50, min(1.50, round(eff_atr_benchmark / atr_current, 3)))
        else:
            k_vol = 1.0

        # Conviction Factor
        if conviction_score is not None:
            if conviction_score < 0.55:
                conviction_factor = 0.50
            elif conviction_score < 0.65:
                conviction_factor = 0.75
            else:
                conviction_factor = 1.00
        else:
            conviction_factor = 1.00

        # Dynamic Risk Budget: Scales down when volatility expands, conviction is modest, on Friday, or when throttled
        # Hard cap at max_risk_pct prevents breaching the 1.0% safety boundary
        eff_strat_scale = max(0.25, min(1.0, float(strategy_risk_scale)))
        effective_risk_pct = min(
            self.max_risk_pct,
            round(self.max_risk_pct * k_vol * conviction_factor * dow_factor * eff_strat_scale, 3),
        )
        max_allowed_risk_usd = round(equity * (effective_risk_pct / 100.0), 4)

        # Raw lot size that strictly respects the risk budget
        raw_volume = max_allowed_risk_usd / loss_per_lot_usd

        # Quantize down to the nearest broker volume_step
        eff_max_vol = float(max_volume) if max_volume is not None else float(self.max_volume)
        calculated_lot = min(eff_max_vol, round(math.floor(raw_volume / self.volume_step) * self.volume_step, 2))

        # Optional volume-step verification via mt5.order_calc_profit when MT5 is connected
        if require_mt5_sizing:
            if mt5 is None or entry_price is None or sl_price is None or entry_price <= 0 or sl_price <= 0:
                return RiskApproval(
                    approved=False,
                    lot_size=0.0,
                    risk_usd=0.0,
                    risk_pct=0.0,
                    veto_reason="VETO: MT5_SIZING_UNAVAILABLE (live MT5 sizing required but MT5/prices missing).",
                    k_vol=k_vol,
                    conviction_factor=conviction_factor,
                    effective_risk_pct=effective_risk_pct,
                )
            from src.mt5_gateway import calc_mt5_volume_for_risk
            step_vol, est_loss = calc_mt5_volume_for_risk(
                mt5,
                symbol,
                action,
                float(entry_price),
                float(sl_price),
                max_allowed_risk_usd,
                volume_min=self.min_volume,
                volume_max=eff_max_vol,
                volume_step=self.volume_step,
                estimated_cost_per_lot_usd=self.contract_size * friction_usd_per_oz,
                commission_per_lot_usd=self.commission_per_lot_usd,
            )
            if est_loss is None:
                return RiskApproval(
                    approved=False,
                    lot_size=0.0,
                    risk_usd=0.0,
                    risk_pct=0.0,
                    veto_reason="VETO: MT5_SIZING_ERROR (mt5.order_calc_profit failed or returned None).",
                    k_vol=k_vol,
                    conviction_factor=conviction_factor,
                    effective_risk_pct=effective_risk_pct,
                )
            calculated_lot = step_vol
        elif mt5 is not None and entry_price is not None and sl_price is not None and entry_price > 0 and sl_price > 0:
            try:
                from src.mt5_gateway import calc_mt5_volume_for_risk
                step_vol, _ = calc_mt5_volume_for_risk(
                    mt5,
                    symbol,
                    action,
                    float(entry_price),
                    float(sl_price),
                    max_allowed_risk_usd,
                    volume_min=self.min_volume,
                    volume_max=eff_max_vol,
                    volume_step=self.volume_step,
                    estimated_cost_per_lot_usd=self.contract_size * friction_usd_per_oz,
                    commission_per_lot_usd=self.commission_per_lot_usd,
                )
                if step_vol > 0:
                    calculated_lot = step_vol
            except Exception:
                pass

        # Check if the calculated lot is below the broker's minimum volume
        if calculated_lot < self.min_volume:
            # Check the monetary risk of trading the broker minimum (0.01 lot)
            min_lot_risk_usd = round(self.min_volume * loss_per_lot_usd, 2)
            min_lot_risk_pct = round((min_lot_risk_usd / max(0.01, equity)) * 100.0, 2)

            # CRITICAL SAFETY RULE: Never automatically bump volume to min_lot if it exceeds risk!
            return RiskApproval(
                approved=False,
                lot_size=0.0,
                risk_usd=min_lot_risk_usd,
                risk_pct=min_lot_risk_pct,
                veto_reason=(
                    f"VETO: Account undercapitalized for minimum broker lot ({self.min_volume:.2f} lot). "
                    f"Minimum risk is ${min_lot_risk_usd:.2f} ({min_lot_risk_pct:.2f}% of equity), "
                    f"which exceeds the {effective_risk_pct:.2f}% risk ceiling (${max_allowed_risk_usd:.2f})."
                ),
                k_vol=k_vol,
                conviction_factor=conviction_factor,
                effective_risk_pct=effective_risk_pct,
            )

        # If calculated_lot >= min_volume, compute exact exposure
        actual_risk_usd = round(calculated_lot * loss_per_lot_usd, 2)
        actual_risk_pct = round((actual_risk_usd / max(0.01, equity)) * 100.0, 2)

        # Final sanity check: ensure rounding never breached the 1.0% ceiling
        if actual_risk_pct > self.max_risk_pct:
            return RiskApproval(
                approved=False,
                lot_size=0.0,
                risk_usd=actual_risk_usd,
                risk_pct=actual_risk_pct,
                veto_reason=f"VETO: Actual risk ({actual_risk_pct:.2f}%) exceeds maximum allowed {self.max_risk_pct:.1f}%.",
                k_vol=k_vol,
                conviction_factor=conviction_factor,
                effective_risk_pct=effective_risk_pct,
            )

        return RiskApproval(
            approved=True,
            lot_size=calculated_lot,
            risk_usd=actual_risk_usd,
            risk_pct=actual_risk_pct,
            veto_reason=None,
            k_vol=k_vol,
            conviction_factor=conviction_factor,
            effective_risk_pct=effective_risk_pct,
        )
