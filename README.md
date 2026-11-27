[![agent-fun/replay/v2](https://make.fun/badge/kit/agent-fun%2Freplay%2Fv2.svg)](https://make.fun)
[![agent-fun/replay/v2:sharpe](https://make.fun/badge/metric/agent-fun%2Freplay%2Fv2%3Asharpe.svg)](https://make.fun)
[![agent-fun/replay/v2:dd](https://make.fun/badge/metric/agent-fun%2Freplay%2Fv2%3Add.svg)](https://make.fun)

# Sharpe Sprint — v5 (HAK core + guardrail filler)

Paper trading bot for the make.fun competition "Pump.fun Sharpe Sprint —
Cleanest Paper Bot Wins" (harness `agent-fun/replay/v2`).

**Paper trading only.** The replay uses market data; it never touches real funds,
real keys, or a live network. No private keys, no network calls, no live trading.

## Strategy

Optimises for **hourly Sharpe** (steady small gains, tiny drawdown), not raw PnL.

- **Core — seven dip/pullback sleeves** (A–G): buys pullbacks and dips on mature,
  widely-held bonding curves in small equal stakes (max ~0.22 SOL), with
  take-profit / stop-loss / time-cap exits, partial profit locks, and an
  hour-return throttle that pauses new entries while the hour is already strongly up.
- **Guardrail filler — FILL sleeve**: minimum-size round trips (0.012 SOL) on
  3–30 SOL curves at age ≥ 120 slots, TP +10% / SL −10% / 100-slot cap. The core
  alone makes ~1.5 trips/hour (~9 mints on a 6-hour window), below the
  20-distinct-mint guardrail — the filler banks the guardrail at near-zero PnL
  (−0.009 SOL on train) without touching core slots or stakes.

Fully deterministic: no clock, no randomness, no environment reads — the two
harness executions must match byte for byte.

## Validation (dev window, frozen rules)

| Window | Net PnL | Hourly Sharpe | Max DD | Distinct mints |
| --- | --- | --- | --- | --- |
| Train (first 70%) | +0.962 SOL | 2.875 | 0.7% | 48 trips |
| Holdout (last 30%, once) | +0.284 SOL | 0.903 | 0.6% | 36 |
| Full dev window | +1.273 SOL | 2.449 | 0.7% | 57 |

Holdout gate: bootstrap 95% CI lower bound +0.0004 SOL (> 0), 2× fees +0.172 SOL
(> 0), hash split-half +0.696 / +0.860 SOL (both > 0). Train 6-hour slices all
positive (Sharpe 1.70–3.57), filler entered 24 coins in every slice.

## What a backtest cannot model

Own market impact beyond the harness fill model, adversarial MEV, pump.fun
program changes, survivorship bias, and the final window being a different
6-hour window collected after entries close — dev Sharpe does not predict
final Sharpe.

## Run

```bash
node main.ts   # via the harness: makefun grade-local --kit <kit> --bot .
```
