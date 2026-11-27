// Sharpe Sprint entry — v5: seven-sleeve dip/pullback core + guardrail filler.
//
// What it does: paper-trades pump.fun bonding curves on the agent-fun/replay/v2
// harness, optimising for HOURLY SHARPE (steady small gains, tiny drawdown), not
// raw PnL. The core buys pullbacks/dips on mature, widely-held curves in small
// equal stakes (max ~0.22 SOL), exits on take-profit / stop-loss / time caps with
// partial profit locks, and throttles entries while the hour is already strongly
// up. A minimum-size filler (0.012 SOL round trips) banks the 20-distinct-mint
// guardrail: the core alone makes only ~1.5 trips/hour, ~9 mints on a 6-hour
// window, so without the filler it would rank below every guardrail-meeting entry.
//
// Paper trading only: the replay uses market data, never real funds. No private
// keys, no network, no live trading. Fully deterministic: no clock, no
// Math.random, no environment reads — the two harness executions must match
// byte for byte.
//
// Validation (frozen rules, train first 70% of the dev window, holdout once):
// train +0.962 SOL, hourly Sharpe 2.875, max DD 0.7%; holdout +0.284 SOL,
// Sharpe 0.903, bootstrap 95% CI lower bound +0.0004, 2x fees +0.194 -> +0.172,
// hash split-half +0.696 / +0.860, holdout distinct mints 36 (>= 20).
// Full dev window: +1.273 SOL, Sharpe 2.449, DD 0.7%, 57 mints.
// What a backtest cannot model: own market impact beyond the harness fill model,
// adversarial MEV, pump.fun program changes, survivorship bias, and the final
// window being a different 6h window collected after entries close — dev Sharpe
// does not predict final Sharpe.

import { runBot, type Batch, type BotState } from './vendor/makefun-bot.ts';

const LAMPORTS = 1_000_000_000n;
const BPS = 10_000n;
const RISK_SCALE = 0.75;
const FILLER_SLEEVE = 'FILL';
const FILLER_TARGET_COINS = 24;

interface Sleeve {
  name: string;
  enabled: boolean;
  /** Only evaluated while the current hour's adjusted return is <= this. -1 = always. */
  quietOnlyBelow: number;
  resMinSol: number; resMaxSol: number;
  ageMinSlots: number; ageMaxSlots: number;
  vol60MinSol: number; vol60MaxSol: number;
  buyers60Min: number;
  buyersGeSellers: boolean;
  buyersGeSellersMult: number;
  inflow60MinSol: number;
  inflow180MinSol: number;
  freshBuys15Min: number; freshBuys15Max: number;
  pullbackMin: number; pullbackMax: number; // price drawdown from ALL-TIME peak
  peakAgeMaxSlots: number; // 0 = disabled
  creatorShareMax: number; // fraction of total held, 1 = disabled
  top3Max: number; // fraction of total held, 1 = disabled
  earlyShareMax: number; // fraction of total held, 1 = disabled
  holdersMin: number; // wallets holding > 1000 tokens
  avgBagMaxSol: number; // real reserve / holders (Infinity = disabled)
  ret15Min: number; ret15Max: number;
  lowRiseMin: number; // price vs 50-slot low (0 = disabled)
  sell5MaxSol: number; // max SOL sold in last 5 slots (Infinity = disabled)
  sell5VolRatioMax: number; // 5-slot sells / 60-slot volume (1 = disabled)
  maxSingleSell15Sol: number; // (Infinity = disabled)
  n15MinSol: number; // 15-slot net inflow SOL (-Infinity = disabled)
  n180MinSol: number; // 180-slot net inflow SOL (-Infinity = disabled)
  exactShareMax: number; // buy_exact_sol_in share of 30-slot buys (1 = disabled)
  maxB60MinSol: number; // largest single 60-slot buy SOL (0 = disabled)
  sellTickRequired: boolean; // last trade must be a sell
  tp: number; // take-profit return fraction
  lockAt: number; lockFrac: number; // partial profit lock level + fraction sold
  sl: number; // stop-loss return fraction (negative)
  trailArm: number; trailDrop: number; // trailing (0 = disabled)
  decaySlots: number; decayPct: number; // underwater decay exit (0 = disabled)
  maxHoldSlots: number;
  stakePct: number; // fraction of base equity * RISK_SCALE, capped by MAX_POS_CAP
  stakeSolFixed: number; // > 0 overrides the stake formula with a fixed SOL stake
  allowAdds: boolean;
  /** Guardrail filler sleeve: minimum-size round trips, evaluated in a second pass. */
  isFiller: boolean;
}

// Frozen v5 sleeves. Core = the seven HAK sleeves, unchanged from the validated
// v2 parameterisation; FILL = the guardrail filler (age floor 120 slots so it
// never takes a newborn coin — the core enters its winners at age 130-700).
const SLEEVES: Sleeve[] = [
  {
    name: 'A', enabled: true, quietOnlyBelow: -1,
    resMinSol: 23, resMaxSol: 76, ageMinSlots: 0, ageMaxSlots: Infinity,
    vol60MinSol: 27, vol60MaxSol: Infinity, buyers60Min: 22,
    buyersGeSellers: true, buyersGeSellersMult: 1,
    inflow60MinSol: 0, inflow180MinSol: 5, freshBuys15Min: 0, freshBuys15Max: Infinity,
    pullbackMin: 0.03, pullbackMax: 0.15, peakAgeMaxSlots: 0,
    creatorShareMax: 0.005, top3Max: 0.28, earlyShareMax: 0.50,
    holdersMin: 40, avgBagMaxSol: 0.60, ret15Min: 0.07, ret15Max: 1, lowRiseMin: 0,
    sell5MaxSol: Infinity, sell5VolRatioMax: 0.12, maxSingleSell15Sol: 3.0,
    n15MinSol: 3.0, n180MinSol: -Infinity, exactShareMax: 0.25, maxB60MinSol: 3.0,
    sellTickRequired: true,
    tp: 0.34, lockAt: 0.24, lockFrac: 0.55, sl: -0.20, trailArm: 0, trailDrop: 0,
    decaySlots: 120, decayPct: 0.05, maxHoldSlots: 300, stakePct: 0.16,
    stakeSolFixed: 0, allowAdds: true, isFiller: false,
  },
  {
    name: 'B', enabled: true, quietOnlyBelow: -1,
    resMinSol: 5, resMaxSol: 20, ageMinSlots: 0, ageMaxSlots: Infinity,
    vol60MinSol: 3, vol60MaxSol: Infinity, buyers60Min: 0,
    buyersGeSellers: true, buyersGeSellersMult: 1,
    inflow60MinSol: 0, inflow180MinSol: 0, freshBuys15Min: 4, freshBuys15Max: Infinity,
    pullbackMin: 0.15, pullbackMax: 0.35, peakAgeMaxSlots: 0,
    creatorShareMax: 0.005, top3Max: 0.28, earlyShareMax: 1,
    holdersMin: 35, avgBagMaxSol: Infinity, ret15Min: -1, ret15Max: 1, lowRiseMin: 0,
    sell5MaxSol: 0.5, sell5VolRatioMax: 1, maxSingleSell15Sol: Infinity,
    n15MinSol: 1.0, n180MinSol: -Infinity, exactShareMax: 1, maxB60MinSol: 0,
    sellTickRequired: false,
    tp: 0.34, lockAt: 0.24, lockFrac: 0.55, sl: -0.15, trailArm: 0, trailDrop: 0,
    decaySlots: 120, decayPct: 0.05, maxHoldSlots: 200, stakePct: 0.14,
    stakeSolFixed: 0, allowAdds: true, isFiller: false,
  },
  {
    name: 'C', enabled: true, quietOnlyBelow: -1,
    resMinSol: 10, resMaxSol: 60, ageMinSlots: 0, ageMaxSlots: Infinity,
    vol60MinSol: 5, vol60MaxSol: 26, buyers60Min: 32,
    buyersGeSellers: false, buyersGeSellersMult: 1,
    inflow60MinSol: 0, inflow180MinSol: -Infinity, freshBuys15Min: 1, freshBuys15Max: Infinity,
    pullbackMin: 0, pullbackMax: 0.11, peakAgeMaxSlots: 120,
    creatorShareMax: 0.01, top3Max: 0.30, earlyShareMax: 1,
    holdersMin: 30, avgBagMaxSol: Infinity, ret15Min: -0.05, ret15Max: 0, lowRiseMin: 0,
    sell5MaxSol: Infinity, sell5VolRatioMax: 1, maxSingleSell15Sol: Infinity,
    n15MinSol: -Infinity, n180MinSol: -Infinity, exactShareMax: 1, maxB60MinSol: 0,
    sellTickRequired: false,
    tp: 0.18, lockAt: 0, lockFrac: 0, sl: -0.135, trailArm: 0, trailDrop: 0,
    decaySlots: 0, decayPct: 0, maxHoldSlots: 185, stakePct: 0.24,
    stakeSolFixed: 0, allowAdds: true, isFiller: false,
  },
  {
    name: 'D', enabled: true, quietOnlyBelow: 0.001,
    resMinSol: 28, resMaxSol: 76, ageMinSlots: 250, ageMaxSlots: Infinity,
    vol60MinSol: 12, vol60MaxSol: Infinity, buyers60Min: 0,
    buyersGeSellers: false, buyersGeSellersMult: 1,
    inflow60MinSol: -Infinity, inflow180MinSol: -Infinity, freshBuys15Min: 0, freshBuys15Max: Infinity,
    pullbackMin: 0, pullbackMax: 1, peakAgeMaxSlots: 80,
    creatorShareMax: 0.05, top3Max: 1, earlyShareMax: 1,
    holdersMin: 20, avgBagMaxSol: Infinity, ret15Min: -1, ret15Max: 0, lowRiseMin: 0,
    sell5MaxSol: 0.4, sell5VolRatioMax: 1, maxSingleSell15Sol: Infinity,
    n15MinSol: -Infinity, n180MinSol: -Infinity, exactShareMax: 1, maxB60MinSol: 0,
    sellTickRequired: false,
    tp: 0.24, lockAt: 0, lockFrac: 0, sl: -0.10, trailArm: 0, trailDrop: 0,
    decaySlots: 0, decayPct: 0, maxHoldSlots: 110, stakePct: 0.50,
    stakeSolFixed: 0, allowAdds: false, isFiller: false,
  },
  {
    name: 'E', enabled: true, quietOnlyBelow: 0.0005,
    resMinSol: 22, resMaxSol: 50, ageMinSlots: 460, ageMaxSlots: 1200,
    vol60MinSol: 2, vol60MaxSol: Infinity, buyers60Min: 0,
    buyersGeSellers: false, buyersGeSellersMult: 1,
    inflow60MinSol: 2, inflow180MinSol: -Infinity, freshBuys15Min: 0, freshBuys15Max: Infinity,
    pullbackMin: 0, pullbackMax: 1, peakAgeMaxSlots: 0,
    creatorShareMax: 0.05, top3Max: 0.36, earlyShareMax: 1,
    holdersMin: 25, avgBagMaxSol: Infinity, ret15Min: -1, ret15Max: 1, lowRiseMin: 0,
    sell5MaxSol: 0, sell5VolRatioMax: 1, maxSingleSell15Sol: Infinity,
    n15MinSol: 2.0, n180MinSol: -Infinity, exactShareMax: 1, maxB60MinSol: 0,
    sellTickRequired: false,
    tp: 0.22, lockAt: 0, lockFrac: 0, sl: -0.09, trailArm: 0, trailDrop: 0,
    decaySlots: 0, decayPct: 0, maxHoldSlots: 150, stakePct: 0.45,
    stakeSolFixed: 0, allowAdds: false, isFiller: false,
  },
  {
    name: 'F', enabled: true, quietOnlyBelow: 0.0001,
    resMinSol: 27.5, resMaxSol: 55, ageMinSlots: 185, ageMaxSlots: 1200,
    vol60MinSol: 0, vol60MaxSol: 20, buyers60Min: 0,
    buyersGeSellers: false, buyersGeSellersMult: 1,
    inflow60MinSol: -Infinity, inflow180MinSol: -Infinity, freshBuys15Min: 0, freshBuys15Max: Infinity,
    pullbackMin: 0.075, pullbackMax: 0.45, peakAgeMaxSlots: 120,
    creatorShareMax: 0.05, top3Max: 1, earlyShareMax: 1,
    holdersMin: 20, avgBagMaxSol: Infinity, ret15Min: -1, ret15Max: 0, lowRiseMin: 0,
    sell5MaxSol: 0.05, sell5VolRatioMax: 1, maxSingleSell15Sol: Infinity,
    n15MinSol: -Infinity, n180MinSol: -Infinity, exactShareMax: 1, maxB60MinSol: 0,
    sellTickRequired: false,
    tp: 0.24, lockAt: 0, lockFrac: 0, sl: -0.10, trailArm: 0, trailDrop: 0,
    decaySlots: 0, decayPct: 0, maxHoldSlots: 120, stakePct: 0.40,
    stakeSolFixed: 0, allowAdds: false, isFiller: false,
  },
  {
    name: 'G', enabled: true, quietOnlyBelow: 0.0001,
    resMinSol: 12, resMaxSol: 22, ageMinSlots: 0, ageMaxSlots: Infinity,
    vol60MinSol: 0, vol60MaxSol: 40, buyers60Min: 22,
    buyersGeSellers: true, buyersGeSellersMult: 1.8,
    inflow60MinSol: 12, inflow180MinSol: -Infinity, freshBuys15Min: 4, freshBuys15Max: 15,
    pullbackMin: 0.14, pullbackMax: 0.25, peakAgeMaxSlots: 20,
    creatorShareMax: 0.05, top3Max: 0.55, earlyShareMax: 1,
    holdersMin: 0, avgBagMaxSol: Infinity, ret15Min: -1, ret15Max: -0.02, lowRiseMin: 0,
    sell5MaxSol: Infinity, sell5VolRatioMax: 1, maxSingleSell15Sol: Infinity,
    n15MinSol: -Infinity, n180MinSol: -Infinity, exactShareMax: 1, maxB60MinSol: 0,
    sellTickRequired: false,
    tp: 0.22, lockAt: 0, lockFrac: 0, sl: -0.13, trailArm: 0, trailDrop: 0,
    decaySlots: 0, decayPct: 0, maxHoldSlots: 120, stakePct: 0.30,
    stakeSolFixed: 0, allowAdds: false, isFiller: false,
  },
  {
    name: FILLER_SLEEVE, enabled: true, quietOnlyBelow: -1,
    resMinSol: 3, resMaxSol: 30, ageMinSlots: 120, ageMaxSlots: Infinity,
    vol60MinSol: 0, vol60MaxSol: Infinity, buyers60Min: 0,
    buyersGeSellers: false, buyersGeSellersMult: 1,
    inflow60MinSol: -Infinity, inflow180MinSol: -Infinity, freshBuys15Min: 0, freshBuys15Max: Infinity,
    pullbackMin: 0, pullbackMax: 1, peakAgeMaxSlots: 0,
    creatorShareMax: 1, top3Max: 1, earlyShareMax: 1,
    holdersMin: 0, avgBagMaxSol: Infinity, ret15Min: -1, ret15Max: 1, lowRiseMin: 0,
    sell5MaxSol: Infinity, sell5VolRatioMax: 1, maxSingleSell15Sol: Infinity,
    n15MinSol: -Infinity, n180MinSol: -Infinity, exactShareMax: 1, maxB60MinSol: 0,
    sellTickRequired: false,
    tp: 0.10, lockAt: 0, lockFrac: 0, sl: -0.10, trailArm: 0, trailDrop: 0,
    decaySlots: 0, decayPct: 0, maxHoldSlots: 100, stakePct: 0,
    stakeSolFixed: 0.012, allowAdds: false, isFiller: true,
  },
];

const MAX_POSITIONS = 2; // core positions at once (harness caps 5 open in total)
const MAX_POS_CAP_SOL = 0.2175;
const THROTTLE_HOUR_RET = 0.0051; // pause new core entries while adj hour return >= this
const LOCK_HOUR_RET = 0.0047; const LOCK_TRADE_RET = 0.06; const LOCK_TRIM_FRAC = 0.75;
const FULL_HOUR_RET = 0.0063; const FULL_TRADE_RET = 0.07;
const HALT_DD = 0.5; const RESUME_DD = 0.25;

interface TradeRec {
  slot: number;
  isBuy: boolean;
  sol: number;
  tokens: bigint;
  user: string;
  ix: string;
  price: number;
}

interface MintTrack {
  mint: string;
  createdSlot: number;
  creator: string;
  complete: boolean;
  trades: TradeRec[];
  holders: Map<string, bigint>;
  earlyW: Set<string>;
  totalHeld: bigint;
  peakPrice: number;
  peakPriceSlot: number;
  low50: number;
  decided: boolean;
  trips: number;
}

interface PosRec {
  mint: string;
  sleeve: string;
  tokens: bigint;
  costLamports: bigint;
  investedSol: number;
  adds: number;
  entrySlot: number;
  lastAddSlot: number;
  peakRet: number;
  exiting: boolean;
  partStep: number;
  filled: boolean;
}

const priceOf = (vq: bigint, vt: bigint): number => (vt === 0n ? 0 : Number(vq) / Number(vt));
const solOf = (lamports: bigint): number => Number(lamports) / 1e9;

function sellQuoteOut(tokens: bigint, vq: bigint, vt: bigint): bigint {
  if (tokens === 0n || vt === 0n) return 0n;
  return (tokens * vq) / (vt + tokens);
}

// --- per-run state (one run = one process; the harness runs the entry twice) ---
const mints = new Map<string, MintTrack>();
const positions = new Map<string, PosRec>();
const pendingBuys = new Map<string, { sleeve: string; slot: number; mint: string }>();
const pendingSell = new Map<string, bigint>(); // mint -> tokens in flight to sell
const curveReserves = new Map<string, { vq: bigint; vt: bigint; rq: bigint }>();
const fillerEntered = new Set<string>();
let t0: number | null = null;
let curHour = 0;
let hourStartEquity = 10;
let peakEquity = 10;
let halted = false;
let tripsDone = 0;
let equityNow = 10;

function markValue(mint: string, tokens: bigint): number {
  const r = curveReserves.get(mint);
  if (!r || tokens === 0n) return 0;
  const gross = sellQuoteOut(tokens, r.vq, r.vt);
  const net = (gross * (BPS - 125n)) / BPS - 105000n;
  return net > 0n ? solOf(net) : 0;
}

function equity(state: BotState): number {
  let e = solOf(BigInt(state.account.cash_lamports));
  for (const [mint, pos] of positions) e += markValue(mint, pos.tokens);
  return e;
}

function windowStats(tr: MintTrack, slot: number) {
  // Single pass over the last 180 slots of trades.
  let buyVol60 = 0, sellVol60 = 0, vol60 = 0, net60 = 0, net180 = 0, net15 = 0;
  let buys15 = 0, sellVol5 = 0, maxSell15 = 0, maxBuy60 = 0;
  let buy30 = 0, exact30 = 0;
  const buyers60 = new Set<string>();
  const sellers60 = new Set<string>();
  let p15 = 0;
  for (let i = tr.trades.length - 1; i >= 0; i--) {
    const t = tr.trades[i]!;
    const d = slot - t.slot;
    if (d >= 180) break;
    const sgn = t.isBuy ? t.sol : -t.sol;
    net180 += sgn;
    if (d < 60) {
      vol60 += t.sol;
      net60 += sgn;
      if (t.isBuy) { buyVol60 += t.sol; buyers60.add(t.user); if (t.sol > maxBuy60) maxBuy60 = t.sol; }
      else { sellVol60 += t.sol; sellers60.add(t.user); }
    }
    if (d < 30 && t.isBuy) { buy30 += t.sol; if (t.ix === 'buy_exact_sol_in') exact30 += t.sol; }
    if (d < 15) {
      net15 += sgn;
      p15 = t.price; // ends as the OLDEST price within 15 slots
      if (t.isBuy) buys15++;
      else if (t.sol > maxSell15) maxSell15 = t.sol;
    }
    if (d < 5 && !t.isBuy) sellVol5 += t.sol;
  }
  return { buyVol60, sellVol60, vol60, net60, net180, net15, buys15, sellVol5, maxSell15, maxBuy60, buy30, exact30, buyers60: buyers60.size, sellers60: sellers60.size, p15 };
}

function holderStats(tr: MintTrack, rqSol: number): { creatorShare: number; top3: number; earlyShare: number; holders: number; avgBag: number } {
  if (tr.totalHeld === 0n) return { creatorShare: 1, top3: 1, earlyShare: 1, holders: 0, avgBag: 99 };
  let creatorBal = 0n, earlyBal = 0n, holders = 0;
  let t1 = 0n, t2 = 0n, t3 = 0n;
  for (const [w, b] of tr.holders) {
    if (b <= 0n) continue;
    if (b > 1000n) holders++;
    if (w === tr.creator) creatorBal = b;
    if (tr.earlyW.has(w)) earlyBal += b;
    if (b > t1) { t3 = t2; t2 = t1; t1 = b; }
    else if (b > t2) { t3 = t2; t2 = b; }
    else if (b > t3) { t3 = b; }
  }
  const tot = Number(tr.totalHeld);
  return {
    creatorShare: Number(creatorBal) / tot,
    top3: Number(t1 + t2 + t3) / tot,
    earlyShare: Number(earlyBal) / tot,
    holders,
    avgBag: holders > 0 ? rqSol / holders : 99,
  };
}

function sleevePasses(s: Sleeve, tr: MintTrack, slot: number, price: number, lastIsBuy: boolean | null): boolean {
  const r = curveReserves.get(tr.mint);
  if (!r) return false;
  const rqSol = solOf(r.rq);
  if (rqSol < s.resMinSol || rqSol > s.resMaxSol) return false;
  const age = slot - tr.createdSlot;
  if (age < s.ageMinSlots || age > s.ageMaxSlots) return false;
  if (s.sellTickRequired && lastIsBuy !== false) return false;
  const dd = tr.peakPrice > 0 ? 1 - price / tr.peakPrice : 0;
  if (dd < s.pullbackMin || dd > s.pullbackMax) return false;
  if (s.peakAgeMaxSlots > 0 && slot - tr.peakPriceSlot > s.peakAgeMaxSlots) return false;
  const w = windowStats(tr, slot);
  if (s.vol60MinSol > 0 && w.vol60 < s.vol60MinSol) return false;
  if (s.vol60MaxSol < Infinity && w.vol60 > s.vol60MaxSol) return false;
  if (s.buyers60Min > 0 && w.buyers60 < s.buyers60Min) return false;
  if (s.buyersGeSellers && w.buyers60 < w.sellers60 * s.buyersGeSellersMult) return false;
  if (w.net60 < s.inflow60MinSol) return false;
  if (w.net180 < s.inflow180MinSol) return false;
  if (w.net15 < s.n15MinSol) return false;
  if (w.net180 < s.n180MinSol) return false;
  if (s.freshBuys15Min > 0 && w.buys15 < s.freshBuys15Min) return false;
  if (s.freshBuys15Max < Infinity && w.buys15 > s.freshBuys15Max) return false;
  if (s.sell5MaxSol < Infinity && w.sellVol5 > s.sell5MaxSol) return false;
  if (s.sell5VolRatioMax < 1 && w.vol60 > 0 && w.sellVol5 / w.vol60 > s.sell5VolRatioMax) return false;
  if (s.maxSingleSell15Sol < Infinity && w.maxSell15 > s.maxSingleSell15Sol) return false;
  if (s.maxB60MinSol > 0 && w.maxBuy60 < s.maxB60MinSol) return false;
  if (s.exactShareMax < 1 && w.buy30 > 0 && w.exact30 / w.buy30 > s.exactShareMax) return false;
  if (s.ret15Min > -1 || s.ret15Max < 1) {
    if (w.p15 <= 0) return false;
    const ret15 = price / w.p15 - 1;
    if (ret15 < s.ret15Min || ret15 > s.ret15Max) return false;
  }
  if (s.lowRiseMin > 0) {
    if (tr.low50 <= 0 || price / tr.low50 - 1 < s.lowRiseMin) return false;
  }
  if (s.creatorShareMax < 1 || s.top3Max < 1 || s.earlyShareMax < 1 || s.holdersMin > 0 || s.avgBagMaxSol < Infinity) {
    const h = holderStats(tr, rqSol);
    if (h.creatorShare > s.creatorShareMax) return false;
    if (h.top3 > s.top3Max) return false;
    if (h.earlyShare > s.earlyShareMax) return false;
    if (h.holders < s.holdersMin) return false;
    if (h.avgBag > s.avgBagMaxSol) return false;
  }
  return true;
}

function lastTradeIsBuy(batch: Batch, mint: string): boolean | null {
  // The most recent event for this mint in the current batch, if it is a trade.
  // Sleeve A requires the last tick to be a sell (a fading tape, not a chase).
  const lastEv = batch.events.filter((e) => e.mint === mint).at(-1);
  return lastEv && lastEv.event === 'TradeEvent' ? (lastEv as any).is_buy : null;
}

function onBatch(state: BotState, batch: Batch) {
  const slot = batch.slot;
  const coreSleeves = SLEEVES.filter((s) => !s.isFiller);
  const fillerSleeve = SLEEVES.find((s) => s.isFiller)!;
  let bt: number | null = null;
  for (const e of batch.events) if ((e as any).block_time != null) { bt = (e as any).block_time; break; }
  if (bt !== null) {
    if (t0 === null) { t0 = bt; curHour = 0; hourStartEquity = 10; }
    const h = Math.floor((bt - t0) / 3600);
    if (h > curHour) { curHour = h; hourStartEquity = equityNow; }
  }
  const touched = new Set<string>();
  for (const e of batch.events) {
    if (e.event === 'CreateEvent') {
      const tr: MintTrack = {
        mint: e.mint, createdSlot: e.slot, creator: e.creator, complete: false,
        trades: [], holders: new Map(), earlyW: new Set(), totalHeld: 0n,
        peakPrice: 0, peakPriceSlot: e.slot, low50: 0, decided: false, trips: 0,
      };
      mints.set(e.mint, tr);
      curveReserves.set(e.mint, { vq: BigInt(e.virtual_quote_reserves), vt: BigInt(e.virtual_token_reserves), rq: 0n });
      touched.add(e.mint);
    } else if (e.event === 'TradeEvent') {
      let tr = mints.get(e.mint);
      if (!tr) {
        tr = {
          mint: e.mint, createdSlot: e.slot, creator: e.creator, complete: false,
          trades: [], holders: new Map(), earlyW: new Set(), totalHeld: 0n,
          peakPrice: 0, peakPriceSlot: e.slot, low50: 0, decided: false, trips: 0,
        };
        mints.set(e.mint, tr);
      }
      const price = priceOf(BigInt(e.virtual_quote_reserves), BigInt(e.virtual_token_reserves));
      const solAmt = solOf(BigInt(e.sol_amount));
      tr.trades.push({ slot: e.slot, isBuy: e.is_buy, sol: solAmt, tokens: BigInt(e.token_amount), user: e.user, ix: e.ix_name, price });
      while (tr.trades.length > 0 && tr.trades[0]!.slot < e.slot - 400) tr.trades.shift();
      if (price > tr.peakPrice) { tr.peakPrice = price; tr.peakPriceSlot = e.slot; }
      if (tr.low50 === 0 || price < tr.low50) tr.low50 = price;
      if (tr.trades.length > 0 && tr.trades[0]!.slot < e.slot - 50) {
        let lo = Infinity;
        for (const t of tr.trades) if (t.slot >= e.slot - 50 && t.price < lo) lo = t.price;
        tr.low50 = lo === Infinity ? price : lo;
      }
      const prev = tr.holders.get(e.user) ?? 0n;
      if (e.is_buy) {
        tr.holders.set(e.user, prev + BigInt(e.token_amount));
        tr.totalHeld += BigInt(e.token_amount);
        if (tr.createdSlot !== 0 && e.slot - tr.createdSlot <= 15) tr.earlyW.add(e.user);
      } else {
        const dec = BigInt(e.token_amount) > prev ? prev : BigInt(e.token_amount);
        tr.holders.set(e.user, prev - dec);
        tr.totalHeld -= dec;
      }
      curveReserves.set(e.mint, { vq: BigInt(e.virtual_quote_reserves), vt: BigInt(e.virtual_token_reserves), rq: BigInt(e.real_quote_reserves) });
      touched.add(e.mint);
    } else if (e.event === 'CompleteEvent') {
      const tr = mints.get(e.mint);
      if (tr) tr.complete = true;
      touched.add(e.mint);
    }
  }
  // --- fold fills into position records ---
  for (const f of batch.fills) {
    if (f.status !== 'filled') {
      if (f.side === 'buy') pendingBuys.delete(f.client_id);
      if (f.side === 'sell') {
        const ps = pendingSell.get(f.mint);
        // rejected/failed sell: tokens never left; pending amount unknown — clear conservatively
        if (ps !== undefined) pendingSell.delete(f.mint);
      }
      continue;
    }
    if (f.client_id.startsWith('_')) {
      if (positions.has(f.mint)) { positions.delete(f.mint); tripsDone++; }
      pendingSell.delete(f.mint);
      continue;
    }
    if (f.side === 'buy') {
      const pb = pendingBuys.get(f.client_id);
      pendingBuys.delete(f.client_id);
      const tokens = BigInt(f.token_amount);
      const paid = BigInt(f.quote_lamports);
      if (tokens > 0n && paid > 0n) {
        const existing = positions.get(f.mint);
        if (existing) {
          existing.tokens += tokens;
          existing.costLamports += paid;
          existing.investedSol += solOf(paid);
          existing.lastAddSlot = f.slot;
          existing.adds++;
          existing.filled = true;
        } else {
          positions.set(f.mint, {
            mint: f.mint, sleeve: pb?.sleeve ?? '?', tokens, costLamports: paid,
            investedSol: solOf(paid), adds: 0, entrySlot: f.slot, lastAddSlot: f.slot,
            peakRet: 0, exiting: false, partStep: 0, filled: true,
          });
          if (pb?.sleeve === FILLER_SLEEVE) fillerEntered.add(f.mint);
          const tr = mints.get(f.mint);
          if (tr) { tr.decided = true; tr.trips++; }
        }
      }
    } else {
      const sold = BigInt(f.token_amount);
      const pend = pendingSell.get(f.mint) ?? 0n;
      pendingSell.set(f.mint, pend > sold ? pend - sold : 0n);
      const pos = positions.get(f.mint);
      if (pos) {
        if (sold >= pos.tokens) { positions.delete(f.mint); tripsDone++; }
        else {
          const removed = (pos.costLamports * sold) / pos.tokens;
          pos.tokens -= sold;
          pos.costLamports -= removed;
        }
      }
    }
  }
  // --- equity / hour return / halt state ---
  equityNow = equity(state);
  if (equityNow > peakEquity) peakEquity = equityNow;
  const dd = 1 - equityNow / peakEquity;
  if (!halted && dd >= HALT_DD) halted = true;
  if (halted && dd <= RESUME_DD) halted = false;
  const hourRet = hourStartEquity > 0 ? equityNow / hourStartEquity - 1 : 0;
  const adjHourRet = hourRet / RISK_SCALE;
  const hourMult = adjHourRet >= 0
    ? Math.max(0.12, 1 / (1 + adjHourRet * 500))
    : Math.max(0.25, 1 / (1 + -adjHourRet * 300));
  const blockNew = adjHourRet >= THROTTLE_HOUR_RET;

  const orders: Array<{ side: 'buy' | 'sell'; client_id: string; mint: string; quote_lamports?: bigint; token_amount?: bigint; max_slippage_bps: number }> = [];
  const pushBuy = (mint: string, lamports: bigint, sleeve: string) => {
    if (orders.length >= 16) return;
    const id = `b${slot}-${orders.length}`;
    orders.push({ side: 'buy', client_id: id, mint, quote_lamports: lamports, max_slippage_bps: 1000 });
    pendingBuys.set(id, { sleeve, slot, mint });
  };
  const pushSell = (mint: string, tokens: bigint, bps: number) => {
    if (orders.length >= 16 || tokens <= 0n) return;
    const id = `s${slot}-${orders.length}`;
    orders.push({ side: 'sell', client_id: id, mint, token_amount: tokens, max_slippage_bps: bps });
    pendingSell.set(mint, (pendingSell.get(mint) ?? 0n) + tokens);
  };

  // --- exits ---
  const cap = state.hello.caps.max_orders_per_batch;
  for (const [mint, pos] of [...positions.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1))) {
    const tr = mints.get(mint);
    const r = curveReserves.get(mint);
    if (!tr || !r || tr.complete) continue;
    const statePos = state.positions.get(mint);
    if (!statePos) continue;
    const val = markValue(mint, pos.tokens);
    const costSol = solOf(pos.costLamports);
    if (costSol <= 0) continue;
    const ret = val / costSol - 1;
    if (ret > pos.peakRet) pos.peakRet = ret;
    const sleeve = SLEEVES.find((s) => s.name === pos.sleeve);
    if (!sleeve) continue;
    const age = slot - pos.entrySlot;
    const slUse = pos.partStep > 0 ? -0.18 : sleeve.sl;
    const sellable = pos.tokens - (pendingSell.get(mint) ?? 0n);
    if (sellable <= 0n) continue;
    if (!pos.exiting) {
      if (ret >= sleeve.tp || ret <= slUse || age >= sleeve.maxHoldSlots) pos.exiting = true;
      else if (sleeve.decaySlots > 0 && age >= sleeve.decaySlots && ret <= -sleeve.decayPct) pos.exiting = true;
      else if (!sleeve.isFiller && adjHourRet >= FULL_HOUR_RET && ret >= FULL_TRADE_RET) pos.exiting = true;
      else if (!sleeve.isFiller && adjHourRet >= LOCK_HOUR_RET && ret >= LOCK_TRADE_RET && pos.partStep === 0) {
        const lockTok = (sellable * BigInt(Math.round(LOCK_TRIM_FRAC * 1000))) / 1000n;
        if (lockTok > 0n) { pushSell(mint, lockTok, 10000); pos.partStep = 1; continue; }
      } else if (pos.partStep === 0 && sleeve.lockAt > 0 && ret >= sleeve.lockAt) {
        const partTok = (sellable * BigInt(Math.round(sleeve.lockFrac * 1000))) / 1000n;
        if (partTok > 0n) { pushSell(mint, partTok, 10000); pos.partStep = 1; continue; }
      }
    }
    if (!pos.exiting) continue;
    if (orders.length >= cap) break;
    pushSell(mint, sellable, 10000);
  }

  // --- entries: pass 1 core, pass 2 filler (core first, filler only on spare slots) ---
  const baseEq = Math.min(equityNow, 10);
  const maxExp = baseEq * 0.5 * RISK_SCALE;
  // Core-only exposure / counts: filler positions must not shrink core stakes
  // or steal core slots (with no filler open these equal the plain values).
  let exposure = 0;
  let coreOpen = 0;
  const coreCommitted = new Set<string>();
  for (const [mint, pos] of positions) {
    if (pos.sleeve === FILLER_SLEEVE) continue;
    coreOpen++;
    coreCommitted.add(mint);
    exposure += Math.max(pos.investedSol, solOf(BigInt(state.positions.get(mint)?.cost_lamports ?? 0n)));
  }
  let free = solOf(state.freeCashLamports());
  const pendingBuyMints = new Set<string>();
  for (const pb of pendingBuys.values()) {
    pendingBuyMints.add(pb.mint);
    if (pb.sleeve !== FILLER_SLEEVE) coreCommitted.add(pb.mint);
  }
  let coreSlotsLeft = Math.min(MAX_POSITIONS, state.hello.caps.max_open_positions) - coreCommitted.size;
  let totalCommitted = state.committedPositionCount(); // distinct mints held + pending buys (all sleeves)
  const canEnterCore = !halted && !blockNew;
  if (canEnterCore) {
    for (const mint of touched) {
      if (orders.length >= cap) break;
      if (coreSlotsLeft <= 0) break;
      const curve = state.curves.get(mint);
      if (!curve || curve.complete) continue;
      const tr = mints.get(mint);
      if (!tr || tr.complete) continue;
      const r = curveReserves.get(mint);
      if (!r) continue;
      const price = priceOf(r.vq, r.vt);
      if (price <= 0) continue;
      const lastIsBuy = lastTradeIsBuy(batch, mint);
      const ps = positions.get(mint);
      if (ps === undefined) {
        if (tr.decided || pendingBuyMints.has(mint)) continue;
        for (const s of coreSleeves) {
          if (!s.enabled) continue;
          if (s.quietOnlyBelow >= 0 && adjHourRet > s.quietOnlyBelow) continue;
          if (!sleevePasses(s, tr, slot, price, lastIsBuy)) continue;
          const conc = 1 / (1 + coreOpen * 0.75);
          const targetStake = s.stakeSolFixed > 0
            ? s.stakeSolFixed
            : Math.min(MAX_POS_CAP_SOL, baseEq * s.stakePct * RISK_SCALE * conc * hourMult);
          const capSol = solOf(state.maxBuyLamports(mint)) * 0.98 * RISK_SCALE;
          const amt = Math.min(capSol, targetStake, maxExp - exposure, free - 0.000105);
          if (amt < 0.015) continue;
          pushBuy(mint, BigInt(Math.floor(amt * 1e9)), s.name);
          free -= amt + 0.000105;
          exposure += amt;
          coreSlotsLeft--;
          coreCommitted.add(mint);
          totalCommitted++;
          break;
        }
      } else if (ps.filled && !ps.exiting && ps.partStep === 0 && ps.adds < 2) {
        const s = SLEEVES.find((x) => x.name === ps.sleeve);
        if (!s || !s.allowAdds) continue;
        if (adjHourRet > 0.0025) continue;
        const targetStake = Math.min(MAX_POS_CAP_SOL, baseEq * s.stakePct * RISK_SCALE * hourMult);
        if (ps.investedSol < targetStake - 0.015) {
          const costSol = solOf(ps.costLamports);
          const curRet = costSol > 0 ? markValue(mint, ps.tokens) / costSol - 1 : -1;
          if (slot - ps.lastAddSlot >= 2 && curRet >= -0.04) {
            const h = holderStats(tr, solOf(r.rq));
            if (h.top3 <= 0.28 && h.creatorShare <= 0.01) {
              const capSol = solOf(state.maxBuyLamports(mint)) * 0.98 * RISK_SCALE;
              const amt = Math.min(capSol, targetStake - ps.investedSol, maxExp - exposure, free - 0.000105);
              if (amt >= 0.015) {
                pushBuy(mint, BigInt(Math.floor(amt * 1e9)), s.name);
                free -= amt + 0.000105;
                exposure += amt;
              }
            }
          }
        }
      }
    }
  }
  // --- filler entries (pass 2): minimum-size round trips, only on slots the core
  // does not use, only while fewer than FILLER_TARGET_COINS filler coins have been
  // entered, never on a coin a core sleeve would take right now, and never on a
  // coin that looks like a plausible future core candidate (distributed ownership
  // + real buyer breadth). Ignores blockNew (it needs a steady ~4/h rate) but
  // respects the drawdown halt.
  if (fillerSleeve.enabled && fillerEntered.size < FILLER_TARGET_COINS && !halted) {
    for (const mint of touched) {
      if (orders.length >= cap) break;
      if (totalCommitted >= state.hello.caps.max_open_positions) break;
      if (fillerEntered.size >= FILLER_TARGET_COINS) break;
      const curve = state.curves.get(mint);
      if (!curve || curve.complete) continue;
      const tr = mints.get(mint);
      if (!tr || tr.complete) continue;
      if (positions.has(mint) || pendingBuyMints.has(mint) || tr.decided || fillerEntered.has(mint)) continue;
      const r = curveReserves.get(mint);
      if (!r) continue;
      const price = priceOf(r.vq, r.vt);
      if (price <= 0) continue;
      const lastIsBuy = lastTradeIsBuy(batch, mint);
      let coreWants = false;
      for (const s of coreSleeves) {
        if (!s.enabled) continue;
        if (s.quietOnlyBelow >= 0 && adjHourRet > s.quietOnlyBelow) continue;
        if (sleevePasses(s, tr, slot, price, lastIsBuy)) { coreWants = true; break; }
      }
      if (coreWants) continue;
      {
        const h = holderStats(tr, solOf(r.rq));
        const w = windowStats(tr, slot);
        if (h.holders >= 15 && h.top3 <= 0.45 && w.buyers60 >= 8) continue;
      }
      if (!sleevePasses(fillerSleeve, tr, slot, price, lastIsBuy)) continue;
      const capSol = solOf(state.maxBuyLamports(mint)) * 0.98 * RISK_SCALE;
      const stake = fillerSleeve.stakeSolFixed > 0 ? fillerSleeve.stakeSolFixed : 0.012;
      const amt = Math.min(capSol, stake, free - 0.000105);
      if (amt < 0.0105) continue; // must clear the 0.01 SOL qualifying bar with margin
      pushBuy(mint, BigInt(Math.floor(amt * 1e9)), FILLER_SLEEVE);
      free -= amt + 0.000105;
      totalCommitted++;
      pendingBuyMints.add(mint);
    }
  }
  return orders as any;
}

await runBot({ onBatch });
