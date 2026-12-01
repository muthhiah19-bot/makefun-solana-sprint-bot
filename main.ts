#!/usr/bin/env node
/**
 * Solana memecoin paper-trading bot for make.fun's agent-fun/replay/v2 harness.
 *
 * Wire protocol (implemented here from the competition kit's protocol description):
 * the harness speaks JSON lines on stdin — one `hello`, then one `batch` per slot,
 * then `done`. This bot answers every batch with exactly one JSON reply line.
 * No clock, no randomness, no network: every decision is a pure function of the
 * batches seen so far, so two runs produce byte-identical action logs.
 *
 * Strategy (designed from the dev dataset, 1,222 mints / 126,801 trades):
 * - A new coin's price moves almost entirely in its first seconds: the median coin
 *   peaks +25% within 15 minutes of creation, then bleeds. Chasing the move after
 *   it happened loses to the 2-slot fill latency plus ~2.5% round-trip curve fees.
 * - The one signal that held up: the size of the single buy that first pushes a
 *   curve's real SOL reserve past 0.5 SOL. Coins whose crossing buy is >= 4 SOL
 *   kept running more often than the rest (win rate ~20% vs ~15% unfiltered).
 * - So: buy exactly 0.01 SOL (the guardrail minimum) on the first trade that
 *   pushes a mint's real reserve past 0.5 SOL, but only when that single trade
 *   is >= 4 SOL. Hold exactly 5 slots, then sell everything. No take-profit,
 *   no stop-loss: on this data both trigger on noise and cost more than they save.
 * - One round trip per mint, at most 5 open positions, tiny size: the goal is a
 *   compliant entry with the smallest possible bleed while keeping a chance at
 *   the fat right tail (a few coins run +100% or more in minutes).
 *
 * Dev-window backtest of this exact rule (offline replay of the kit dataset):
 * ~-0.03 SOL over a 6-hour window, ~50 round trips, max drawdown small. The
 * final window is different data, so this is a spread, not a promise.
 */

// ---------------------------------------------------------------------------
// Protocol types (only the fields this bot reads or writes).

interface Hello {
  type: 'hello';
  protocol: string;
  seed: string;
  capital: { lamports: string };
  caps: { max_open_positions: number; max_order_bps_of_real_reserve: number; max_orders_per_batch: number };
  latency_slots: number;
  fees: { protocol_bps_fallback: number; creator_bps_fallback: number; base_fee_lamports: string; priority_fee_lamports: string };
}

interface ChainEvent {
  event: 'TradeEvent' | 'CreateEvent' | 'CompleteEvent';
  mint: string;
  slot: number;
  is_buy?: boolean;
  quote_amount?: string;
  sol_amount?: string;
  virtual_token_reserves?: string;
  virtual_quote_reserves?: string;
  real_token_reserves?: string;
  real_quote_reserves?: string;
}

interface Mark {
  mint: string;
  slot: number;
  virtual_token_reserves: string;
  virtual_quote_reserves: string;
  real_token_reserves: string;
  real_quote_reserves: string;
}

interface Fill {
  client_id: string;
  mint: string;
  side: 'buy' | 'sell';
  status: 'filled' | 'rejected' | 'failed';
  reason: string | null;
}

interface Position {
  mint: string;
  token_amount: string;
  cost_lamports: string;
}

interface Batch {
  type: 'batch';
  seq: number;
  slot: number;
  events: ChainEvent[];
  marks: Mark[];
  fills: Fill[];
  account: { cash_lamports: string; positions: Position[] };
}

interface Done {
  type: 'done';
  seq: number;
  reason: string;
  account: { cash_lamports: string; positions: Position[] };
}

interface Order {
  side: 'buy' | 'sell';
  client_id: string;
  mint: string;
  quote_lamports?: string;
  token_amount?: string;
  max_slippage_bps: number;
}

// ---------------------------------------------------------------------------
// Strategy constants (lamports; 1 SOL = 1_000_000_000).

const BUY_SIZE = 10_000_000n; // 0.01 SOL: the guardrail minimum per round trip.
const REAL_RESERVE_TRIGGER = 500_000_000n; // 0.5 SOL of real reserve.
const MIN_CROSSING_BUY = 4_000_000_000n; // 4 SOL single buy that crosses the trigger.
const HOLD_SLOTS = 5; // sell 5 slots after the buy decision.
const MAX_SLIPPAGE_BPS = 10000; // accept any fill (memecoin fills move fast).

// ---------------------------------------------------------------------------
// Bot state.

interface Curve {
  mint: string;
  createdSlot: number | null;
  virtualToken: bigint;
  virtualQuote: bigint;
  realToken: bigint;
  realQuote: bigint;
  reservesSlot: number;
  complete: boolean;
}

class Bot {
  private hello: Hello | null = null;
  private slot = -1;
  private cash = 0n;
  private positions = new Map<string, { tokens: bigint; cost: bigint }>();
  private curves = new Map<string, Curve>();
  private pending = new Map<string, { mint: string; side: 'buy' | 'sell' }>();
  private nextId = 1;

  // Strategy books.
  private liquidSeen = new Set<string>(); // mint whose 0.5 SOL crossing was already judged.
  private buySlot = new Map<string, number>(); // mint -> decision slot of its buy.
  private doneMints = new Set<string>(); // mint already traded (or skipped after a failed buy).

  onHello(hello: Hello): void {
    this.hello = hello;
    this.cash = BigInt(hello.capital.lamports);
  }

  private txFee(): bigint {
    const h = this.hello as Hello;
    return BigInt(h.fees.base_fee_lamports) + BigInt(h.fees.priority_fee_lamports);
  }

  private newClientId(): string {
    return `o${this.nextId++}`;
  }

  private maxBuyLamports(mint: string): bigint {
    const h = this.hello as Hello;
    const c = this.curves.get(mint);
    if (c === undefined || c.complete) return 0n;
    return (c.realQuote * BigInt(h.caps.max_order_bps_of_real_reserve)) / 10000n;
  }

  private committedPositions(): number {
    const mints = new Set<string>(this.positions.keys());
    for (const p of this.pending.values()) {
      if (p.side === 'buy') mints.add(p.mint);
    }
    return mints.size;
  }

  private freeCash(): bigint {
    let free = this.cash;
    const tx = this.txFee();
    for (const p of this.pending.values()) {
      free -= tx;
      if (p.side === 'buy') free -= BUY_SIZE;
    }
    return free;
  }

  private curveFor(mint: string, slot: number): Curve {
    let c = this.curves.get(mint);
    if (c === undefined) {
      c = {
        mint,
        createdSlot: null,
        virtualToken: 0n,
        virtualQuote: 0n,
        realToken: 0n,
        realQuote: 0n,
        reservesSlot: slot,
        complete: false,
      };
      this.curves.set(mint, c);
    }
    return c;
  }

  /** Fold one batch into state (fills, account, marks, events, in that order). */
  applyBatch(batch: Batch): void {
    this.slot = batch.slot;
    for (const f of batch.fills) {
      const p = this.pending.get(f.client_id);
      if (p !== undefined) {
        this.pending.delete(f.client_id);
        if (f.status !== 'filled' && p.side === 'buy') {
          // Buy never landed: never retry this mint.
          this.doneMints.add(f.mint);
          this.buySlot.delete(f.mint);
        }
      }
    }
    this.cash = BigInt(batch.account.cash_lamports);
    this.positions.clear();
    for (const p of batch.account.positions) {
      const tokens = BigInt(p.token_amount);
      if (tokens > 0n) {
        this.positions.set(p.mint, { tokens, cost: BigInt(p.cost_lamports) });
      }
    }
    for (const m of batch.marks) {
      const c = this.curves.get(m.mint);
      if (c === undefined || m.slot < c.reservesSlot) continue;
      c.virtualToken = BigInt(m.virtual_token_reserves);
      c.virtualQuote = BigInt(m.virtual_quote_reserves);
      c.realToken = BigInt(m.real_token_reserves);
      c.realQuote = BigInt(m.real_quote_reserves);
      c.reservesSlot = m.slot;
    }
    for (const e of batch.events) {
      if (e.event === 'CreateEvent') {
        const c = this.curveFor(e.mint, e.slot);
        c.createdSlot = e.slot;
        c.virtualToken = BigInt(e.virtual_token_reserves as string);
        c.virtualQuote = BigInt(e.virtual_quote_reserves as string);
        c.realToken = BigInt(e.real_token_reserves as string);
        c.realQuote = 0n;
        c.reservesSlot = e.slot;
      } else if (e.event === 'TradeEvent') {
        const c = this.curveFor(e.mint, e.slot);
        c.virtualToken = BigInt(e.virtual_token_reserves as string);
        c.virtualQuote = BigInt(e.virtual_quote_reserves as string);
        c.realToken = BigInt(e.real_token_reserves as string);
        c.realQuote = BigInt(e.real_quote_reserves as string);
        c.reservesSlot = e.slot;
      } else {
        const c = this.curveFor(e.mint, e.slot);
        c.complete = true;
      }
    }
    // Positions the harness closed on its own (curve completed / window flattened).
    for (const mint of [...this.buySlot.keys()]) {
      if (!this.positions.has(mint) && ![...this.pending.values()].some((p) => p.mint === mint && p.side === 'buy')) {
        this.buySlot.delete(mint);
        this.doneMints.add(mint);
      }
    }
  }

  /** Decide this batch's orders. Pure function of state + this batch's events. */
  onBatch(batch: Batch): Order[] {
    const h = this.hello as Hello;
    const orders: Order[] = [];

    // 1. Exits: sell everything held for HOLD_SLOTS or more.
    for (const [mint, decidedSlot] of [...this.buySlot.entries()]) {
      const pos = this.positions.get(mint);
      if (pos !== undefined && batch.slot >= decidedSlot + HOLD_SLOTS) {
        const id = this.newClientId();
        orders.push({
          side: 'sell',
          client_id: id,
          mint,
          token_amount: pos.tokens.toString(),
          max_slippage_bps: MAX_SLIPPAGE_BPS,
        });
        this.pending.set(id, { mint, side: 'sell' });
        this.buySlot.delete(mint);
        this.doneMints.add(mint);
      }
    }

    // 2. Entries: first trade pushing a mint's real reserve past the trigger.
    if (this.committedPositions() < h.caps.max_open_positions) {
      for (const e of batch.events) {
        if (e.event !== 'TradeEvent') continue;
        const mint = e.mint;
        if (this.doneMints.has(mint) || this.liquidSeen.has(mint)) continue;
        if (this.positions.has(mint) || this.buySlot.has(mint)) continue;
        const curve = this.curves.get(mint);
        if (curve === undefined || curve.complete) continue;
        if (curve.realQuote < REAL_RESERVE_TRIGGER) continue;
        // This is the first trade with real reserve >= trigger: judge it once.
        this.liquidSeen.add(mint);
        const size = BigInt((e.quote_amount ?? e.sol_amount) as string);
        if (size < MIN_CROSSING_BUY) continue;
        if (this.committedPositions() >= h.caps.max_open_positions) break;
        if (this.freeCash() < BUY_SIZE + this.txFee()) break;
        if (this.maxBuyLamports(mint) < BUY_SIZE) continue;
        const id = this.newClientId();
        orders.push({
          side: 'buy',
          client_id: id,
          mint,
          quote_lamports: BUY_SIZE.toString(),
          max_slippage_bps: MAX_SLIPPAGE_BPS,
        });
        this.pending.set(id, { mint, side: 'buy' });
        this.buySlot.set(mint, batch.slot);
      }
    }

    if (orders.length > h.caps.max_orders_per_batch) {
      throw new Error(`batch ${batch.seq}: ${orders.length} orders over cap ${h.caps.max_orders_per_batch}`);
    }
    return orders;
  }

  onDone(done: Done): void {
    this.cash = BigInt(done.account.cash_lamports);
    console.error(`done: ${done.reason}, cash=${this.cash.toString()} lamports`);
  }
}

// ---------------------------------------------------------------------------
// Line loop: read JSON lines from stdin, write one reply per batch to stdout.

async function main(): Promise<void> {
  const bot = new Bot();
  let buffer = '';
  const decoder = new TextDecoder('utf-8', { fatal: true });
  for await (const chunk of process.stdin) {
    buffer += decoder.decode(chunk as Uint8Array, { stream: true });
    let nl = buffer.indexOf('\n');
    while (nl !== -1) {
      const line = buffer.slice(0, nl).replace(/\r$/, '');
      buffer = buffer.slice(nl + 1);
      if (line.trim() !== '') {
        handleLine(bot, line);
      }
      nl = buffer.indexOf('\n');
    }
  }
  if (buffer.trim() !== '') {
    handleLine(bot, buffer);
  }
}

function handleLine(bot: Bot, line: string): void {
  const msg = JSON.parse(line) as { type?: string };
  if (msg.type === 'hello') {
    bot.onHello(msg as unknown as Hello);
  } else if (msg.type === 'batch') {
    const batch = msg as unknown as Batch;
    bot.applyBatch(batch);
    const orders = bot.onBatch(batch);
    process.stdout.write(JSON.stringify({ type: 'reply', seq: batch.seq, orders }) + '\n');
  } else if (msg.type === 'done') {
    bot.onDone(msg as unknown as Done);
  } else {
    throw new Error(`unknown message type ${JSON.stringify(msg.type)}`);
  }
}

main().catch((err: unknown) => {
  console.error(err instanceof Error ? err.stack ?? err.message : String(err));
  process.exit(1);
});
