from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from . import backtest as bt
from . import datafeed, evidence, exodata, forwardtest, journal, models, session
from .config import load_settings
from .features import FEATURE_GROUPS, build_panel, feature_columns, thin_groups
from .models import Genome

# t-statistic the sentiment on/off flip must reach (see models.ablate_sentiment) before the lab
# adopts it. Override: universe.json -> evolution.sentiment_min_t.
SENT_MIN_T = 2.0


def configure(cfg) -> None:
    """Apply the config's evaluation/training switches to the modules that read them. Must run
    before ANYTHING trains or scores: the daily live model and the lab's backtests have to use the
    same target and the same purging, or the backtest isn't of the strategy that trades."""
    evo = cfg.get("evolution", {})
    bt.configure_fitness(cfg.get("fitness"))
    models.configure_purge(evo.get("purge_labels", True))
    models.configure_target(evo.get("target_scale", "raw"))
    bt.configure_vol_target(cfg.get("vt_max_scale", 3.0))


def _sentiment_symbols(cfg, symbols) -> list:
    """Symbols whose news sentiment is collected and used. A symbol added to the universe has NO
    sentiment history: training would see zeros for it while the live run starts seeing real
    scores — a train/serve skew. So the config can pin the list (sentiment_symbols); the symbols it
    leaves out get the same zeros in training and live until a backfill covers them (then remove
    the key). Default: every symbol."""
    pinned = cfg.get("sentiment_symbols")
    return [x for x in symbols if x in pinned] if pinned else list(symbols)


def book_mode(s, cfg) -> str:
    """"ml" (trade the champion's signals) or "hold" (trade the hold-everything book). Only
    evolution.baseline_gate = "fallback" ever switches to hold, and only when the lab found the
    champion clearly behind holding — see _update_book_mode. Anything unreadable means "ml"."""
    if cfg.get("evolution", {}).get("baseline_gate", "promote") != "fallback":
        return "ml"
    try:
        return "hold" if json.load(open(os.path.join(s.model_dir, "book_mode.json"))).get("mode") == "hold" else "ml"
    except Exception:
        return "ml"


def _update_book_mode(s, cfg, champ_score, hold_score, champion_name) -> str | None:
    """Fallback gate with hysteresis. Go to hold when the champion trails the hold baseline by
    more than evolution.fallback_margin; come back to ml only once it leads by that much. In
    between the mode stays as it was, so one noisy lab run can't flip the book back and forth."""
    evo = cfg.get("evolution", {})
    if evo.get("baseline_gate", "promote") != "fallback":
        return None
    m = float(evo.get("fallback_margin", 0.25))
    mode = book_mode(s, cfg)
    if champ_score <= hold_score - m:
        mode = "hold"
    elif champ_score >= hold_score + m:
        mode = "ml"
    os.makedirs(s.model_dir, exist_ok=True)
    json.dump({"mode": mode, "ts": pd.Timestamp.now("UTC").isoformat(), "champion": champion_name,
               "champion_score": round(float(champ_score), 3), "baseline_score": round(float(hold_score), 3),
               "margin": m}, open(os.path.join(s.model_dir, "book_mode.json"), "w"), indent=2)
    return mode


def _clean(d):
    return {k: (None if isinstance(v, float) and v != v else v) for k, v in d.items()}


def _universe(cfg):
    stocks, cryptos = cfg.get("stocks", []), cfg.get("cryptos", [])
    return stocks, cryptos, stocks + cryptos, {**{x: "stock" for x in stocks},
                                               **{x: "crypto" for x in cryptos}}


def load_champion(s) -> Genome:
    p = os.path.join(s.model_dir, "champion_genome.json")
    if os.path.exists(p):
        return Genome(**json.load(open(p)))
    b = models.load_bundle(os.path.join(s.model_dir, "champion.joblib"))
    return b["genome"] if b else Genome()


def save_champion(s, genome, model=None):
    import shutil
    os.makedirs(s.model_dir, exist_ok=True)
    cur = os.path.join(s.model_dir, "champion_genome.json")
    if os.path.exists(cur):                                    # keep previous champion for rollback
        shutil.copy(cur, os.path.join(s.model_dir, "champion_genome.prev.json"))
        bj = os.path.join(s.model_dir, "champion.joblib")
        if os.path.exists(bj):
            shutil.copy(bj, os.path.join(s.model_dir, "champion.prev.joblib"))
    json.dump(asdict(genome), open(cur, "w"), indent=2)
    if model is not None:
        models.save_bundle(os.path.join(s.model_dir, "champion.joblib"), genome, model)


# ---------------------------------------------------------------- session bookkeeping
def _events(jpath: str, kind: str, limit=500) -> pd.DataFrame:
    df = journal.read(jpath, kind=kind, limit=limit)
    if not df.empty:
        df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_localize(None)
    return df


def _evolution_sessions(jpath: str, cfg) -> pd.Series:
    df = _events(jpath, "evolution", 200)
    return session.session_dates(cfg, df["ts"]) if not df.empty else pd.Series(dtype="datetime64[ns]")


def evolved_on(jpath: str, cfg, day) -> bool:
    """Cooldown: has the Strategy Lab already run for this session (any trigger)?"""
    return bool((_evolution_sessions(jpath, cfg) == day).any())


def lab_due(jpath: str, cfg, day) -> bool:
    """Weekly lab keyed on the SESSION's weekday, so a Saturday run that GitHub starts after
    midnight UTC still counts as Saturday — plus a catch-up if a whole scheduled run was dropped."""
    evo = cfg.get("evolution", {})
    past = _evolution_sessions(jpath, cfg)
    if not evo.get("enabled") or (past == day).any():
        return False
    if day.weekday() == int(evo.get("weekday", 5)):
        return True
    return not past.empty and (day - past.max()).days >= 8


def ran_for_session(jpath: str, cfg, day) -> bool:
    """Did an after-close run already log signals for this session? Lets a backup cron exit
    early — and a mid-session manual run doesn't count, so it can't block the real one."""
    df = _events(jpath, "signals", 50)
    if df.empty:
        return False
    same = session.session_dates(cfg, df["ts"]).values == np.datetime64(day)
    return bool((same & (df["ts"] >= session.close_utc(cfg, day)).values).any())


def _lab_payloads(jpath: str) -> list:
    """The journal's past evolution events as dicts. Every lab run was another chance for some
    genome to look good on this data by luck; evidence.lab_trials counts them for the deflated
    Sharpe."""
    out = []
    try:
        for p in journal.read(jpath, "evolution", 5000)["payload"]:
            try:
                out.append(json.loads(p))
            except Exception:
                continue
    except Exception:
        pass
    return out


def _write_evidence(s, key: str, brief: dict):
    """data/evidence.json = the newest verdicts ('live' = journaled signals vs what followed,
    'lab' = the champion's walk-forward backtest vs holding). Read-modify-write so the two
    writers (daily run, lab) don't erase each other."""
    path = os.path.join(s.data_dir, "evidence.json")
    try:
        cur = json.load(open(path)) if os.path.exists(path) else {}
    except Exception:
        cur = {}
    cur[key] = brief
    os.makedirs(s.data_dir, exist_ok=True)
    json.dump(cur, open(path, "w"), indent=2, default=str)


def log_closes(jpath: str, bars: dict, keep_days: int = 300, today=None):
    """Journal the daily closes the day's decisions were made on, so the live record can be re-scored
    from the repo alone, without market-data keys. Works cell by cell (date x symbol): it logs what the
    journal is missing -- including symbols added to the universe later and stocks whose bar was not out
    yet when a crypto-only date was first logged -- and re-logs a cell whose price has since been
    corrected (later events win). Dates from today (UTC) on are skipped: a day still in progress has no
    close yet, only a partial bar. Returns how many dates were written."""
    try:
        px = pd.DataFrame({k: v["close"] for k, v in bars.items()}).sort_index()
        px.index = pd.DatetimeIndex(px.index).tz_localize(None) if px.index.tz is not None else px.index
        cutoff = pd.Timestamp(today if today is not None else pd.Timestamp.now("UTC")).tz_localize(None).normalize()
        px = px[px.index < cutoff].iloc[-keep_days:]
        done = evidence.closes_from_journal(journal.read(jpath, "closes", 5000))
        if len(done):
            old = done.reindex(index=px.index, columns=px.columns)
            same = (old - px).abs() <= 1e-6 * px.abs().clip(lower=1e-9)
            new = px.where(px.notna() & ~same)
        else:
            new = px
        new = new.dropna(how="all")
        if new.empty:
            return 0
        payload = {f"{d:%Y-%m-%d}": {k: round(float(v), 6) for k, v in row.items() if v == v}
                   for d, row in new.iterrows()}
        journal.log(jpath, "closes", {"closes": payload})
        return len(payload)
    except Exception:
        return 0


def record_live_evidence(s, cfg, jpath: str, closes: pd.DataFrame, horizon: int, allow_short=False):
    """Score the whole live signal record with the overlap-robust edge test and file the verdict.
    Never raises: a failure here must not touch the trading run."""
    try:
        rep = evidence.live_evidence(journal.read(jpath, limit=10000), closes, horizon,
                                     session_cfg=cfg, long_only=not allow_short)
        brief = evidence.brief_live(rep)
        brief["asof"] = f"{pd.Timestamp.now('UTC'):%Y-%m-%d}"
        journal.log(jpath, "evidence", brief)
        _write_evidence(s, "live", brief)
        return brief
    except Exception:
        return None


def compute_live_ic(jpath: str, bars: dict, horizon: int, cfg=None):
    """Spearman IC between journaled signals and realized forward returns. Cheap —
    no retraining, just correlation on data that's already local (journal + closes)."""
    try:
        from . import forwardtest
        jdf = journal.read(jpath, limit=10000)
        closes = pd.DataFrame({k: v["close"] for k, v in bars.items()})
        rep = forwardtest.report(forwardtest.signal_events(jdf), closes, horizon=horizon,
                                 session_cfg=cfg)
        return rep.get("ic"), rep.get("n", 0)
    except Exception:
        return None, 0


# ---------------------------------------------------------------- data health
def data_health(bars: dict, macro, panel, genome: Genome, asset_map: dict, day,
                max_nan=0.3) -> dict:
    """Pre-trade sanity check. Every fetch in datafeed fails *silently* (returns empty), so
    without this a rate-limited run still trains, predicts and trades on median-filled
    placeholders. A stock with no bar for this session (weekend/holiday) is simply not tradable,
    not an issue — unless other stocks do have one, which means its own feed failed."""
    issues, tradable = [], []
    cols = [c for c in feature_columns(genome) if c in panel.columns]
    stocks_with_bar = [x for x, df in bars.items()
                       if asset_map.get(x) == "stock" and df.index[-1] >= day]
    macro_ok = True
    if genome.use_macro:
        mm = macro.dropna(how="all") if macro is not None else pd.DataFrame()
        if (mm.empty or (day - mm.index[-1]).days > 5
                or mm.iloc[-1].reindex(["vix_lvl", "spy_ret21"]).isna().any()):
            macro_ok = False
            issues.append("macro data missing or stale — holding every position")
    for sym, df in bars.items():
        last = df.index[-1]
        if asset_map.get(sym) == "stock" and last < day:
            if stocks_with_bar:
                issues.append(f"{sym}: no bar for {day:%Y-%m-%d} while other stocks have one")
            continue
        if asset_map.get(sym) != "stock" and (day - last).days > 1:
            issues.append(f"{sym}: last bar {last:%Y-%m-%d} is stale")
            continue
        row = panel[panel["symbol"] == sym].tail(1)
        nan_share = float(row[cols].isna().mean(axis=1).iloc[0]) if cols and not row.empty else 0.0
        if nan_share > max_nan:
            issues.append(f"{sym}: {nan_share:.0%} of features missing")
            continue
        if macro_ok:
            tradable.append(sym)
    return {"tradable": tradable, "issues": issues,
            "sources": {x: df.attrs.get("source") for x, df in bars.items()}}


# ---------------------------------------------------------------- sizing
def _sized_book(recent, closes, genome, cfg, cryptos):
    """Signals -> the portfolio this run holds, under the configured sizing (including any
    "+vt<N>" volatility target). Computed ONCE per run: it is written to latest_signals.json (the
    dashboard shows exactly this), journaled (the forward test scores it) and traded from, so
    the Daily tab, the paper account and the backtest can't drift apart. Returns (book dict,
    weights Series). If the sizing can't be applied it fails SAFE: the plain unscaled book is
    used and the reason is recorded."""
    sizing = cfg.get("sizing", "equal")
    base, target_vol = bt.parse_sizing(sizing)
    allow_short = cfg.get("allow_short", False)

    def weights(sz):
        w = bt.target_weights(recent, closes, genome.max_leverage, sz, allow_short=allow_short).iloc[-1]
        for sym in cryptos:                                   # Alpaca: no crypto shorts
            if sym in w:
                w[sym] = max(w[sym], 0.0)
        return w.fillna(0.0)

    note = None
    try:
        w = weights(sizing)
    except Exception as e:
        w, note = weights(base), f"sizing '{sizing}' failed ({type(e).__name__}: {e}); traded the plain '{base}' book"
    try:
        base_w = weights(base) if target_vol else w
    except Exception:
        base_w = w
    gross, base_gross = float(w.abs().sum()), float(base_w.abs().sum())
    book = {"sizing": sizing if note is None else base,
            "target_vol": target_vol if note is None else None,
            "max_leverage": genome.max_leverage,
            "weights": {k: round(float(v), 5) for k, v in w.items()},
            "gross": round(gross, 4), "base_gross": round(base_gross, 4),
            "scale": round(gross / base_gross, 3) if base_gross > 1e-9 else None,
            "expected_vol": None}
    try:
        ev = bt.expected_vol(w, closes)
        book["expected_vol"] = None if ev != ev else round(ev, 4)
    except Exception:
        pass
    if note:
        book["note"] = note
    return book, w


# ---------------------------------------------------------------- strategy lab
def _search_and_maybe_promote(s, cfg, panel, genome, jpath, trigger, live_ic=None, n_obs=0,
                              exclude_groups=(), exec_open=()):
    """Run the Strategy Lab (search + champion/challenger comparison) and promote if the
    challenger clears promote_margin AND promote_min_score. Champion and challengers are scored
    by the same function with the same costs, execution model and sizing. Never trades."""
    evo = cfg.get("evolution", {})
    configure(cfg)
    # The evaluation window starts at `cutoff`; models are trained on the history BEFORE it (the
    # panel is ~4 years), so every genome is scored over the same ~2 years of genuinely
    # out-of-sample days instead of burning part of the window on its own warm-up.
    cutoff = (pd.Timestamp.now("UTC").tz_localize(None)
              - pd.Timedelta(days=365 * evo.get("eval_years", 2))).normalize()   # a date, so the event's eval_start reproduces it
    cost = cfg.get("fee_bps", 2) + cfg.get("slippage_bps", 5)
    sizing = cfg.get("sizing", "equal")
    allow_short = cfg.get("allow_short", False)             # score the book the account actually trades
    # Vary the seed per calendar day so each run explores new territory; still reproducible.
    seed = evo.get("seed") or int(pd.Timestamp.now("UTC").strftime("%Y%m%d"))

    if evo.get("method", "evolution") == "optuna":
        from . import optimize
        storage = f"sqlite:///{os.path.join(s.data_dir, 'optuna.db')}"   # warm-starts weekly
        rows, _, _study = optimize.optimize(panel, n_trials=evo.get("trials", 25), seed=seed,
                                       cost_bps=cost, storage=storage, exclude_groups=exclude_groups,
                                       exec_open=exec_open, sizing=sizing,
                                       allow_short=allow_short, eval_start=cutoff)
        _sr = [t.user_attrs["sharpe"] for t in _study.trials if t.user_attrs.get("sharpe") is not None]
        n_tried, sr_sd = len(_study.trials), (float(np.std(_sr, ddof=1)) if len(_sr) > 2 else None)
    else:
        rows, _hist = models.evolve(panel, pop_size=evo.get("pop_size", 6),
                                generations=evo.get("generations", 2), cost_bps=cost, seed=seed,
                                exclude_groups=exclude_groups, exec_open=exec_open, sizing=sizing,
                                allow_short=allow_short, eval_start=cutoff,
                                time_budget=60 * float(evo.get("lab_time_budget_min", 45)))
        n_tried, sr_sd = _hist.attrs.get("n_evaluated"), _hist.attrs.get("trial_sharpe_sd")
    # the champion AND the hold book it has to beat, over the same dates; the walk-forward signals
    # and daily returns are kept for the edge tests below (same arithmetic as score_genome /
    # hold_baseline, which the lab uses for the challengers)
    rec = None
    try:
        rec = models.genome_record(panel, genome, cost, exec_open, sizing,
                                   allow_short=allow_short, eval_start=cutoff)
        champ_score, champ_m = rec["score"], rec["result"].metrics
        hold_score = rec["hold_score"]
        hold_m = rec["hold"].metrics if rec["hold"] is not None else {}
    except Exception:
        champ_score, champ_m, hold_score, hold_m = -999.0, {}, None, {}
    challenger = rows[0]
    min_score = evo.get("promote_min_score", 0.0)
    min_exposure = evo.get("promote_min_exposure", 0.10)
    gate = evo.get("baseline_gate", "promote")             # off | promote | fallback
    base_floor = (hold_score + float(evo.get("baseline_margin", 0.0))
                  if gate != "off" and hold_score is not None else None)
    _met = lambda m: {k: (round(float(m[k]), 3) if m.get(k) is not None else None)
                      for k in ("sharpe", "cagr", "max_drawdown", "exposure")} if m else None
    event = {"trigger": trigger, "seed": seed, "eval_version": 2, "eval_start": f"{cutoff:%Y-%m-%d}",
             "allow_short": allow_short, "champion": genome.name,
             "champion_score": round(champ_score, 3), "champion_metrics": _met(champ_m),
             "champion_live_ic": (round(live_ic, 3) if live_ic is not None else None),
             "champion_live_obs": n_obs,
             "baseline": ({"score": round(hold_score, 3), **_met(hold_m)} if hold_score is not None else None),
             "baseline_gate": gate,
             "challenger": challenger["name"], "challenger_score": challenger["score"],
             "challenger_exposure": challenger.get("exposure"),
             "excluded": list(exclude_groups), "sizing": sizing,
             "n_evaluated": n_tried, "trial_sharpe_sd": (round(sr_sd, 3) if sr_sd else None)}
    if rec is not None and rec.get("hold") is not None:
        # Is the champion's backtest edge distinguishable from luck? Tested after market beta, and
        # discounted for the number of genomes the lab has tried (best-of-N selection). The lab
        # window is NOT out-of-sample for the genome that was picked on it — the live record is.
        try:
            _prior = _lab_payloads(jpath)
            _n_trials, _sd = evidence.lab_trials(
                _prior + [{"n_evaluated": n_tried, "trial_sharpe_sd": sr_sd}], n_tried or 0)
            be = evidence.backtest_evidence(
                rec["signals"], rec["prices"], rec["result"].returns, rec["hold"].returns,
                genome.horizon, n_trials=_n_trials, trial_sr_sd=_sd,
                long_only=not allow_short, n_boot=1000, max_shifts=1000)
            event["evidence"] = evidence.brief_backtest(be)
            _write_evidence(s, "lab", {"asof": f"{pd.Timestamp.now('UTC'):%Y-%m-%d}", **event["evidence"]})
        except Exception as exc:
            event["evidence"] = {"error": str(exc)[:200]}

    # Sentiment A/B: the champion as it is vs the same champion with news sentiment flipped. The
    # search above can only stumble on sentiment inside some other genome; this tests it on its
    # own, against the model actually trading: a low-noise test for whether it adds information
    # at all, plus a sanity check on the twin's book (see models.ablate_sentiment).
    ab = None
    if "sentiment" not in exclude_groups and evo.get("sentiment_ablation", True):
        try:
            ab = models.ablate_sentiment(panel, genome, cost, exec_open, sizing,
                                         min_t=evo.get("sentiment_min_t", SENT_MIN_T), info_panel=panel,
                                         allow_short=allow_short, eval_start=cutoff)
        except Exception as e:
            event["sentiment_ab"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    if ab:
        with_, without = (ab["base"], ab["twin"]) if ab["genome_uses_sentiment"] else (ab["twin"], ab["base"])
        event["sentiment_ab"] = {
            "champion_uses": ab["genome_uses_sentiment"],
            "with": round(with_["full"], 3), "without": round(without["full"], 3),
            "ic_with": round(with_["ic"], 3), "ic_without": round(without["ic"], 3),
            "info_t": (round(ab["info_t"], 2) if ab["info_t"] == ab["info_t"] else None),
            "min_t": ab["min_t"], "better": ab["better"]}

    # Live shadow evidence (see run()): the real, out-of-sample answer, once enough sessions matured.
    sh = {}
    if "sentiment" not in exclude_groups and evo.get("sentiment_shadow", True):
        try:
            closes_p = panel.pivot_table(index="date", columns="symbol", values="close").sort_index()
            sh = forwardtest.shadow_report(
                journal.read(jpath, limit=20000), closes_p, genome.horizon, session_cfg=cfg,
                base=genome.name, min_obs=evo.get("sentiment_shadow_min_obs", 60),
                min_t=evo.get("sentiment_min_t", SENT_MIN_T))
        except Exception:
            sh = {}
    if sh.get("n"):
        event["sentiment_shadow"] = {
            "sessions": sh["n"], "shadow_uses_sentiment": sh["shadow_uses_sentiment"],
            "ic_real": round(sh["ic_main"], 3), "ic_shadow": round(sh["ic_shadow"], 3),
            "edge_t": (round(sh["edge_t"], 2) if sh.get("edge_t") == sh.get("edge_t") else None),
            "min_sessions": sh.get("min_obs"), "better": sh.get("better", False)}

    cands = [("search", challenger)]
    if ab and ab["better"]:
        tw = ab["twin"]
        cands.append(("sentiment_ab", {"genome": ab["twin_genome"], "name": ab["twin_genome"].name,
                                       "score": round(tw["full"], 3), "exposure": round(tw["exposure"], 3)}))
    if sh.get("better"):
        twin_g = models.sentiment_twin(genome)
        try:
            tw_score, tw_m = models.score_genome(panel, twin_g, cost, exec_open, sizing,
                                                 allow_short=allow_short, eval_start=cutoff)
        except Exception:
            tw_score, tw_m = -999.0, {}
        cands.append(("sentiment_shadow", {"genome": twin_g, "name": twin_g.name, "score": round(tw_score, 3),
                                           "exposure": round(float(tw_m.get("exposure") or 0.0), 3)}))

    def _passes(how, c):
        floor = c["score"] > min_score and (c.get("exposure") or 0.0) >= min_exposure
        if how == "sentiment_shadow":              # proven live: the backtest only has to be sane
            return floor
        if base_floor is not None and c["score"] <= base_floor:
            return False                           # a model that can't beat just holding has no business trading
        return floor and c["score"] > champ_score + evo.get("promote_margin", 0.05)

    winners = [(how, c) for how, c in cands if _passes(how, c)]
    if winners:
        winners.sort(key=lambda t_: (t_[0] != "sentiment_shadow", -t_[1]["score"]))
        how, best = winners[0]
        g = best["genome"]
        save_champion(s, g, models.train_final_model(panel, g))
        event["promoted"], event["promoted_via"] = g.name, how
        champ_score = best["score"]
    else:
        ch_exposure = challenger.get("exposure") or 0.0
        event["promoted"] = None
        event["promote_blocked_reason"] = (
            "below promote_min_score" if challenger["score"] <= min_score else
            "below promote_min_exposure" if ch_exposure < min_exposure else
            "below hold baseline" if base_floor is not None and challenger["score"] <= base_floor else None)
    if hold_score is not None:
        mode = _update_book_mode(s, cfg, champ_score, hold_score, event.get("promoted") or genome.name)
        if mode:
            event["book_mode"] = mode
    journal.log(jpath, "evolution", event)
    return event


def _sentiment(cfg, s, symbols, update: bool):
    """(sentiment features, days of history, ready?). Sentiment only counts once the accumulated
    store spans the evaluation window; before that it is ~zero in training/backtests but real
    live — a train/serve skew the lab can't see — so it's switched off everywhere."""
    evo = cfg.get("evolution", {})
    path = os.path.join(s.data_dir, "sentiment.csv")
    symbols = _sentiment_symbols(cfg, symbols)
    store = (datafeed.update_sentiment_store(symbols, s, path, cfg.get("sentiment_backend", "auto"))
             if update else datafeed.load_sentiment_store(path))
    days = datafeed.sentiment_coverage_days(store)
    need = evo.get("sentiment_min_days", 365 * evo.get("eval_years", 2))
    return datafeed.sentiment_features(store, symbols), days, days >= need


def _effective(genome: Genome, sent_ready: bool) -> Genome:
    return genome if sent_ready or not genome.use_sentiment else replace(genome, use_sentiment=False)


def _exclusions(cfg, sent_ready: bool, panel=None) -> tuple:
    """Feature groups the lab may not search over: the ones listed in the config, plus (given the
    panel) any group that is mostly empty right now — a snapshot group still accumulating, or a
    data source that failed to load — which unlock by themselves once the history is there."""
    evo = cfg.get("evolution", {})
    ex = tuple(evo.get("exclude_feature_groups", []))
    if panel is not None:
        ex += tuple(g for g in thin_groups(panel, float(evo.get("min_group_coverage", 0.6))) if g not in ex)
    return ex if sent_ready else ex + ("sentiment",)


def check_intraday(config_path="universe.json") -> dict | None:
    """Lightweight IC health check (manual trigger). Step 1 is cheap (closes + the journal, no
    retraining); it only escalates to a Strategy Lab run if the live IC has genuinely degraded
    and the lab hasn't already run this session. The daily run() performs the same check."""
    s = load_settings()
    cfg = json.load(open(config_path))
    configure(cfg)
    evo = cfg.get("evolution", {})
    if not (evo.get("enabled") and evo.get("intraday_reaction", True)):
        return None
    jpath = os.path.join(s.data_dir, "journal.db")
    day = session.as_of(cfg)
    if evolved_on(jpath, cfg, day):
        return None

    stocks, _, symbols, asset_map = _universe(cfg)
    genome = load_champion(s)
    short_start = dt.datetime.utcnow() - dt.timedelta(days=400)
    bars = {k: v for k, v in datafeed.get_daily_bars(symbols, asset_map, short_start,
                                                     dt.datetime.utcnow(), s).items() if len(v) > 20}
    if not bars:
        return None
    live_ic, n_obs = compute_live_ic(jpath, bars, genome.horizon, cfg)
    panic = (live_ic is not None and n_obs >= evo.get("ic_min_obs", 60)
             and live_ic < evo.get("ic_panic_threshold", -0.02))
    if not panic:
        return None

    start = dt.datetime.utcnow() - dt.timedelta(days=365 * cfg.get("years", 4))
    bars = {k: v for k, v in datafeed.get_daily_bars(symbols, asset_map, start,
                                                     dt.datetime.utcnow(), s).items() if len(v) > 120}
    macro = datafeed.get_macro(start, s)
    sent, _, sent_ready = _sentiment(cfg, s, symbols, update=False)
    exo = exodata.get_exo(start, os.path.join(s.data_dir, "snapshots.csv"))
    exo["econ"] = datafeed.get_econ_sentiment(start, s)
    full = Genome(feature_groups=tuple(FEATURE_GROUPS), use_macro=True, use_sentiment=True)
    panel = build_panel(bars, macro, sent, full, exo)
    return _search_and_maybe_promote(s, cfg, panel, _effective(genome, sent_ready), jpath,
                                     "ic_panic", live_ic, n_obs, _exclusions(cfg, sent_ready, panel), stocks)


def run(config_path="universe.json", force_evolve=False, no_trade=False,
        promote: Genome | None = None, skip_if_done=False) -> dict:
    s = load_settings()
    cfg = json.load(open(config_path))
    configure(cfg)
    evo = cfg.get("evolution", {})
    stocks, cryptos, symbols, asset_map = _universe(cfg)
    start = dt.datetime.utcnow() - dt.timedelta(days=365 * cfg.get("years", 4))
    jpath = os.path.join(s.data_dir, "journal.db")
    day = session.as_of(cfg)
    out = {"ts": pd.Timestamp.now("UTC").isoformat(), "session": f"{day:%Y-%m-%d}", "symbols": symbols}
    if skip_if_done and ran_for_session(jpath, cfg, day):
        return {**out, "skipped": "this session already has an after-close run"}

    # 1. data
    bars = {k: v for k, v in datafeed.get_daily_bars(symbols, asset_map, start,
                                                     dt.datetime.utcnow(), s).items() if len(v) > 120}
    macro = datafeed.get_macro(start, s)
    sent, sent_days, sent_ready = _sentiment(cfg, s, symbols, update=True)
    snaps = exodata.collect_snapshots(cfg.get("snapshot_symbols", symbols), asset_map,
                                      os.path.join(s.data_dir, "snapshots.csv"))
    exo = {"options_market": exodata.options_market_history(start),
           "onchain": exodata.onchain_history(), "snapshots": snaps,
           "econ": datafeed.get_econ_sentiment(start, s)}

    # 2. champion (+ a promotion requested from the UI) and latest signals
    full = Genome(feature_groups=tuple(FEATURE_GROUPS), use_macro=True, use_sentiment=True)
    panel = build_panel(bars, macro, sent, full, exo)
    genome = load_champion(s)
    if promote is not None:
        save_champion(s, promote, models.train_final_model(panel, _effective(promote, sent_ready)))
        journal.log(jpath, "evolution", {"trigger": "manual_promote", "champion": genome.name,
                                         "promoted": promote.name})
        genome = promote
    live = _effective(genome, sent_ready)
    model = models.train_final_model(panel, live)
    recent = models.recent_signals(panel, live, model)
    latest = recent.iloc[-1]
    health = data_health(bars, macro, panel, live, asset_map, day)
    closes = pd.DataFrame({k: v["close"] for k, v in bars.items()}).sort_index().ffill()
    # What gets traded: the champion's signals — or, only under baseline_gate = "fallback" and only
    # while the lab has found the champion clearly behind holding, the hold-everything book. The
    # champion's own signals are journaled either way, so its forward test (live IC) keeps going.
    mode = book_mode(s, cfg)
    traded = recent if mode == "ml" else pd.DataFrame(1.0, index=recent.index, columns=recent.columns)
    book, w_book = _sized_book(traded, closes, live, cfg, cryptos)
    book["mode"] = mode
    out["genome"] = genome.name
    out["signals"] = _clean({k: round(float(v), 4) for k, v in latest.items()})
    out["tradable"] = health["tradable"]
    out["book"] = book
    out["data_health"] = {"issues": health["issues"], "sources": health["sources"]}
    out["sentiment_days"] = sent_days
    if live.use_sentiment != genome.use_sentiment:
        out["sentiment_note"] = (f"sentiment off: {sent_days} days of history, needs "
                                 f"{evo.get('sentiment_min_days', 365 * evo.get('eval_years', 2))}")
    if not macro.empty:
        m = macro.iloc[-1]
        out["regime"] = _clean({"vix": round(float(m.get("vix_lvl", np.nan)), 2),
                                "vix_z": round(float(m.get("vix_z", np.nan)), 2),
                                "spy_ret21": round(float(m.get("spy_ret21", np.nan)), 4),
                                "usdidr": round(float(m.get("usdidr_lvl", np.nan)), 1),
                                "usdidr_chg5": round(float(m.get("usdidr_chg5", np.nan)), 4)})
    json.dump(out, open(os.path.join(s.data_dir, "latest_signals.json"), "w"),
              indent=2, default=str)
    # the forward test only gets genuinely new observations: a stock's carried-over value on a
    # weekend, or a symbol with broken data, is logged as None instead of a duplicate/garbage row
    journal.log(jpath, "signals", {k: (v if k in health["tradable"] else None)
                                   for k, v in out["signals"].items()})
    journal.log(jpath, "weights", {**{k: v for k, v in book.items() if k != "weights"},
                                   "weights": {k: (v if k in health["tradable"] else None)
                                               for k, v in book["weights"].items()}})
    if health["issues"]:
        journal.log(jpath, "data_health", health)

    # Shadow twin: the same strategy with news sentiment switched the other way, run every day
    # next to the real one but NEVER traded. Its journaled signals are scored against realized
    # returns exactly like the real ones (forwardtest.shadow_report) — the only out-of-sample
    # evidence on whether sentiment helps; a 2-year backtest can't tell a modest edge from noise.
    if sent_ready and evo.get("sentiment_shadow", True):
        try:
            twin = models.sentiment_twin(live)
            tsig = models.recent_signals(panel, twin, models.train_final_model(panel, twin)).iloc[-1]
            journal.log(jpath, "shadow", {
                "base": genome.name, "genome": twin.name, "uses_sentiment": twin.use_sentiment,
                "signals": {k: (round(float(v), 4) if k in health["tradable"] and v == v else None)
                            for k, v in tsig.items()}})
        except Exception:
            pass                                       # a failed shadow must never touch the real run

    # 3. paper-trade rebalance of the tradable symbols only (Alpaca queues stock orders placed
    #    after close for the next open; crypto fills now). Untradable symbols keep their position.
    if cfg.get("trade", True) and not no_trade and datafeed.has_alpaca(s):
        tc = datafeed.trading_client(s)
        try:
            out["market_open"] = bool(tc.get_clock().is_open)
        except Exception:
            out["market_open"] = None
        w = w_book                                            # the same book that was just recorded
        equity = float(tc.get_account().equity)
        targets = {sym: float(w[sym]) * equity for sym in health["tradable"] if sym in w}
        if targets:
            results = datafeed.rebalance(tc, targets, asset_map)
            journal.log(jpath, "orders", results)
            out["orders"] = results

    log_closes(jpath, bars)
    out["evidence"] = record_live_evidence(s, cfg, jpath, closes, genome.horizon,
                                           cfg.get("allow_short", False))

    # 4. autonomous Strategy Lab: scheduled (session weekday / catch-up) + live-IC-triggered
    if promote is None:
        live_ic, n_obs = compute_live_ic(jpath, bars, genome.horizon, cfg)
        due = lab_due(jpath, cfg, day)
        ic_panic = (bool(evo.get("enabled")) and not evolved_on(jpath, cfg, day)
                    and live_ic is not None and n_obs >= evo.get("ic_min_obs", 60)
                    and live_ic < evo.get("ic_panic_threshold", -0.02))
        if force_evolve or due or ic_panic:
            trigger = "manual" if force_evolve else ("ic_panic" if ic_panic and not due else "scheduled")
            out["evolution"] = _search_and_maybe_promote(
                s, cfg, panel, live, jpath, trigger, live_ic, n_obs,
                _exclusions(cfg, sent_ready, panel), stocks)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="universe.json")
    ap.add_argument("--evolve", action="store_true")
    ap.add_argument("--no-trade", action="store_true")
    ap.add_argument("--skip-if-done", action="store_true",
                    help="exit early if this session already has an after-close run "
                         "(for scheduled/backup crons; GitHub cron is late and sometimes doubled)")
    ap.add_argument("--promote-genome", default="",
                    help="genome JSON to install as champion before the run (from the UI)")
    ap.add_argument("--backfill-sentiment", type=int, default=0, metavar="DAYS",
                    help="only build the sentiment store DAYS back, then exit")
    ap.add_argument("--check-intraday", action="store_true",
                    help="run only the cheap IC health check (+ Strategy Lab if it panics)")
    a = ap.parse_args()
    if a.backfill_sentiment:
        s, cfg = load_settings(), json.load(open(a.config))
        store = datafeed.backfill_sentiment_store(
            _sentiment_symbols(cfg, _universe(cfg)[2]), s, os.path.join(s.data_dir, "sentiment.csv"),
            cfg.get("sentiment_backend", "auto"), days=a.backfill_sentiment)
        print(json.dumps({"status": "ok", "sentiment_days": datafeed.sentiment_coverage_days(store)}))
    elif a.check_intraday:
        event = check_intraday(a.config)
        print(json.dumps({"status": "ok", "evolution": event}, default=str))
    else:
        promote = None
        if a.promote_genome.strip():
            d = json.loads(a.promote_genome)
            d["feature_groups"] = tuple(d.get("feature_groups") or ("momentum",))
            promote = Genome(**d)
        print(json.dumps({"status": "ok", **run(a.config, a.evolve, a.no_trade, promote,
                                                a.skip_if_done)}, default=str))


if __name__ == "__main__":
    main()
