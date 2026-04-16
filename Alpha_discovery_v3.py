"""
ALPHA DISCOVERY ENGINE v3 - WDO B3
VectorBT 0.28.5 | 9 Familias | 100k+ combos
CORRECOES v3:
- flush=True em todos os prints (log nao fica vazio)
- upon_opposite_entry='close' adicionado
- Features calculadas em pandas puro (sem .values desnecessario)
- MIN_TRADES reduzido para 100 (WDO e seletivo)
- Salva resultado parcial a cada familia
"""
import pandas as pd
import numpy as np
import vectorbt as vbt
import json, sys, os, time, warnings, itertools, math
from datetime import datetime
from scipy import stats
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

# ================================================================
# CONFIGURACOES
# ================================================================
CSV_PATH   = "/workspace/strategy_composer/wdo_clean.csv"
OUTPUT_DIR = "/workspace/param_opt_output/alpha_v3"
CAPITAL    = 50_000.0
MIN_TRADES = 100     # WDO e seletivo, 100 e suficiente para triagem
MAX_PF     = 3.0
MAX_SHARPE = 4.0
MAX_DD     = -30.0
COMM_PCT   = 0.0001  # ~R$5 comissao em preco medio 5500

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================================================================
# SECAO 1: DADOS
# ================================================================
def carregar():
    print("[DATA] Carregando dados...", flush=True)
    df = pd.read_csv(CSV_PATH, parse_dates=["datetime"], index_col="datetime")
    df.columns = [c.lower().strip() for c in df.columns]
    df = df[["open", "high", "low", "close", "volume"]].copy()
    df = df[df.index.dayofweek < 5]
    df = df[(df.index.hour >= 9) & (df.index.hour < 18)]
    df = df.dropna().sort_index()
    df = df[~df.index.duplicated(keep="last")]
    print(f"[DATA] OK {len(df):,} candles | "
          f"{df.index[0].date()} -> {df.index[-1].date()}", flush=True)
    return df


# ================================================================
# SECAO 2: FEATURES
# ================================================================
def calcular_features(df):
    print("[FEAT] Calculando features...", flush=True)
    close  = df["close"]
    high   = df["high"]
    low    = df["low"]
    open_  = df["open"]
    volume = df["volume"]

    f = pd.DataFrame(index=df.index)
    f["close"]  = close
    f["open"]   = open_
    f["high"]   = high
    f["low"]    = low
    f["open_next"] = open_.shift(-1)  # para entrada no proximo candle

    # EMAs
    for p in [5, 8, 10, 13, 20, 21, 34, 50, 100, 200]:
        f[f"ema_{p}"] = close.ewm(span=p, adjust=False).mean()

    # SMAs
    for p in [10, 20, 50, 200]:
        f[f"sma_{p}"] = close.rolling(p).mean()

    # RSI multiplos periodos
    for p in [7, 9, 14, 21]:
        delta = close.diff()
        gain  = delta.where(delta > 0, 0).rolling(p).mean()
        loss  = (-delta.where(delta < 0, 0)).rolling(p).mean()
        f[f"rsi_{p}"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    # MACD
    for fast, slow in [(12, 26), (8, 21), (5, 13)]:
        macd   = close.ewm(span=fast).mean() - close.ewm(span=slow).mean()
        signal = macd.ewm(span=9).mean()
        f[f"macd_{fast}_{slow}"]      = macd
        f[f"macd_{fast}_{slow}_hist"] = macd - signal

    # Bollinger Bands
    for p in [10, 20, 50]:
        sma = close.rolling(p).mean()
        std = close.rolling(p).std()
        for s in [15, 20, 25]:
            std_mult = s / 10
            upper = sma + std_mult * std
            lower = sma - std_mult * std
            key   = f"bb_{p}_{s}"
            f[f"{key}_pct"] = (close - lower) / (upper - lower + 1e-9)

    # Donchian
    for p in [10, 20, 50, 100]:
        f[f"don_high_{p}"] = high.rolling(p).max().shift(1)
        f[f"don_low_{p}"]  = low.rolling(p).min().shift(1)

    # ATR
    cp = close.shift(1)
    tr = pd.concat([high - low, (high - cp).abs(), (low - cp).abs()], axis=1).max(axis=1)
    for p in [7, 14, 20]:
        f[f"atr_{p}"] = tr.rolling(p).mean()

    # ROC
    for p in [3, 5, 10, 20]:
        f[f"roc_{p}"] = close.pct_change(p) * 100

    # Stochastic
    for p in [5, 9, 14]:
        lo_p = low.rolling(p).min()
        hi_p = high.rolling(p).max()
        stk  = (close - lo_p) / (hi_p - lo_p + 1e-9) * 100
        f[f"stoch_k_{p}"] = stk
        f[f"stoch_d_{p}"] = stk.rolling(3).mean()

    # CCI
    for p in [14, 20]:
        tp  = (high + low + close) / 3
        sma = tp.rolling(p).mean()
        mad = tp.rolling(p).apply(lambda x: np.abs(x - x.mean()).mean())
        f[f"cci_{p}"] = (tp - sma) / (0.015 * mad + 1e-9)

    # Volume zscore
    f["vol_z_20"] = (volume - volume.rolling(20).mean()) / (volume.rolling(20).std() + 1e-9)

    # Volatilidade relativa
    ret = close.pct_change()
    f["vol_5"]   = ret.rolling(5).std() * 100
    f["vol_20"]  = ret.rolling(20).std() * 100
    f["vol_ratio"] = f["vol_5"] / (f["vol_20"] + 1e-9)

    # Squeeze
    sma20   = close.rolling(20).mean()
    std20   = close.rolling(20).std()
    atr14   = f["atr_14"]
    bb_u    = sma20 + 2 * std20
    bb_l    = sma20 - 2 * std20
    kc_u    = sma20 + 1.5 * atr14
    kc_l    = sma20 - 1.5 * atr14
    f["squeeze"] = ((bb_u < kc_u) & (bb_l > kc_l)).astype(int)

    # Sessao
    f["session_am"] = ((df.index.hour >= 9) & (df.index.hour < 12)).astype(int)
    f["session_pm"] = ((df.index.hour >= 13) & (df.index.hour < 17)).astype(int)

    f = f.dropna()
    n_feat = len([c for c in f.columns if c not in ["open", "high", "low", "close", "open_next"]])
    print(f"[FEAT] OK {len(f):,} candles | {n_feat} indicadores", flush=True)
    return f


# ================================================================
# SECAO 3: GERADORES DE SINAIS
# ================================================================
def sinais_ema_cross(f, fast, slow, direction="long"):
    if f"ema_{fast}" not in f.columns or f"ema_{slow}" not in f.columns:
        return None, None
    ef = f[f"ema_{fast}"]
    es = f[f"ema_{slow}"]
    if direction == "long":
        ent = (ef > es) & (ef.shift(1) <= es.shift(1))
        ext = (ef < es) & (ef.shift(1) >= es.shift(1))
    else:
        ent = (ef < es) & (ef.shift(1) >= es.shift(1))
        ext = (ef > es) & (ef.shift(1) <= es.shift(1))
    return ent, ext


def sinais_rsi(f, period, oversold, overbought, exit_level=50, direction="long"):
    key = f"rsi_{period}"
    if key not in f.columns:
        return None, None
    rsi = f[key]
    if direction == "long":
        ent = (rsi < oversold) & (rsi.shift(1) >= oversold)
        ext = rsi > exit_level
    else:
        ent = (rsi > overbought) & (rsi.shift(1) <= overbought)
        ext = rsi < (100 - exit_level)
    return ent, ext


def sinais_bollinger(f, period, std_str, direction="long"):
    key = f"bb_{period}_{std_str}_pct"
    if key not in f.columns:
        return None, None
    pct = f[key]
    if direction == "long":
        ent = pct < 0.05
        ext = pct > 0.5
    else:
        ent = pct > 0.95
        ext = pct < 0.5
    return ent, ext


def sinais_macd(f, config, direction="long"):
    key = f"macd_{config}_hist"
    if key not in f.columns:
        return None, None
    hist = f[key]
    if direction == "long":
        ent = (hist > 0) & (hist.shift(1) <= 0)
        ext = (hist < 0) & (hist.shift(1) >= 0)
    else:
        ent = (hist < 0) & (hist.shift(1) >= 0)
        ext = (hist > 0) & (hist.shift(1) <= 0)
    return ent, ext


def sinais_donchian(f, period, direction="long"):
    hk = f"don_high_{period}"
    lk = f"don_low_{period}"
    if hk not in f.columns:
        return None, None
    if direction == "long":
        ent = f["close"] > f[hk]
        ext = f["close"] < f[lk]
    else:
        ent = f["close"] < f[lk]
        ext = f["close"] > f[hk]
    return ent, ext


def sinais_roc(f, period, threshold, direction="long"):
    key = f"roc_{period}"
    if key not in f.columns:
        return None, None
    roc = f[key]
    if direction == "long":
        ent = roc > threshold
        ext = roc < 0
    else:
        ent = roc < -threshold
        ext = roc > 0
    return ent, ext


def sinais_stoch(f, period, oversold, overbought, direction="long"):
    key = f"stoch_k_{period}"
    if key not in f.columns:
        return None, None
    k = f[key]
    if direction == "long":
        ent = (k < oversold) & (k.shift(1) >= oversold)
        ext = k > 50
    else:
        ent = (k > overbought) & (k.shift(1) <= overbought)
        ext = k < 50
    return ent, ext


def sinais_cci(f, period, threshold, direction="long"):
    key = f"cci_{period}"
    if key not in f.columns:
        return None, None
    cci = f[key]
    if direction == "long":
        ent = (cci < -threshold) & (cci.shift(1) >= -threshold)
        ext = cci > 0
    else:
        ent = (cci > threshold) & (cci.shift(1) <= threshold)
        ext = cci < 0
    return ent, ext


def sinais_volatility(f, vol_threshold, direction="long"):
    sq   = f["squeeze"]
    vr   = f["vol_ratio"]
    hist = f.get("macd_12_26_hist", pd.Series(0, index=f.index))
    saindo = (sq == 0) & (sq.shift(1) == 1)
    expand = vr > vol_threshold
    if direction == "long":
        ent = saindo & expand & (hist > 0)
        ext = saindo & expand & (hist < 0)
    else:
        ent = saindo & expand & (hist < 0)
        ext = saindo & expand & (hist > 0)
    return ent, ext


def gerar_sinais(familia, f, params):
    """Gera sinais e aplica filtro de sessao."""
    d       = params.get("direction", "long")
    session = params.get("session", "all")

    if session == "am":
        mask = f["session_am"].astype(bool)
    elif session == "pm":
        mask = f["session_pm"].astype(bool)
    else:
        mask = pd.Series(True, index=f.index)

    ent = ext = None
    if familia == "ema_crossover":
        ent, ext = sinais_ema_cross(f, params["fast"], params["slow"], d)
    elif familia == "rsi_reversion":
        ent, ext = sinais_rsi(f, params["period"], params["oversold"],
                              params["overbought"], params.get("exit_level", 50), d)
    elif familia == "bollinger":
        ent, ext = sinais_bollinger(f, params["period"], params["std_str"], d)
    elif familia == "macd_momentum":
        ent, ext = sinais_macd(f, params["config"], d)
    elif familia == "donchian":
        ent, ext = sinais_donchian(f, params["period"], d)
    elif familia == "roc_momentum":
        ent, ext = sinais_roc(f, params["period"], params["threshold"], d)
    elif familia == "stochastic":
        ent, ext = sinais_stoch(f, params["period"], params["oversold"],
                                params["overbought"], d)
    elif familia == "cci":
        ent, ext = sinais_cci(f, params["period"], params["threshold"], d)
    elif familia == "volatility":
        ent, ext = sinais_volatility(f, params["vol_threshold"], d)
    else:
        return None, None

    if ent is None:
        return None, None

    # Aplicar filtro de sessao nas entradas
    ent = ent & mask
    return ent, ext


# ================================================================
# SECAO 4: BACKTEST VETORIZADO
# ================================================================
def backtest_vbt(f, entries, exits, sl_pct, tp_pct, direction="longonly"):
    """
    VectorBT 0.28.5 - API correta.
    Entrada no open do proximo candle via open_next.
    """
    open_next = f["open_next"]

    try:
        pf = vbt.Portfolio.from_signals(
            open_next,
            entries,
            exits,
            sl_stop              = sl_pct,
            tp_stop              = tp_pct,
            fees                 = COMM_PCT,
            init_cash            = CAPITAL,
            direction            = direction,
            freq                 = "1min",
            upon_opposite_entry  = "close",
        )
        return pf
    except Exception as e:
        return None


# ================================================================
# SECAO 5: METRICAS
# ================================================================
def calcular_dsr(sharpe, n_trials, T, skew=0.0, kurt=3.0):
    if n_trials <= 1 or T < 30 or sharpe <= 0:
        return 0.0
    gamma    = 0.5772156649
    e_max    = ((1 - gamma) * stats.norm.ppf(1 - 1.0 / n_trials) +
                gamma * stats.norm.ppf(1 - 1.0 / (n_trials * math.e)))
    var_sr   = (1.0 / T) * (1 + 0.5 * sharpe**2 - skew * sharpe + (kurt - 3) / 4.0 * sharpe**2)
    if var_sr <= 0:
        return 0.0
    return round(float(stats.norm.cdf((sharpe - e_max) / np.sqrt(var_sr))), 4)


def extrair_metricas(pf, n_trials=1):
    if pf is None:
        return None
    try:
        trades = pf.trades.records_readable
        n      = len(trades)
        if n < MIN_TRADES:
            return None

        wins  = trades[trades["PnL"] > 0]
        loses = trades[trades["PnL"] <= 0]
        wr    = len(wins) / n * 100
        avg_w = float(wins["PnL"].mean())  if len(wins)  else 0
        avg_l = float(loses["PnL"].mean()) if len(loses) else -1
        gl    = float(loses["PnL"].sum())
        gw    = float(wins["PnL"].sum())
        pf_v  = abs(gw / gl) if gl != 0 else 9999
        if pf_v > MAX_PF:
            return None

        mdd = float(pf.max_drawdown()) * 100
        if mdd < MAX_DD:
            return None

        sh = float(pf.sharpe_ratio())
        if np.isnan(sh) or sh > MAX_SHARPE:
            return None

        sortino = float(pf.sortino_ratio())
        pnl     = float(pf.total_profit())

        pnl_arr  = trades["PnL"].values
        skew_v   = float(stats.skew(pnl_arr))
        kurt_v   = float(stats.kurtosis(pnl_arr) + 3)
        dsr      = calcular_dsr(sh, n_trials, n, skew_v, kurt_v)

        n_jan   = max(1, len(range(0, n - 50, 25)))
        jan_pos = sum(1 for s in range(0, n - 50, 25) if pnl_arr[s:s + 50].sum() > 0)
        pct_jan = jan_pos / n_jan * 100

        return {
            "total_trades":    n,
            "wins":            int(len(wins)),
            "losses":          int(len(loses)),
            "win_rate":        round(wr, 2),
            "profit_factor":   round(pf_v, 3),
            "sharpe_ratio":    round(sh, 3),
            "sortino_ratio":   round(sortino, 3) if not np.isnan(sortino) else 0,
            "dsr":             dsr,
            "expectancy_brl":  round((wr / 100 * avg_w) + ((1 - wr / 100) * avg_l), 2),
            "total_pnl_brl":   round(pnl, 2),
            "retorno_pct":     round(pnl / CAPITAL * 100, 2),
            "max_drawdown_pct": round(mdd, 2),
            "capital_final":   round(CAPITAL + pnl, 2),
            "pct_janelas_pos": round(pct_jan, 1),
        }
    except Exception:
        return None


def stress_test(pf):
    if pf is None:
        return {"aprovado": False, "score": "0/3"}
    try:
        pnls = pf.trades.records_readable["PnL"].values
        if len(pnls) < 10:
            return {"aprovado": False, "score": "0/3"}
        top5    = np.sort(pnls)[-5:]
        sem_top = pnls.sum() - top5.sum()
        slip2x  = pnls.sum() - 5.0 * len(pnls)
        com50   = pnls.sum() - 2.5 * len(pnls)
        ok1     = sem_top > 0
        ok2     = slip2x  > 0
        ok3     = com50   > 0
        n       = sum([ok1, ok2, ok3])
        return {"sem_top5_ok": ok1, "slip2x_ok": ok2, "com50_ok": ok3,
                "score": f"{n}/3", "aprovado": n >= 2}
    except Exception:
        return {"aprovado": False, "score": "0/3"}


def stage_gate(m, stress, cpcv_taxa=None):
    if not m:
        return False, {}
    checks = {
        "S1_trades":       m["total_trades"] >= MIN_TRADES,
        "S2_pf":           m["profit_factor"] > 1.1,
        "S3_sharpe":       m["sharpe_ratio"]  > 0.3,
        "S4_dd":           m["max_drawdown_pct"] > MAX_DD,
        "S5_dsr":          m["dsr"] > 0.60,
        "S6_consistencia": m["pct_janelas_pos"] >= 55,
        "S7_stress":       stress.get("aprovado", False),
    }
    if cpcv_taxa is not None:
        checks["S8_cpcv"] = cpcv_taxa >= 0.55
    aprovado = all(checks.values())
    return aprovado, {"criterios": checks, "n_ok": sum(checks.values()),
                      "total": len(checks)}


# ================================================================
# SECAO 6: GRIDS
# ================================================================
GRIDS = {
    "ema_crossover": {
        "fast":      [3, 5, 8, 10, 13, 20, 21, 34],
        "slow":      [20, 21, 34, 50, 100, 150, 200],
        "rr":        [1.2, 1.5, 1.8, 2.0, 2.5, 3.0],
        "atr_sl":    [0.3, 0.5, 0.7, 1.0, 1.5, 2.0],
        "session":   ["am", "pm", "all"],
        "direction": ["long", "short"],
    },
    "rsi_reversion": {
        "period":     [7, 9, 14, 21],
        "oversold":   [10, 15, 20, 25, 30, 35, 40],
        "overbought": [60, 65, 70, 75, 80, 85, 90],
        "exit_level": [45, 50, 55],
        "rr":         [1.2, 1.5, 2.0, 2.5, 3.0],
        "atr_sl":     [0.3, 0.5, 0.7, 1.0, 1.5],
        "direction":  ["long", "short"],
    },
    "stochastic": {
        "period":     [5, 9, 14, 21],
        "oversold":   [10, 15, 20, 25, 30],
        "overbought": [70, 75, 80, 85, 90],
        "rr":         [1.2, 1.5, 2.0, 2.5, 3.0],
        "atr_sl":     [0.3, 0.5, 0.7, 1.0, 1.5],
        "direction":  ["long", "short"],
    },
    "bollinger": {
        "period":    [10, 20, 50],
        "std_str":   ["15", "20", "25"],
        "session":   ["am", "pm", "all"],
        "rr":        [1.2, 1.5, 2.0, 2.5, 3.0],
        "atr_sl":    [0.3, 0.5, 0.7, 1.0, 1.5, 2.0],
        "direction": ["long", "short"],
    },
    "macd_momentum": {
        "config":    ["12_26", "8_21", "5_13"],
        "session":   ["am", "pm", "all"],
        "rr":        [1.2, 1.5, 2.0, 2.5, 3.0],
        "atr_sl":    [0.3, 0.5, 0.7, 1.0, 1.5, 2.0],
        "direction": ["long", "short"],
    },
    "donchian": {
        "period":    [10, 20, 50, 100],
        "session":   ["am", "pm", "all"],
        "rr":        [1.2, 1.5, 2.0, 2.5, 3.0],
        "atr_sl":    [0.3, 0.5, 0.7, 1.0, 1.5, 2.0],
        "direction": ["long", "short"],
    },
    "roc_momentum": {
        "period":    [3, 5, 10, 20],
        "threshold": [0.1, 0.2, 0.5, 1.0, 2.0],
        "rr":        [1.2, 1.5, 2.0, 2.5, 3.0],
        "atr_sl":    [0.3, 0.5, 0.7, 1.0, 1.5],
        "direction": ["long", "short"],
    },
    "cci": {
        "period":    [14, 20],
        "threshold": [75, 100, 150, 200],
        "rr":        [1.2, 1.5, 2.0, 2.5, 3.0],
        "atr_sl":    [0.3, 0.5, 0.7, 1.0, 1.5],
        "direction": ["long", "short"],
    },
    "volatility": {
        "vol_threshold": [1.0, 1.5, 2.0, 2.5],
        "rr":            [1.5, 2.0, 2.5, 3.0],
        "atr_sl":        [0.5, 0.7, 1.0, 1.5],
        "direction":     ["long", "short"],
    },
}


# ================================================================
# SECAO 7: GRID SEARCH
# ================================================================
def grid_search_familia(familia, f, grid, n_total, mini=False):
    keys   = list(grid.keys())
    combos = list(itertools.product(*[grid[k] for k in keys]))

    if mini:
        combos = combos[:5]

    print(f"\n[{familia.upper()}] {len(combos):,} combos...", flush=True)
    t0       = time.time()
    validos  = []
    n_ok     = 0

    # Calcular ATR medio para sl/tp
    atr14     = f["atr_14"]
    close     = f["close"]
    atr_pct   = float((atr14 / close).mean())

    for combo in combos:
        params = dict(zip(keys, combo))
        try:
            ent, ext = gerar_sinais(familia, f, params)
            if ent is None or ent.sum() < 10:
                continue
            sl_pct    = atr_pct * params.get("atr_sl", 1.0)
            tp_pct    = sl_pct  * params.get("rr", 2.0)
            direction = "longonly" if params.get("direction", "long") == "long" else "shortonly"
            pf = backtest_vbt(f, ent, ext, sl_pct, tp_pct, direction)
            m  = extrair_metricas(pf, n_total)
            if not m:
                continue
            n_ok += 1
            pf_s  = min(m["profit_factor"], MAX_PF) / MAX_PF
            dsr_s = m["dsr"]
            exp_s = max(0, min(m["expectancy_brl"], 500)) / 500
            jan_s = m["pct_janelas_pos"] / 100
            tr_s  = min(m["total_trades"], 2000) / 2000
            score = pf_s * 0.25 + dsr_s * 0.25 + exp_s * 0.25 + jan_s * 0.15 + tr_s * 0.10
            validos.append({
                "familia": familia,
                "params":  params,
                "score":   round(score, 6),
                **m,
            })
        except Exception:
            continue

    elapsed = time.time() - t0
    validos.sort(key=lambda x: -x["score"])
    print(f"  {n_ok:,} validos de {len(combos):,} | "
          f"{elapsed:.1f}s | {len(combos)/max(elapsed,0.1):.0f} combos/s", flush=True)

    if validos:
        r = validos[0]
        print(f"  Melhor: PF={r['profit_factor']:.3f} | "
              f"DSR={r['dsr']:.3f} | WR={r['win_rate']:.1f}% | "
              f"Trades={r['total_trades']} | Score={r['score']:.4f}", flush=True)
        # Salvar parcial
        path = f"{OUTPUT_DIR}/{familia}_top10.json"
        with open(path, "w") as fp:
            json.dump(validos[:10], fp, indent=2, default=str)

    return validos


# ================================================================
# SECAO 8: VALIDACAO CIENTIFICA
# ================================================================
def validar_cpcv(df, familia, params, f_full):
    try:
        from skfolio.model_selection import CombinatorialPurgedCV
    except ImportError:
        return 0.0

    X  = np.arange(len(df)).reshape(-1, 1)
    cv = CombinatorialPurgedCV(n_folds=6, n_test_folds=2,
                               purged_size=30, embargo_size=10)
    resultados = []
    atr_pct_m  = float((f_full["atr_14"] / f_full["close"]).mean())

    for train_idx, test_paths in cv.split(X):
        for test_idx in test_paths:
            df_te = df.iloc[test_idx]
            if len(df_te) < 500:
                continue
            try:
                f_te = calcular_features(df_te)
                e, x = gerar_sinais(familia, f_te, params)
                if e is None or e.sum() < 5:
                    continue
                sl = atr_pct_m * params.get("atr_sl", 1.0)
                tp = sl * params.get("rr", 2.0)
                d  = "longonly" if params.get("direction", "long") == "long" else "shortonly"
                pf = backtest_vbt(f_te, e, x, sl, tp, d)
                m  = extrair_metricas(pf)
                if m:
                    resultados.append(m["total_pnl_brl"] > 0)
            except Exception:
                pass

    if not resultados:
        return 0.0
    taxa = sum(resultados) / len(resultados)
    print(f"  CPCV: {sum(resultados)}/{len(resultados)} lucrativos ({taxa*100:.0f}%)", flush=True)
    return taxa


def monte_carlo_block(pf, n_sim=500):
    try:
        from arch.bootstrap import CircularBlockBootstrap
    except ImportError:
        return {}
    if pf is None:
        return {}
    try:
        pnls = pf.trades.records_readable["PnL"].values
        if len(pnls) < 20:
            return {}
        bs   = CircularBlockBootstrap(max(5, int(np.sqrt(len(pnls)))), pnls, seed=42)
        rets = []
        for data, _ in bs.bootstrap(n_sim):
            sim = data[0]
            eq  = np.insert(CAPITAL + np.cumsum(sim), 0, CAPITAL)
            rets.append((eq[-1] - CAPITAL) / CAPITAL * 100)
        rf = np.array(rets)
        return {
            "prob_lucro":  round(float((rf > 0).mean() * 100), 1),
            "ret_mediana": round(float(np.median(rf)), 2),
        }
    except Exception:
        return {}


# ================================================================
# SECAO 9: MAIN
# ================================================================
def main():
    MINI = "--mini" in sys.argv

    # Contar combos
    total_combos = sum(
        math.prod(len(v) for v in g.values())
        for g in GRIDS.values()
    )

    print("=" * 68, flush=True)
    print("  ALPHA DISCOVERY ENGINE v3 - VECTORBT 0.28.5", flush=True)
    print(f"  {len(GRIDS)} familias | {total_combos:,} combos | WDO B3", flush=True)
    print("=" * 68, flush=True)

    df    = carregar()
    split = int(len(df) * 0.70)
    df_ins = df.iloc[:split]
    df_oos = df.iloc[split:]

    print(f"  IS : {len(df_ins):,} | {df_ins.index[0].date()} -> {df_ins.index[-1].date()}", flush=True)
    print(f"  OOS: {len(df_oos):,} | {df_oos.index[0].date()} -> {df_oos.index[-1].date()}", flush=True)

    f_ins = calcular_features(df_ins)

    todos     = []
    aprovados = []

    for familia, grid in GRIDS.items():
        n_combos = math.prod(len(v) for v in grid.values())
        resultados = grid_search_familia(
            familia, f_ins, grid, total_combos, mini=MINI
        )
        todos.extend(resultados[:10])
        if not resultados:
            continue

        melhor = resultados[0]
        params = melhor["params"]

        # Stress test
        atr_pct = float((f_ins["atr_14"] / f_ins["close"]).mean())
        sl  = atr_pct * params.get("atr_sl", 1.0)
        tp  = sl * params.get("rr", 2.0)
        d   = "longonly" if params.get("direction", "long") == "long" else "shortonly"
        ent, ext = gerar_sinais(familia, f_ins, params)
        pf_is    = backtest_vbt(f_ins, ent, ext, sl, tp, d) if ent is not None else None
        stress   = stress_test(pf_is)
        aprovado_is, gate_is = stage_gate(melhor, stress)
        status = "[OK] IS OK" if aprovado_is else f"[X] {gate_is.get('n_ok',0)}/{gate_is.get('total',7)}"
        print(f"  Stage-gate: {status}", flush=True)

        if aprovado_is:
            aprovados.append((familia, params, melhor, pf_is))

    # === VALIDACAO FINAL ===
    print(f"\n{'='*68}", flush=True)
    print(f"  VALIDACAO: {len(aprovados)} aprovado(s) no IS", flush=True)

    resultados_finais = []
    for familia, params, melhor, pf_is in aprovados:
        print(f"\n  [{familia}] Validando...", flush=True)

        # OOS
        f_oos = calcular_features(df_oos)
        atr_oos = float((f_oos["atr_14"] / f_oos["close"]).mean())
        sl_o = atr_oos * params.get("atr_sl", 1.0)
        tp_o = sl_o * params.get("rr", 2.0)
        d    = "longonly" if params.get("direction", "long") == "long" else "shortonly"
        e_o, x_o = gerar_sinais(familia, f_oos, params)
        pf_oos   = backtest_vbt(f_oos, e_o, x_o, sl_o, tp_o, d) if e_o is not None else None
        m_oos    = extrair_metricas(pf_oos)

        # CPCV
        f_full   = calcular_features(df)
        cpcv_taxa = validar_cpcv(df_ins, familia, params, f_full)

        # Monte Carlo
        mc = monte_carlo_block(pf_is)

        # Stage-gate final
        stress = stress_test(pf_is)
        aprovado_final, gate_final = stage_gate(m_oos or melhor, stress, cpcv_taxa)

        is_pf  = melhor["profit_factor"]
        oos_pf = m_oos["profit_factor"] if m_oos else 0
        deg    = (is_pf - oos_pf) / is_pf * 100 if is_pf > 0 and oos_pf > 0 else 0

        print(f"  IS PF={is_pf:.3f} OOS PF={oos_pf:.3f} "
              f"Deg={deg:.1f}% CPCV={cpcv_taxa*100:.0f}% "
              f"MC={mc.get('prob_lucro','?')}% "
              f"{'[OK]' if aprovado_final else '[X]'}", flush=True)

        resultado = {
            "id":           f"{familia}_{int(time.time())}",
            "familia":      familia,
            "params":       params,
            "metricas_is":  melhor,
            "metricas_oos": m_oos,
            "cpcv_taxa":    cpcv_taxa,
            "monte_carlo":  mc,
            "stress":       stress,
            "stage_gate":   gate_final,
            "aprovado":     aprovado_final,
            "gerado_em":    datetime.now().isoformat(),
        }
        resultados_finais.append(resultado)

        path = f"{OUTPUT_DIR}/{familia}_final.json"
        with open(path, "w") as fp:
            json.dump(resultado, fp, indent=2, default=str)

    # Leaderboard
    print(f"\n{'='*68}", flush=True)
    print(f"  LEADERBOARD FINAL", flush=True)
    print(f"  {'FAMILIA':22} {'PF_IS':>6} {'PF_OOS':>7} {'DSR':>6} {'STATUS':>12}", flush=True)
    print(f"  {'-'*58}", flush=True)
    for r in sorted(resultados_finais, key=lambda x: -(x["metricas_is"] or {}).get("profit_factor", 0)):
        m  = r["metricas_is"] or {}
        mo = r["metricas_oos"] or {}
        print(f"  {r['familia']:22} "
              f"{m.get('profit_factor',0):>6.3f} "
              f"{mo.get('profit_factor',0):>7.3f} "
              f"{m.get('dsr',0):>6.3f} "
              f"{'[OK] APROVADO' if r['aprovado'] else '[X] REPROVADO':>12}", flush=True)

    n_apr = sum(1 for r in resultados_finais if r["aprovado"])
    lb = {
        "gerado_em":       datetime.now().isoformat(),
        "total_combos":    total_combos,
        "aprovados_final": n_apr,
        "leaderboard":     resultados_finais,
    }
    with open(f"{OUTPUT_DIR}/leaderboard.json", "w") as fp:
        json.dump(lb, fp, indent=2, default=str)

    print(f"\n  {n_apr} estrategia(s) aprovada(s)!", flush=True)
    print(f"  Resultados em: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()