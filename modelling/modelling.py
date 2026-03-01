import requests
import numpy as np
import time
from datetime import datetime, timezone, timedelta

# ─────────────────────────────────────────────────────────────────────────────
URL      = "http://ec2-52-19-74-159.eu-west-1.compute.amazonaws.com"
USERNAME = ""
PASSWORD = ""
RAPIDAPI_KEY = ""

SETTLE    = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
SAT_START = datetime(2026, 2, 28, 12, 0, tzinfo=timezone.utc)
HEADERS   = {"Content-Type": "application/json; charset=utf-8"}

TARGETS = {
    "TIDE_SPOT": -100,
    "WX_SUM":    -100,
    "LON_ETF":   -100,
    "LON_FLY":   -100,
    "WX_SPOT":      0,
    "TIDE_SWING":   0,
    "LHR_COUNT":    0,
    "LHR_INDEX":    0,
}
FROZEN = {"TIDE_SWING", "LHR_COUNT", "LHR_INDEX"}

# ─────────────────────────────────────────────────────────────────────────────
# PREDATORY TRAP ORDERS
# Logic: 
# ─────────────────────────────────────────────────────────────────────────────
TRAP_ORDERS = [
    # ── TIDE_SPOT: est=2288, mkt=2748 ────────────────────────────────────────
    # BUY layers: catch bots dumping cheap (profit = est - trap_price)
    ("TIDE_SPOT", "BUY",  1923,  100),  # 70% mkt — slightly wrong bot  profit +36,500
    ("TIDE_SPOT", "BUY",  1374,  100),  # 50% mkt — broken estimate     profit +91,400
    ("TIDE_SPOT", "BUY",   824,  100),  # 30% mkt — very broken         profit +146,400
    # SELL layers: catch bots buying expensive (profit = trap_price - est)
    ("TIDE_SPOT", "SELL", 4122,  100),  # 1.5x mkt                      profit +183,400
    ("TIDE_SPOT", "SELL", 5496,  100),  # 2x mkt                        profit +320,800
    ("TIDE_SPOT", "SELL", 8244,  100),  # 3x mkt                        profit +595,600
    ("TIDE_SPOT", "SELL",13740,  100),  # 5x mkt                        profit +1,145,200

    # ── WX_SUM: est=3210, mkt=3640 ───────────────────────────────────────────
    ("WX_SUM",    "BUY",  2548,  100),  # 70% mkt                       profit +66,200
    ("WX_SUM",    "BUY",  1820,  100),  # 50% mkt                       profit +139,000
    ("WX_SUM",    "BUY",  1092,  100),  # 30% mkt                       profit +211,800
    ("WX_SUM",    "SELL", 5460,  100),  # 1.5x mkt                      profit +224,000
    ("WX_SUM",    "SELL", 7280,  100),  # 2x mkt                        profit +407,000
    ("WX_SUM",    "SELL",10920,  100),  # 3x mkt                        profit +771,000
    ("WX_SUM",    "SELL",18200,  100),  # 5x mkt                        profit +1,499,000

    # ── LON_ETF: est=7714, mkt=8687 ──────────────────────────────────────────
    # Biggest product — biggest prize if trapped
    ("LON_ETF",   "BUY",  6080,  100),  # 70% mkt                       profit +163,400
    ("LON_ETF",   "BUY",  4343,  100),  # 50% mkt                       profit +337,100
    ("LON_ETF",   "BUY",  2606,  100),  # 30% mkt                       profit +510,800
    ("LON_ETF",   "SELL",13030,  100),  # 1.5x mkt                      profit +531,600
    ("LON_ETF",   "SELL",17374,  100),  # 2x mkt                        profit +966,000
    ("LON_ETF",   "SELL",26061,  100),  # 3x mkt                        profit +1,834,700
    ("LON_ETF",   "SELL",43435,  100),  # 5x mkt                        profit +3,572,100

    # ── LON_FLY: est=1459, mkt=2751 ──────────────────────────────────────────
    ("LON_FLY",   "BUY",  1925,  100),  # 70% mkt                       profit -46,600 SKIP
    ("LON_FLY",   "BUY",  1375,  100),  # 50% mkt                       profit +8,400
    ("LON_FLY",   "BUY",   825,  100),  # 30% mkt                       profit +63,400
    ("LON_FLY",   "SELL", 4126,  100),  # 1.5x mkt                      profit +266,700
    ("LON_FLY",   "SELL", 5502,  100),  # 2x mkt                        profit +404,300
    ("LON_FLY",   "SELL", 8253,  100),  # 3x mkt                        profit +679,400
    ("LON_FLY",   "SELL",13755,  100),  # 5x mkt                        profit +1,229,600

    # ── WX_SPOT: est=4428, mkt=4408 ──────────────────────────────────────────
    ("WX_SPOT",   "BUY",  3085,  100),  # 70% mkt
    ("WX_SPOT",   "BUY",  2204,  100),  # 50% mkt
    ("WX_SPOT",   "SELL", 6612,  100),  # 1.5x mkt
    ("WX_SPOT",   "SELL", 8816,  100),  # 2x mkt
    ("WX_SPOT",   "SELL",13224,  100),  # 3x mkt

    # ── TIDE_SWING: est=532, mkt=491 ─────────────────────────────────────────
    ("TIDE_SWING","BUY",   343,  100),  # 70% mkt
    ("TIDE_SWING","BUY",   245,  100),  # 50% mkt
    ("TIDE_SWING","SELL",  736,  100),  # 1.5x mkt
    ("TIDE_SWING","SELL",  982,  100),  # 2x mkt
    ("TIDE_SWING","SELL", 2455,  100),  # 5x mkt

    # ── LHR_COUNT: est=998, mkt=1287 ─────────────────────────────────────────
    ("LHR_COUNT", "BUY",   900,  100),  # 70% mkt
    ("LHR_COUNT", "BUY",   643,  100),  # 50% mkt
    ("LHR_COUNT", "SELL", 1930,  100),  # 1.5x mkt
    ("LHR_COUNT", "SELL", 2574,  100),  # 2x mkt
    ("LHR_COUNT", "SELL", 6435,  100),  # 5x mkt

    # ── LHR_INDEX: est=15, mkt=88 ────────────────────────────────────────────
    ("LHR_INDEX", "BUY",    61,  100),  # 70% mkt
    ("LHR_INDEX", "BUY",    44,  100),  # 50% mkt
    ("LHR_INDEX", "SELL",  132,  100),  # 1.5x mkt
    ("LHR_INDEX", "SELL",  176,  100),  # 2x mkt
    ("LHR_INDEX", "SELL",  440,  100),  # 5x mkt
]

REFRESH_INTERVAL  = 900
TRAP_REFRESH      = 600
STATUS_INTERVAL   = 30
COOLDOWN          = 0.8

# ─────────────────────────────────────────────────────────────────────────────
token          = None
estimates      = {}
last_refresh   = 0
last_trap_time = 0
last_status    = 0
order_count    = 0
trap_ids       = []

# ─────────────────────────────────────────────────────────────────────────────
def authenticate():
    global token
    r = requests.post(f"{URL}/api/user/authenticate", headers=HEADERS,
                      json={"username": USERNAME, "password": PASSWORD}, timeout=10)
    token = r.headers["Authorization"]
    print(f"[AUTH] OK")

def ah():
    return {**HEADERS, "Authorization": token}

def get_positions():
    r = requests.get(f"{URL}/api/position/current-user", headers=ah(), timeout=10)
    return {p["product"]: p["netPosition"] for p in r.json()}

def get_pnl():
    r = requests.get(f"{URL}/api/profit/current-user", headers=ah(), timeout=10)
    return r.json()

def get_open_orders():
    r = requests.get(f"{URL}/api/order/current-user", headers=ah(), timeout=10)
    return r.json()

def get_orderbook(symbol):
    r = requests.get(f"{URL}/api/product/{symbol}/order-book/current-user",
                     headers=ah(), timeout=10)
    d = r.json()
    return (sorted(d.get("buy",  []), key=lambda x: -x["price"]),
            sorted(d.get("sell", []), key=lambda x:  x["price"]))

def send_order(product, price, volume, side):
    global order_count
    r = requests.post(f"{URL}/api/order",
                      json={"product": product, "price": int(price),
                            "volume": int(volume), "side": side},
                      headers=ah(), timeout=10)
    order_count += 1
    return r

def cancel_order(oid):
    try:
        requests.delete(f"{URL}/api/order/{oid}", headers=ah(), timeout=10)
    except:
        pass

def cancel_all():
    try:
        orders = get_open_orders()
        for o in orders:
            cancel_order(o['id'])
            time.sleep(0.2)
        if orders:
            print(f"[CANCEL] Cancelled {len(orders)} existing orders")
    except Exception as e:
        print(f"[CANCEL ERR] {e}")

# ─────────────────────────────────────────────────────────────────────────────
# TRAP PLACEMENT
# ─────────────────────────────────────────────────────────────────────────────
def place_traps():
    global trap_ids, last_trap_time
    print("\n[TRAPS] Refreshing predatory orders...")

    # Cancel old traps
    cancelled = 0
    for oid in trap_ids:
        cancel_order(oid)
        cancelled += 1
        time.sleep(0.15)
    trap_ids = []
    if cancelled:
        print(f"  Cancelled {cancelled} old traps")

    # Place new traps
    placed = 0
    fails  = 0
    for product, side, price, volume in TRAP_ORDERS:
        try:
            r = send_order(product, price, volume, side)
            if r.status_code in [200, 201]:
                resp = r.json()
                if isinstance(resp, dict) and 'id' in resp:
                    trap_ids.append(resp['id'])
                placed += 1
                print(f"  ✓ TRAP {side:<4} {volume:>3} {product:<14} @ {price:>8,}")
            else:
                fails += 1
                print(f"  ✗ TRAP {side:<4} {product:<14} @ {price:>8,}  "
                      f"HTTP {r.status_code}: {r.text[:60]}")
            time.sleep(COOLDOWN)
        except Exception as e:
            fails += 1
            print(f"  ✗ TRAP {side:<4} {product} @ {price}: {e}")

    print(f"[TRAPS] Done — {placed} placed, {fails} failed, "
          f"{len(trap_ids)} IDs tracked\n")
    last_trap_time = time.time()

# ─────────────────────────────────────────────────────────────────────────────
# ESTIMATES
# ─────────────────────────────────────────────────────────────────────────────
def fetch_estimates():
    global estimates, last_refresh
    print("\n[REFRESH] Fetching live data...")
    now = datetime.now(timezone.utc)
    est = {}

    # TIDAL
    try:
        r = requests.get(
            'https://environment.data.gov.uk/flood-monitoring/id/measures/'
            '0006-level-tidal_level-i-15_min-mAOD/readings?_sorted&_limit=200',
            timeout=15)
        items = r.json()['items']
        readings = sorted(
            [(datetime.fromisoformat(x['dateTime'].replace('Z','+00:00')),
              float(x['value'])) for x in items], key=lambda x: x[0])
        t0=readings[0][0].timestamp()
        tr=np.array([(rd[0].timestamp()-t0) for rd in readings])
        y=np.array([rd[1] for rd in readings])
        pi2=2*np.pi
        wM2=pi2/(12.4206*3600); wS2=pi2/(12.0*3600)
        wN2=pi2/(12.6583*3600); wM4=pi2/(6.2103*3600)
        X=np.column_stack([np.cos(wM2*tr),np.sin(wM2*tr),
                           np.cos(wS2*tr),np.sin(wS2*tr),
                           np.cos(wN2*tr),np.sin(wN2*tr),
                           np.cos(wM4*tr),np.sin(wM4*tr),np.ones_like(tr)])
        c,_,_,_=np.linalg.lstsq(X,y,rcond=None)
        def pred(ta):
            Xp=np.column_stack([np.cos(wM2*ta),np.sin(wM2*ta),
                                np.cos(wS2*ta),np.sin(wS2*ta),
                                np.cos(wN2*ta),np.sin(wN2*ta),
                                np.cos(wM4*ta),np.sin(wM4*ta),np.ones_like(ta)])
            return Xp@c
        ts=SETTLE.timestamp()-t0
        est['TIDE_SPOT']=abs(float(pred(np.array([ts]))[0]))*1000
        window=sorted([(dt,v) for dt,v in readings if dt>=SAT_START],key=lambda x:x[0])
        swing=0.0
        for i in range(1,len(window)):
            d=abs(window[i][1]-window[i-1][1]); swing+=max(0,d-0.25)+max(0,0.20-d)
        lh=window[-1][1] if window else 0.0; cur=window[-1][0] if window else now
        while cur<SETTLE:
            cur+=timedelta(minutes=15)
            h=float(pred(np.array([cur.timestamp()-t0]))[0])
            d=abs(h-lh); swing+=max(0,d-0.25)+max(0,0.20-d); lh=h
        est['TIDE_SWING']=swing*100
        print(f"  TIDE_SPOT={est['TIDE_SPOT']:.0f}  TIDE_SWING={est['TIDE_SWING']:.0f}")
    except Exception as e:
        print(f"  [TIDE ERR] {e}")
        est['TIDE_SPOT'] =estimates.get('TIDE_SPOT',2288)
        est['TIDE_SWING']=estimates.get('TIDE_SWING',532)

    # WEATHER
    try:
        r=requests.get('https://api.open-meteo.com/v1/forecast'
            '?latitude=51.5074&longitude=-0.1278'
            '&hourly=temperature_2m,relative_humidity_2m'
            '&temperature_unit=fahrenheit&timezone=UTC&forecast_days=3',timeout=15)
        d=r.json()['hourly']
        wt=[datetime.fromisoformat(t).replace(tzinfo=timezone.utc) for t in d['time']]
        wT=d['temperature_2m']; wH=d['relative_humidity_2m']
        ws=0.0; wxs=None
        for t,T,H in zip(wt,wT,wH):
            if SAT_START<=t<SETTLE: ws+=round(T)*H/100*4
            if t==SETTLE: wxs=round(T)*H
        est['WX_SUM']=ws; est['WX_SPOT']=wxs or estimates.get('WX_SPOT',4428)
        print(f"  WX_SUM={est['WX_SUM']:.0f}  WX_SPOT={est['WX_SPOT']:.0f}")
    except Exception as e:
        print(f"  [WX ERR] {e}")
        est['WX_SUM']=estimates.get('WX_SUM',3210)
        est['WX_SPOT']=estimates.get('WX_SPOT',4428)

    # FLIGHTS
    try:
        hdrs={'x-rapidapi-host':'aerodatabox.p.rapidapi.com','x-rapidapi-key':RAPIDAPI_KEY}
        r3=requests.get(
            f'https://aerodatabox.p.rapidapi.com/flights/airports/iata/LHR'
            f'/2026-02-28T12:00/{now.strftime("%Y-%m-%dT%H:%M")}'
            f'?withLeg=false&direction=Both&withCancelled=false'
            f'&withCodeshared=false&withCargo=false&withPrivate=false',
            headers=hdrs,timeout=20)
        total=(len(r3.json().get('arrivals',[]))+
               len(r3.json().get('departures',[]))) if r3.ok else estimates.get('_lhr_so_far',697)
        TOD={6:19,7:47,8:47,9:54,10:54,11:54,12:54,13:50,14:50,15:50,
             16:50,17:50,18:49,19:49,20:49,21:49,22:28,23:5,
             0:5,1:5,2:5,3:5,4:5,5:5}
        proj=0.0; tw=SAT_START
        while tw<SETTLE:
            if tw>now: proj+=TOD.get(tw.hour,30)
            tw+=timedelta(hours=1)
        est['LHR_COUNT']=total+proj; est['_lhr_so_far']=total
        est['LHR_INDEX']=estimates.get('LHR_INDEX',15)
        print(f"  LHR_COUNT={est['LHR_COUNT']:.0f} (so_far={total})")
    except Exception as e:
        print(f"  [LHR ERR] {e}")
        est['LHR_COUNT']=estimates.get('LHR_COUNT',998)
        est['LHR_INDEX']=estimates.get('LHR_INDEX',15)

    est['LON_ETF']=est['TIDE_SPOT']+est['WX_SPOT']+est['LHR_COUNT']
    def fly(e):
        return (2*max(0,6200-e)+max(0,e-6200)-2*max(0,e-6600)+3*max(0,e-7000))
    est['LON_FLY']=fly(est['LON_ETF'])

    MKT={'TIDE_SPOT':2748,'WX_SUM':3640,'LON_ETF':8687,'LON_FLY':2751}
    print(f"\n  {'Product':<14}{'Est':>8}{'Mkt':>8}{'Edge':>8}  {'Action'}")
    for p,m in MKT.items():
        e=est.get(p,0)
        print(f"  {p:<14}{e:>8.0f}{m:>8}{m-e:>+8.0f}  SELL -100")

    estimates=est
    last_refresh=time.time()

# ─────────────────────────────────────────────────────────────────────────────
# DIRECTIONAL TRADING
# ─────────────────────────────────────────────────────────────────────────────
def trade_to_target(product, current, target):
    gap  = target - current
    if gap == 0: return False
    side = "SELL" if gap < 0 else "BUY"
    # remaining tracks exactly how many units we still need — never exceed this
    remaining = abs(gap)

    try:
        buys, sells = get_orderbook(product)
        levels = buys if side == "SELL" else sells
        if not levels:
            print(f"  [{product}] No {'bids' if side=='SELL' else 'asks'} available")
            return False

        any_filled = False
        for level in levels:
            if remaining <= 0:
                break
            # KEY FIX: cap fv to remaining gap so we never breach ±100 limit
            fv = min(remaining, int(level["volume"]))
            if fv <= 0:
                continue
            r = send_order(product, level["price"], fv, side)
            if r.status_code in [200, 201]:
                print(f"  ✓ {side} {fv:>3} {product:<14} @ {level['price']:>8,}  "
                      f"gap remaining: {remaining} → {remaining - fv}")
                remaining -= fv
                any_filled = True
                time.sleep(COOLDOWN)
            else:
                print(f"  ✗ {side} {fv} {product} @ {level['price']} "
                      f"HTTP {r.status_code}: {r.text[:100]}")
                break

        return any_filled
    except Exception as e:
        print(f"  [{product}] Trade error: {e}")
        return False

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    global last_status

    print("="*70)
    print("IMCity AGGRESSIVE Bot v3  —  PREDATORY TRAPS + FULL SIZE DIRECTIONAL")
    print("Signals: SELL TIDE_SPOT/WX_SUM/LON_ETF/LON_FLY → -100")
    print(f"Settlement: {SETTLE}  |  Trap layers: {len(TRAP_ORDERS)}")
    print("="*70)

    authenticate()
    time.sleep(0.5)
    cancel_all()
    time.sleep(0.5)
    fetch_estimates()
    place_traps()

    PRIORITY=["LON_FLY","LON_ETF","TIDE_SPOT","WX_SUM"]
    print("[BOT] Live. Ctrl+C to stop.\n")

    while True:
        now=datetime.now(timezone.utc)
        tl=(SETTLE-now).total_seconds()
        if now>=SETTLE or tl<120: print("[BOT] Done."); break

        # Refresh estimates
        if time.time()-last_refresh>REFRESH_INTERVAL:
            try: authenticate(); fetch_estimates()
            except Exception as e: print(f"[REFRESH ERR] {e}")

        # Refresh traps
        if time.time()-last_trap_time>TRAP_REFRESH:
            try: place_traps()
            except Exception as e: print(f"[TRAP ERR] {e}")

        # Positions
        try: positions=get_positions()
        except:
            try: authenticate(); positions=get_positions()
            except: time.sleep(5); continue

        # Status
        if time.time()-last_status>STATUS_INTERVAL:
            last_status=time.time()
            try: pnl=get_pnl()
            except: pnl="N/A"
            print(f"\n[{now.strftime('%H:%M:%S')}] PnL={pnl}  "
                  f"Orders={order_count}  TimeLeft={tl/3600:.2f}h")
            for p in PRIORITY:
                cur=positions.get(p,0); tgt=TARGETS[p]
                done="✓" if cur==tgt else f"gap={tgt-cur:+d}"
                print(f"  {p:<14} {cur:>+5} → {tgt:>+5}  {done}")
            if 6*3600<=tl<=6.5*3600:
                print(f"\n  ⚠️  06:00 CHECK: LHR={estimates.get('LHR_COUNT',0):.0f} "
                      f"(market=1287) — unwind if LHR>>1287!")

        # Trade
        for product in PRIORITY:
            cur=positions.get(product,0); tgt=TARGETS.get(product,0)
            if tgt==0 or cur==tgt or product in FROZEN: continue
            if trade_to_target(product,cur,tgt):
                time.sleep(COOLDOWN); break

        time.sleep(0.8)

    # Final
    print("\n"+"="*70+"  FINAL")
    try:
        for p,v in get_positions().items(): print(f"  {p}: {v:+d}")
        print(f"PnL: {get_pnl()}")
    except: pass
    print(f"Orders sent: {order_count}")

if __name__=="__main__":
    main()