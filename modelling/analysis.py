
import requests
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime, timezone, timedelta
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'figure.facecolor':'#0d1117','axes.facecolor':'#161b22',
    'axes.edgecolor':'#30363d','axes.labelcolor':'#c9d1d9',
    'axes.titlecolor':'#e6edf3','xtick.color':'#8b949e',
    'ytick.color':'#8b949e','text.color':'#e6edf3',
    'grid.color':'#21262d','grid.linewidth':0.8,
    'font.family':'monospace','legend.facecolor':'#21262d',
})
BLUE='#58a6ff'; GREEN='#3fb950'; RED='#f85149'
ORANGE='#d29922'; PURPLE='#bc8cff'; DIM='#8b949e'; TEAL='#39d353'

SETTLE    = datetime(2026,3,1,12,0,tzinfo=timezone.utc)
SAT_START = datetime(2026,2,28,12,0,tzinfo=timezone.utc)
NOW       = datetime.now(timezone.utc)
RAPIDAPI_KEY = "89bb677ec2msh57c91a95010511fp1fc22ejsn2b8f013a04ec"

print("="*70)
print("IMCity Refined Analysis v3 — AGGRESSIVE MODE (dead last, go big)")
print(f"Now: {NOW.strftime('%Y-%m-%d %H:%M UTC')}  |  "
      f"Settlement in {(SETTLE-NOW).total_seconds()/3600:.1f}h")
print("="*70)

# 1. TIDAL — Multi-harmonic fit with Thames geography
print("\n[1/3] Fetching tidal data + multi-harmonic fit...")
r = requests.get(
    'https://environment.data.gov.uk/flood-monitoring/id/measures/'
    '0006-level-tidal_level-i-15_min-mAOD/readings?_sorted&_limit=200',
    timeout=15)
items = r.json()['items']
readings = sorted(
    [(datetime.fromisoformat(x['dateTime'].replace('Z','+00:00')),
      float(x['value'])) for x in items],
    key=lambda x: x[0])

t0    = readings[0][0].timestamp()
tr    = np.array([(rd[0].timestamp()-t0) for rd in readings])
y_obs = np.array([rd[1] for rd in readings])

# ── THAMES TIDAL HARMONICS ────────────────────────────────────────────────────

pi2 = 2*np.pi
w_M2 = pi2/(12.4206*3600)
w_S2 = pi2/(12.0000*3600)
w_N2 = pi2/(12.6583*3600)
w_M4 = pi2/( 6.2103*3600)

X = np.column_stack([
    np.cos(w_M2*tr), np.sin(w_M2*tr),
    np.cos(w_S2*tr), np.sin(w_S2*tr),
    np.cos(w_N2*tr), np.sin(w_N2*tr),
    np.cos(w_M4*tr), np.sin(w_M4*tr),
    np.ones_like(tr)
])
coeffs, _, _, _ = np.linalg.lstsq(X, y_obs, rcond=None)

def predict_tide(t_arr):
    Xp = np.column_stack([
        np.cos(w_M2*t_arr), np.sin(w_M2*t_arr),
        np.cos(w_S2*t_arr), np.sin(w_S2*t_arr),
        np.cos(w_N2*t_arr), np.sin(w_N2*t_arr),
        np.cos(w_M4*t_arr), np.sin(w_M4*t_arr),
        np.ones_like(t_arr)
    ])
    return Xp @ coeffs

y_fit   = predict_tide(tr)
resid   = y_obs - y_fit
sigma_m = float(np.std(resid))

A_M2 = float(np.sqrt(coeffs[0]**2+coeffs[1]**2))
A_S2 = float(np.sqrt(coeffs[2]**2+coeffs[3]**2))
A_N2 = float(np.sqrt(coeffs[4]**2+coeffs[5]**2))
A_M4 = float(np.sqrt(coeffs[6]**2+coeffs[7]**2))

t_settle   = SETTLE.timestamp()-t0
pred_tide  = float(predict_tide(np.array([t_settle]))[0])
TIDE_SPOT_EST = abs(pred_tide)*1000

print(f"  M2={A_M2:.3f}m  S2={A_S2:.3f}m  N2={A_N2:.3f}m  M4={A_M4:.3f}m (Thames overtide)")
print(f"  Residual σ = {sigma_m:.4f}m  vs single-sine 0.415m")
print(f"  Predicted height at 12:00: {pred_tide:+.4f}m → TIDE_SPOT={TIDE_SPOT_EST:.1f}  (mkt=2748)")

# ── TIDE_SWING ────────────────────────────────────────────────────────────────
window = sorted([(dt,v) for dt,v in readings if dt>=SAT_START], key=lambda x:x[0])
swing_act_t, swing_act_v = [], []
swing_so_far = 0.0
for i in range(1,len(window)):
    diff = abs(window[i][1]-window[i-1][1])
    swing_so_far += max(0,diff-0.25)+max(0,0.20-diff)
    swing_act_t.append(window[i][0])
    swing_act_v.append(swing_so_far*100)

proj_t,proj_v,proj_lo,proj_hi=[],[],[],[]
running=swing_so_far; run_lo=run_hi=swing_so_far
last_h=window[-1][1] if window else 0.0
cur=window[-1][0] if window else NOW
while cur<SETTLE:
    cur+=timedelta(minutes=15)
    ts=cur.timestamp()-t0
    h=float(predict_tide(np.array([ts]))[0])
    for scale,which in [(1.0,'mid'),(1.04,'lo'),(0.96,'hi')]:
        hx=h*scale if which!='mid' else h
        d=abs(hx-last_h)
        p=max(0,d-0.25)+max(0,0.20-d)
        if which=='mid': running+=p
        elif which=='lo': run_lo+=p
        else: run_hi+=p
    last_h=h
    proj_t.append(cur)
    proj_v.append(running*100); proj_lo.append(run_lo*100); proj_hi.append(run_hi*100)

TIDE_SWING_EST    = proj_v[-1]  if proj_v  else 500
TIDE_SWING_EST_LO = proj_lo[-1] if proj_lo else 470
TIDE_SWING_EST_HI = proj_hi[-1] if proj_hi else 530
print(f"  TIDE_SWING={TIDE_SWING_EST:.1f} [{TIDE_SWING_EST_LO:.0f}-{TIDE_SWING_EST_HI:.0f}]  (mkt=491)")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. WEATHER
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[2/3] Fetching weather data...")
r2 = requests.get(
    'https://api.open-meteo.com/v1/forecast'
    '?latitude=51.5074&longitude=-0.1278'
    '&hourly=temperature_2m,relative_humidity_2m'
    '&temperature_unit=fahrenheit&timezone=UTC&forecast_days=3',
    timeout=15)
d = r2.json()['hourly']
wx_times=[datetime.fromisoformat(t).replace(tzinfo=timezone.utc) for t in d['time']]
wx_T=d['temperature_2m']; wx_H=d['relative_humidity_2m']

WX_SPOT_EST=None; wx_spot_T=45.5; wx_spot_H=96.0
wx_sum=0.0
wx_act_t,wx_act_cum=[],[]
wx_fc_t, wx_fc_cum =[],[]

for t,T,H in zip(wx_times,wx_T,wx_H):
    if SAT_START<=t<SETTLE:
        c=round(T)*H/100*4
        wx_sum+=c
        if t<=NOW: wx_act_t.append(t); wx_act_cum.append(wx_sum)
        else:       wx_fc_t.append(t);  wx_fc_cum.append(wx_sum)
    if t==SETTLE:
        WX_SPOT_EST=round(T)*H
        wx_spot_T,wx_spot_H=T,H

WX_SUM_EST  = wx_sum
WX_SPOT_EST = WX_SPOT_EST or round(wx_spot_T)*wx_spot_H

# MC over rounding
T_s=np.random.normal(wx_spot_T,1.5,100000)
H_s=np.random.normal(wx_spot_H,4.0,100000)
wx_spot_mc=np.round(T_s)*H_s
WX_SPOT_MC_MEAN=float(np.mean(wx_spot_mc))
WX_SPOT_MC_STD =float(np.std(wx_spot_mc))
print(f"  WX_SPOT={WX_SPOT_EST:.0f} MC_mean={WX_SPOT_MC_MEAN:.0f}±{WX_SPOT_MC_STD:.0f}  (mkt=4408)")
print(f"  WX_SUM ={WX_SUM_EST:.1f}  (mkt=3640)")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. FLIGHTS — Time-of-day weighted + API filter correction
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[3/3] Fetching flight data...")

# ── LHR GEOGRAPHY & MODEL ────────────────────────────────────────────────────
# Heathrow (EGLL): ~80-90 movements/hr peak, ~1300 total/day on Sat/Sun
# Night quota (23:00-06:00 UTC): ~8 movements/hr (curfew exceptions)
# API filter (no codeshare, no cargo): keeps ~63% of movements
# Post-curfew surge 06:00-09:00: long-haul arrivals dominate
LHR_TOD = {  # movements/hr * 0.63 API filter
    6:int(30*0.63),  7:int(75*0.63),  8:int(75*0.63),  9:int(85*0.63),
    10:int(85*0.63),11:int(85*0.63), 12:int(85*0.63), 13:int(80*0.63),
    14:int(80*0.63),15:int(80*0.63), 16:int(80*0.63), 17:int(80*0.63),
    18:int(78*0.63),19:int(78*0.63), 20:int(78*0.63), 21:int(78*0.63),
    22:int(45*0.63),23:int(8*0.63),
     0:int(8*0.63),  1:int(8*0.63),   2:int(8*0.63),   3:int(8*0.63),
     4:int(8*0.63),  5:int(8*0.63),
}

hdrs={'x-rapidapi-host':'aerodatabox.p.rapidapi.com','x-rapidapi-key':RAPIDAPI_KEY}
now_str=NOW.strftime('%Y-%m-%dT%H:%M')
url=(f'https://aerodatabox.p.rapidapi.com/flights/airports/iata/LHR'
     f'/2026-02-28T12:00/{now_str}'
     f'?withLeg=false&direction=Both&withCancelled=false'
     f'&withCodeshared=false&withCargo=false&withPrivate=false')
r3=requests.get(url,headers=hdrs,timeout=20)

total_so_far=666; arr_so_far=315; dep_so_far=351; lhr_idx_so_far=-45.0
slot_arr=defaultdict(int); slot_dep=defaultdict(int)

if r3.ok:
    fd=r3.json()
    arr_so_far=len(fd.get('arrivals',[])); dep_so_far=len(fd.get('departures',[]))
    total_so_far=arr_so_far+dep_so_far
    print(f"  API OK: {arr_so_far} arr + {dep_so_far} dep = {total_so_far}")
    def get_slot(f,keys):
        for k in keys:
            v=f.get(k,{})
            if isinstance(v,dict): v=v.get('utc','')+v.get('local','')
            if isinstance(v,str) and v:
                try:
                    dt=datetime.fromisoformat(v.replace('Z','+00:00'))
                    return dt.replace(minute=(dt.minute//30)*30,second=0,microsecond=0)
                except: pass
        return None
    for f in fd.get('arrivals',[]):
        s=get_slot(f,['arrival','scheduledTimeUtc','actualTimeUtc'])
        if s: slot_arr[s]+=1
    for f in fd.get('departures',[]):
        s=get_slot(f,['departure','scheduledTimeUtc','actualTimeUtc'])
        if s: slot_dep[s]+=1
    all_slots=set(list(slot_arr)+list(slot_dep))
    lhr_idx_so_far=sum(100*(slot_arr[s]-slot_dep[s])/max(slot_arr[s]+slot_dep[s],1)
                       for s in all_slots)
else:
    print(f"  API failed ({r3.status_code}), using fallback")

# Profile-weighted projection
proj_add=proj_add_lo=proj_add_hi=0.0
t_w=SAT_START
while t_w<SETTLE:
    if t_w>NOW:
        rate=LHR_TOD.get(t_w.hour,35)
        proj_add    +=rate
        proj_add_lo +=rate*0.85
        proj_add_hi +=rate*1.15
    t_w+=timedelta(hours=1)

LHR_COUNT_EST    =total_so_far+proj_add
LHR_COUNT_EST_LO =total_so_far+proj_add_lo
LHR_COUNT_EST_HI =total_so_far+proj_add_hi

CURFEW_S=datetime(2026,2,28,23,0,tzinfo=timezone.utc)
CURFEW_E=datetime(2026,3, 1, 6,0,tzinfo=timezone.utc)

if NOW<CURFEW_E:
    hrs_left_active=(SETTLE-max(NOW,CURFEW_E)).total_seconds()/3600
    LHR_INDEX_EST=abs(lhr_idx_so_far)+hrs_left_active*2.5
else:
    LHR_INDEX_EST=abs(lhr_idx_so_far)+(SETTLE-NOW).total_seconds()/3600*2.5

print(f"  LHR_COUNT={LHR_COUNT_EST:.0f} [{LHR_COUNT_EST_LO:.0f}-{LHR_COUNT_EST_HI:.0f}]  (mkt=1287)")
print(f"  LHR_INDEX={LHR_INDEX_EST:.1f}  (mkt=88)")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. MONTE CARLO
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[4/4] Monte Carlo N=100,000...")
N=100000
tide_s =np.random.normal(TIDE_SPOT_EST,   sigma_m*1000*2, N)
wx_s   =np.random.normal(WX_SPOT_MC_MEAN, WX_SPOT_MC_STD, N)
lhr_s  =np.random.normal(LHR_COUNT_EST,   (LHR_COUNT_EST_HI-LHR_COUNT_EST_LO)/4, N)
etf_s  =tide_s+wx_s+lhr_s

def fly(e):
    return (2*np.maximum(0,6200-e)+np.maximum(0,e-6200)
            -2*np.maximum(0,e-6600)+3*np.maximum(0,e-7000))

fly_s=fly(etf_s)
LON_ETF_EST =float(np.mean(etf_s)); LON_ETF_P10=float(np.percentile(etf_s,10)); LON_ETF_P90=float(np.percentile(etf_s,90))
LON_FLY_EST =float(np.mean(fly_s)); LON_FLY_P10=float(np.percentile(fly_s,10)); LON_FLY_P90=float(np.percentile(fly_s,90))
pwin=len(fly_s[fly_s<2751])/N*100

print(f"  LON_ETF={LON_ETF_EST:.0f}  90%CI [{LON_ETF_P10:.0f}-{LON_ETF_P90:.0f}]  (mkt=8687)")
print(f"  LON_FLY={LON_FLY_EST:.0f}  90%CI [{LON_FLY_P10:.0f}-{LON_FLY_P90:.0f}]  P(win)={pwin:.1f}%  (mkt=2751)")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. AGGRESSIVE SIGNALS
# ═══════════════════════════════════════════════════════════════════════════════
MARKET={'TIDE_SPOT':2748,'WX_SPOT':4408,'WX_SUM':3640,'LHR_COUNT':1287,
        'LON_ETF':8687,'LON_FLY':2751,'TIDE_SWING':491,'LHR_INDEX':88}
ESTS={'TIDE_SPOT':TIDE_SPOT_EST,'WX_SPOT':WX_SPOT_MC_MEAN,'WX_SUM':WX_SUM_EST,
      'LHR_COUNT':LHR_COUNT_EST,'LON_ETF':LON_ETF_EST,'LON_FLY':LON_FLY_EST,
      'TIDE_SWING':TIDE_SWING_EST,'LHR_INDEX':LHR_INDEX_EST}
TARGETS={'TIDE_SPOT':-100,'WX_SPOT':+100,'WX_SUM':-100,'LHR_COUNT':-73,
         'LON_ETF':-100,'LON_FLY':-100,'TIDE_SWING':+100,'LHR_INDEX':-73}
FROZEN={'TIDE_SWING','LHR_INDEX','LHR_COUNT'}

print("\n"+"="*70)
print("AGGRESSIVE SIGNALS  (PnL=-912k, dead last, max risk)")
print(f"{'Product':<14}{'Est':>8}{'Mkt':>7}{'Edge':>8}{'Target':>8}  Notes")
print("-"*60)
for p,est in ESTS.items():
    mkt=MARKET[p]; edge=mkt-est; tgt=TARGETS[p]
    frozen=' FROZEN' if p in FROZEN else ''
    print(f"  {p:<12}{est:>8.0f}{mkt:>7}{edge:>+8.0f}{tgt:>8}{frozen}")

# ═══════════════════════════════════════════════════════════════════════════════
# 6. DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
fig=plt.figure(figsize=(24,16)); fig.patch.set_facecolor('#0d1117')
fig.text(0.5,0.978,'IMCity  ·  Refined Analysis v3  ·  AGGRESSIVE MODE (Dead Last)',
         ha='center',fontsize=17,fontweight='bold',color='#e6edf3')
fig.text(0.5,0.956,
    f'Now:{NOW.strftime("%H:%M UTC")}  ·  {(SETTLE-NOW).total_seconds()/3600:.1f}h to settlement  ·  '
    f'M2+S2+N2+M4 tidal  ·  TOD-weighted LHR  ·  N=100k MC  ·  PnL=-912k',
    ha='center',fontsize=9,color=RED)
gs=gridspec.GridSpec(3,3,figure=fig,top=0.94,bottom=0.07,hspace=0.55,wspace=0.35,left=0.06,right=0.97)

def style(ax,title,sub=''):
    ax.set_title(title+(f'\n{sub}' if sub else ''),fontsize=9,fontweight='bold',
                 color='#e6edf3',pad=6,loc='left')
    ax.grid(True,alpha=0.35,linestyle=':')
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
    for sp in ['left','bottom']: ax.spines[sp].set_color('#30363d')

# ── R0C0: TIDAL ───────────────────────────────────────────────────────────────
ax1=fig.add_subplot(gs[0,0])
dts=[rd[0] for rd in readings]
ax1.scatter(dts,y_obs,s=4,color=BLUE,alpha=0.5,zorder=3,label='Observed')
t_ext=np.linspace(0,(SETTLE.timestamp()-t0)+3600,2000)
y_ext=predict_tide(t_ext)
dt_ext=[datetime.fromtimestamp(t0+t,tz=timezone.utc) for t in t_ext]
ax1.plot(dt_ext,y_ext,color=ORANGE,lw=2,label='M2+S2+N2+M4')
ax1.fill_between(dt_ext,y_ext-sigma_m,y_ext+sigma_m,alpha=0.15,color=ORANGE,label=f'±σ={sigma_m:.3f}m')
ax1.axvline(x=NOW,color=BLUE,ls='--',lw=1.2,alpha=0.8)
ax1.axvline(x=SETTLE,color=GREEN,ls='--',lw=2)
ax1.axhline(y=0,color=DIM,ls='-',lw=0.7,alpha=0.5)
ax1.plot(SETTLE,pred_tide,'*',color=GREEN,ms=14,zorder=6,label=f'Pred={pred_tide:+.3f}m')
ax1.text(0.02,0.02,f'M4={A_M4:.3f}m\nThames overtide',transform=ax1.transAxes,
         fontsize=6,color=PURPLE,va='bottom')
ax1.set_ylabel('Height (mAOD)',fontsize=8); ax1.legend(fontsize=6,loc='upper left')
ax1.tick_params(axis='x',rotation=40,labelsize=5.5)
style(ax1,'TIDE_SPOT  ·  M2+S2+N2+M4',f'Est={TIDE_SPOT_EST:.0f}  σ={sigma_m*1000:.0f}  Mkt=2748  → SELL -100')

# ── R0C1: TIDE_SWING ─────────────────────────────────────────────────────────
ax2=fig.add_subplot(gs[0,1])
if swing_act_t:
    ax2.plot(swing_act_t,swing_act_v,color=BLUE,lw=2.5,label='Actual',zorder=4)
    ax2.fill_between(swing_act_t,swing_act_v,alpha=0.15,color=BLUE)
if proj_t:
    jt=([swing_act_t[-1]]+proj_t if swing_act_t else proj_t)
    jv=([swing_act_v[-1]]+proj_v if swing_act_v else proj_v)
    jlo=([swing_act_v[-1]]+proj_lo if swing_act_v else proj_lo)
    jhi=([swing_act_v[-1]]+proj_hi if swing_act_v else proj_hi)
    ax2.plot(jt,jv,color=ORANGE,lw=2,ls='--',label='Projected',zorder=4)
    ax2.fill_between(jt,jlo,jhi,alpha=0.15,color=ORANGE)
ax2.axhline(y=491,color=RED,ls='--',lw=1.8,label='Market=491')
ax2.axhline(y=TIDE_SWING_EST,color=GREEN,ls='--',lw=1.8,label=f'Est={TIDE_SWING_EST:.0f}')
ax2.axvline(x=NOW,color=BLUE,ls='--',lw=1,alpha=0.7)
ax2.axvline(x=SETTLE,color=GREEN,ls='--',lw=1.5)
ax2.set_ylabel('Cumul. Strangle ×100',fontsize=8); ax2.legend(fontsize=6)
ax2.tick_params(axis='x',rotation=40,labelsize=5.5)
style(ax2,'TIDE_SWING  ·  Strangle Accumulation',
    f'Est={TIDE_SWING_EST:.0f}  Mkt=491  Already +100 ✓')

# ── R0C2: WX_SPOT MC ─────────────────────────────────────────────────────────
ax3=fig.add_subplot(gs[0,2])
ax3.hist(wx_spot_mc,bins=100,density=True,color=PURPLE,alpha=0.7,
         label=f'MC dist μ={WX_SPOT_MC_MEAN:.0f} σ={WX_SPOT_MC_STD:.0f}')
ax3.axvline(x=4408,color=RED,ls='--',lw=2,label='Mkt=4408')
ax3.axvline(x=WX_SPOT_MC_MEAN,color=GREEN,ls='--',lw=2,label=f'Est={WX_SPOT_MC_MEAN:.0f}')
ax3.set_xlabel('WX_SPOT',fontsize=8); ax3.set_ylabel('Density',fontsize=8)
ax3.legend(fontsize=6); ax3.tick_params(labelsize=7)
style(ax3,'WX_SPOT  ·  Rounding MC',f'Edge={4408-WX_SPOT_MC_MEAN:+.0f}  → HOLD')

# ── R1C0: WX_SUM ─────────────────────────────────────────────────────────────
ax4=fig.add_subplot(gs[1,0])
if wx_act_t:
    ax4.plot(wx_act_t,wx_act_cum,color=BLUE,lw=2.5,label='Actual',zorder=4)
    ax4.fill_between(wx_act_t,wx_act_cum,alpha=0.15,color=BLUE)
if wx_fc_t:
    jt2=([wx_act_t[-1]]+wx_fc_t if wx_act_t else wx_fc_t)
    jv2=([wx_act_cum[-1]]+wx_fc_cum if wx_act_cum else wx_fc_cum)
    ax4.plot(jt2,jv2,color=PURPLE,lw=2,ls='--',label='NWP forecast',zorder=4)
ax4.axhline(y=3640,color=RED,ls='--',lw=1.8,label='Market=3640')
ax4.axhline(y=WX_SUM_EST,color=GREEN,ls='--',lw=1.8,label=f'Est={WX_SUM_EST:.0f}')
ax4.axvline(x=NOW,color=BLUE,ls='--',lw=1,alpha=0.7)
ax4.axvline(x=SETTLE,color=GREEN,ls='--',lw=1.5)
ax4.set_ylabel('Cumulative WX_SUM',fontsize=8); ax4.legend(fontsize=6)
ax4.tick_params(axis='x',rotation=40,labelsize=5.5)
style(ax4,'WX_SUM  ·  NWP Cumulative',f'Est={WX_SUM_EST:.0f}  Mkt=3640  Edge={3640-WX_SUM_EST:+.0f}  → SELL -100')

# ── R1C1: LHR_COUNT ──────────────────────────────────────────────────────────
ax5=fig.add_subplot(gs[1,1])
traj_t2,traj_v2,traj_lo2,traj_hi2=[SAT_START],[0],[0],[0]
c=clo=chi=0.0; tw=SAT_START
while tw<SETTLE:
    tw+=timedelta(hours=1)
    rate=LHR_TOD.get(tw.hour,35)
    c+=rate; clo+=rate*0.85; chi+=rate*1.15
    traj_t2.append(tw); traj_v2.append(c); traj_lo2.append(clo); traj_hi2.append(chi)

ax5.plot([SAT_START,NOW],[0,total_so_far],color=BLUE,lw=2.5,label=f'Actual={total_so_far}',zorder=5)
ax5.plot(traj_t2,traj_v2,color=PURPLE,lw=1.5,ls='--',label='TOD model',zorder=3)
ax5.fill_between(traj_t2,traj_lo2,traj_hi2,alpha=0.12,color=PURPLE)
ax5.axvspan(CURFEW_S,CURFEW_E,alpha=0.1,color=RED,label='Curfew 23-06')
ax5.axhline(y=1287,color=RED,ls='--',lw=1.8,label='Market=1287')
ax5.axhline(y=LHR_COUNT_EST,color=GREEN,ls='--',lw=1.8,label=f'Est={LHR_COUNT_EST:.0f}')
ax5.plot(NOW,total_so_far,'o',color=BLUE,ms=8,zorder=6)
ax5.set_ylabel('Flight movements',fontsize=8); ax5.legend(fontsize=6)
ax5.tick_params(axis='x',rotation=40,labelsize=5.5)
style(ax5,'LHR_COUNT  ·  TOD-Weighted + Curfew',
    f'Est={LHR_COUNT_EST:.0f} [{LHR_COUNT_EST_LO:.0f}-{LHR_COUNT_EST_HI:.0f}]  Mkt=1287  → HOLD')

# ── R1C2: LON_FLY payoff ─────────────────────────────────────────────────────
ax6=fig.add_subplot(gs[1,2])
etf_r=np.linspace(4000,12000,500)
ax6.plot(etf_r,fly(etf_r),color=ORANGE,lw=2.5,label='FLY payoff',zorder=4)
ax6t=ax6.twinx()
ax6t.hist(np.clip(etf_s,4000,12000),bins=100,density=True,alpha=0.2,color=BLUE)
ax6t.set_ylabel('ETF density',fontsize=7,color=DIM); ax6t.tick_params(axis='y',labelsize=6,colors=DIM)
ax6t.spines['right'].set_color('#30363d')
ax6.axvline(x=LON_ETF_EST,color=GREEN,ls='--',lw=2,label=f'ETF={LON_ETF_EST:.0f}')
ax6.axvspan(LON_ETF_P10,LON_ETF_P90,alpha=0.1,color=GREEN,label=f'90%CI')
ax6.axhline(y=2751,color=RED,ls='--',lw=1.8,label='FLY mkt=2751')
ax6.axhline(y=LON_FLY_EST,color=PURPLE,ls='--',lw=1.8,label=f'E[FLY]={LON_FLY_EST:.0f}')
for s,l in [(6200,'6200'),(6600,'6600'),(7000,'7000')]:
    ax6.axvline(x=s,color=DIM,ls=':',lw=0.8,alpha=0.7)
    ax6.text(s,100,l,fontsize=5.5,color=DIM,ha='center')
ax6.set_xlabel('LON_ETF',fontsize=8); ax6.set_ylabel('LON_FLY payoff',fontsize=8)
ax6.legend(fontsize=6,loc='upper left'); ax6.tick_params(labelsize=7)
style(ax6,'LON_FLY  ·  Payoff Curve + ETF Distribution',
    f'E[FLY]={LON_FLY_EST:.0f}  Mkt=2751  P(win)={pwin:.1f}%  → SELL -100 AGGRESSIVE')

# ── R2C0+C1: COMPONENT BREAKDOWN ─────────────────────────────────────────────
ax7=fig.add_subplot(gs[2,:2])
comps=['TIDE_SPOT','WX_SPOT','LHR_COUNT','LON_ETF']
e_v=[TIDE_SPOT_EST,WX_SPOT_MC_MEAN,LHR_COUNT_EST,LON_ETF_EST]
m_v=[2748,4408,1287,8687]
e_lo=[TIDE_SPOT_EST-sigma_m*1000*2,WX_SPOT_MC_MEAN-WX_SPOT_MC_STD,LHR_COUNT_EST_LO,LON_ETF_P10]
e_hi=[TIDE_SPOT_EST+sigma_m*1000*2,WX_SPOT_MC_MEAN+WX_SPOT_MC_STD,LHR_COUNT_EST_HI,LON_ETF_P90]
x=np.arange(len(comps)); w=0.32
ax7.bar(x-w/2,e_v,w,color=BLUE,alpha=0.85,label='Estimate',zorder=3)
ax7.bar(x+w/2,m_v,w,color=ORANGE,alpha=0.85,label='Market',zorder=3)
ax7.errorbar(x-w/2,e_v,yerr=[np.array(e_v)-np.array(e_lo),np.array(e_hi)-np.array(e_v)],
             fmt='none',color='white',capsize=4,lw=1.5,zorder=5)
for i,(e,m) in enumerate(zip(e_v,m_v)):
    diff=m-e; col=RED if diff>50 else GREEN if diff<-50 else DIM
    lbl='↓ SELL' if diff>50 else '↑ BUY' if diff<-50 else '≈ HOLD'
    ax7.text(i,max(e,m)*1.05,f'{lbl}\n{diff:+.0f}',ha='center',
             fontsize=8,fontweight='bold',color=col,zorder=6)
ax7.set_xticks(x); ax7.set_xticklabels(comps,fontsize=9)
ax7.legend(fontsize=8); ax7.tick_params(axis='y',labelsize=7)
style(ax7,'Component Breakdown  ·  Estimates vs Market (±2σ error bars)',
    'LHR_COUNT is weakest link — drives ETF and FLY uncertainty')

# ── R2C2: FLY DISTRIBUTION ───────────────────────────────────────────────────
ax8=fig.add_subplot(gs[2,2])
ax8.hist(fly_s,bins=100,color=PURPLE,alpha=0.75,edgecolor='none',density=True)
ax8.axvline(x=LON_FLY_EST,color=GREEN,ls='--',lw=2,label=f'Mean={LON_FLY_EST:.0f}')
ax8.axvline(x=2751,color=RED,ls='--',lw=2,label='Mkt=2751')
ax8.axvline(x=LON_FLY_P10,color=PURPLE,ls=':',lw=1.5,label=f'P10={LON_FLY_P10:.0f}')
ax8.axvline(x=LON_FLY_P90,color=PURPLE,ls=':',lw=1.5,label=f'P90={LON_FLY_P90:.0f}')
pct_bad=len(fly_s[fly_s>2751])/N*100
ax8.axvspan(2751,min(fly_s.max(),8000),alpha=0.08,color=RED,label=f'Lose:{pct_bad:.1f}%')
ax8.set_xlabel('LON_FLY settlement',fontsize=8); ax8.set_ylabel('Density',fontsize=8)
ax8.legend(fontsize=6); ax8.tick_params(labelsize=7)
style(ax8,'LON_FLY  ·  Settlement Distribution',
    f'P(win)={pwin:.1f}%  E[edge per unit]={2751-LON_FLY_EST:+.0f}')

# ── BOTTOM SUMMARY ────────────────────────────────────────────────────────────
s=(f"  TIDE_SPOT Est={TIDE_SPOT_EST:.0f} Mkt=2748 → SELL -100  |  "
   f"WX_SUM Est={WX_SUM_EST:.0f} Mkt=3640 → SELL -100  |  "
   f"LON_ETF Est={LON_ETF_EST:.0f} Mkt=8687 → SELL -100\n"
   f"  LON_FLY Est={LON_FLY_EST:.0f} Mkt=2751 P(win)={pwin:.1f}% → SELL -100 AGGRESSIVE  |  "
   f"LHR_COUNT={LHR_COUNT_EST:.0f} HOLD  |  TIDE_SWING +100 ✓  |  σ_tide={sigma_m*1000:.0f} (was 415)")
fig.text(0.5,0.018,s,ha='center',va='bottom',fontsize=8,color='#e6edf3',
         fontfamily='monospace',
         bbox=dict(boxstyle='round,pad=0.5',facecolor='#161b22',edgecolor='#30363d',alpha=0.95))

plt.savefig('/Users/pawan/Downloads/algothon/imcity_analysis_v3.png',dpi=150,bbox_inches='tight',facecolor='#0d1117')
print("\n✓ Saved: imcity_analysis_v3.png")

# ── FINAL TABLE ───────────────────────────────────────────────────────────────
print("\n"+"="*70)
print("FINAL ESTIMATES v3")
print("="*70)
rows=[
    ('TIDE_SPOT', TIDE_SPOT_EST,       2748, -100, f'σ={sigma_m*1000:.0f} (was 415), HIGH CONF'),
    ('WX_SPOT',   WX_SPOT_MC_MEAN,     4408, +100, f'σ={WX_SPOT_MC_STD:.0f} rounding risk → HOLD'),
    ('WX_SUM',    WX_SUM_EST,          3640, -100, 'NWP edge solid'),
    ('LHR_COUNT', LHR_COUNT_EST,       1287,  -73, 'HOLD/FROZEN — API filter uncertain'),
    ('LON_ETF',   LON_ETF_EST,         8687, -100, f'90%CI [{LON_ETF_P10:.0f}-{LON_ETF_P90:.0f}]'),
    ('LON_FLY',   LON_FLY_EST,         2751, -100, f'P(win)={pwin:.1f}% AGGRESSIVE SELL'),
    ('TIDE_SWING',TIDE_SWING_EST,       491, +100, 'already maxed ✓'),
    ('LHR_INDEX', LHR_INDEX_EST,         88,  -73, 'HOLD/FROZEN'),
]
print(f"  {'Product':<14}{'Estimate':>10}{'Market':>8}{'Edge':>8}{'Target':>8}  Notes")
print("  "+"-"*65)
for p,e,m,tgt,note in rows:
    edge=m-e
    print(f"  {p:<14}{e:>10.0f}{m:>8}{edge:>+8.0f}{tgt:>8}  {note}")
print(f"\n  KEY: σ_tide improved {415}→{sigma_m*1000:.0f}  |  "
      f"LHR TOD model [{LHR_COUNT_EST_LO:.0f}-{LHR_COUNT_EST_HI:.0f}]")
print(f"  CRITICAL RE-RUN: at 06:00 UTC when curfew lifts — LHR will revise sharply")
print("="*70)
