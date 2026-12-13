"""Analyze IMAP MAG CDAWeb ASCII data. Usage: python analyze_imap_mag.py [MAG.txt]"""
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

source = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('IMAP_MAG_L2_NORM-RTN_951711.txt')
rows=[]
with source.open(encoding='utf-8') as f:
    for line in f:
        p=line.split()
        if len(p)==6 and len(p[0])==10 and p[0][2:3]=='-' and p[0][:2].isdigit():
            rows.append(p)
if not rows: raise ValueError('No MAG measurements found')
df=pd.DataFrame(rows,columns=['date','time','B_total_nT','B_R_nT','B_T_nT','B_N_nT'])
df['utc']=pd.to_datetime(df['date']+' '+df['time'].str[:12],format='%d-%m-%Y %H:%M:%S.%f',utc=True)
for col in ['B_total_nT','B_R_nT','B_T_nT','B_N_nT']:
    df[col]=pd.to_numeric(df[col],errors='coerce').replace([-1e31,1e31],float('nan'))
df=df.set_index('utc').sort_index()
minute=df[['B_total_nT','B_R_nT','B_T_nT','B_N_nT']].resample('1min').mean()
minute['mag_samples']=df['B_total_nT'].resample('1min').count()
minute.to_csv(source.with_name('imap_mag_2026-07-31_1min.csv'),index_label='utc')
print('MAG samples:',len(df),'median cadence (seconds):',df.index.to_series().diff().dt.total_seconds().median())
print('MAG samples per minute (median):',minute.mag_samples.median())
fig,axes=plt.subplots(4,1,figsize=(12,9),sharex=True,constrained_layout=True)
for ax,col in zip(axes,['B_R_nT','B_T_nT','B_N_nT','B_total_nT']):
    ax.plot(minute.index,minute[col],lw=0.9)
    ax.set_ylabel(col.replace('_nT','')+' (nT)');ax.grid(alpha=.3)
axes[0].set_title('IMAP MAG | 31 July 2026 | 1-minute means')
axes[-1].set_xlabel('UTC');axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M',tz=__import__('datetime').timezone.utc))
fig.savefig(source.with_name('imap_mag_2026-07-31_plots.png'),dpi=170)
print('Saved 1-minute CSV and plot')
