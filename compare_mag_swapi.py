"""Combine IMAP MAG 1-minute means and SWAPI quality-0 observations.
Usage: python compare_mag_swapi.py [mag_1min.csv] [swapi_quality0.csv]
Both files should be in the same IMAP directory as this script.
"""
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import timezone
base=Path(__file__).parent
mag_file=Path(sys.argv[1]) if len(sys.argv)>1 else base/'imap_mag_2026-07-31_1min.csv'
swapi_file=Path(sys.argv[2]) if len(sys.argv)>2 else base/'imap_swapi_2026-07-31_quality0.csv'
mag=pd.read_csv(mag_file,parse_dates=['utc']).set_index('utc').sort_index()
swapi=pd.read_csv(swapi_file,parse_dates=['utc']).set_index('utc').sort_index()
# SWAPI timestamps are near the middle of the 60-second window (e.g., 00:00:31).
# Floor to the matching UTC minute, rather than requiring exact timestamp equality.
swapi.index=swapi.index.floor('min')
swapi=swapi[~swapi.index.duplicated(keep='first')]
combined=mag.join(swapi,how='left')
# Require at least one valid MAG sample for a magnetic-field value.
magcols=['B_R_nT','B_T_nT','B_N_nT','B_total_nT']
combined.loc[combined['mag_samples'].fillna(0).eq(0),magcols]=float('nan')
out=base/'imap_mag_swapi_2026-07-31_combined.csv'
combined.to_csv(out,index_label='utc')
print('MAG minute bins:',len(mag),'SWAPI valid minutes:',len(swapi))
print('Matched minutes with MAG and valid SWAPI:',combined['B_total_nT'].notna().mul(combined['speed_km_s'].notna()).sum())
fig,axes=plt.subplots(5,1,figsize=(13,11),sharex=True,constrained_layout=True)
for ax,col,label in zip(axes,['B_R_nT','B_T_nT','B_N_nT','B_total_nT','speed_km_s'],['B_R (nT)','B_T (nT)','B_N (nT)','|B| (nT)','Proton speed (km/s)']):
    ax.plot(combined.index,combined[col],lw=.9)
    ax.set_ylabel(label);ax.grid(alpha=.3)
axes[0].set_title('IMAP MAG + SWAPI | 31 July 2026 | UTC minute alignment')
axes[-1].set_xlabel('Time (UTC)')
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M',tz=timezone.utc))
fig.savefig(base/'imap_mag_swapi_2026-07-31_plots.png',dpi=170)
print('Saved:',out)
