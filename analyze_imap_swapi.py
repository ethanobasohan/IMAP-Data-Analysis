"""Analyze CDAWeb IMAP SWAPI L3a proton solar-wind ASCII listing.
Usage: python analyze_imap_swapi.py [path_to_txt]
Requires pandas and matplotlib.
"""
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt

DEFAULT = Path(__file__).with_name('IMAP_SWAPI_L3A_PROTON-SW_1123399.txt')
source = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
columns = ['date','time','speed_km_s','speed_err','temperature_K','temperature_err',
           'density_cm3','density_err','quality_flag','epoch_delta_ns',
           'v_r','v_t','v_n','v_r_err','v_t_err','v_n_err']
rows = []
with source.open(encoding='utf-8') as f:
    for line in f:
        fields = line.split()
        if len(fields) == 16 and len(fields[0]) == 10 and fields[0][2] == '-' and fields[0][5] == '-' and fields[0][:2].isdigit():
            rows.append(fields)

df = pd.DataFrame(rows, columns=columns)
if df.empty:
    raise ValueError('No SWAPI data records found; check CDAWeb listing format.')
df['utc'] = pd.to_datetime(df['date'] + ' ' + df['time'].str.slice(0, 12),
                           format='%d-%m-%Y %H:%M:%S.%f', utc=True)
for c in columns[2:]:
    df[c] = pd.to_numeric(df[c], errors='coerce')
df = df.sort_values('utc')
valid = df.loc[df['quality_flag'].eq(0)].copy()
intervals = df['utc'].diff().dt.total_seconds().dropna()
print('Records:', len(df), 'Good quality:', len(valid), 'Flagged:', len(df)-len(valid))
print('Median timestamp interval (seconds):', intervals.median())
print('Median measurement window (seconds):', df['epoch_delta_ns'].median()*2/1e9)
print(valid[['speed_km_s','temperature_K','density_cm3']].agg(['mean','min','max']).round(3))

output = source.with_name('imap_swapi_2026-07-31_quality0.csv')
valid[['utc','speed_km_s','temperature_K','density_cm3','v_r','v_t','v_n','quality_flag']].to_csv(output, index=False)

fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
for ax, (column, ylabel) in zip(axes, [
    ('speed_km_s', 'Proton speed (km/s)'),
    ('temperature_K', 'Proton temperature (K)'),
    ('density_cm3', 'Proton density (cm$^{-3}$)')]):
    ax.plot(valid['utc'], valid[column], linewidth=0.9)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
axes[0].set_title('IMAP SWAPI | 31 July 2026 | quality flag = 0')
axes[-1].set_xlabel('Time (UTC)')
fig.autofmt_xdate()
plot = source.with_name('imap_swapi_2026-07-31_plots.png')
fig.savefig(plot, dpi=180)
print('Saved:', output, plot, sep='\n')
