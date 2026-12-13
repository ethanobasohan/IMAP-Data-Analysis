from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
folder = Path(__file__).resolve().parent
imap = pd.read_csv(folder / "february_imap_mag.csv")
wind = pd.read_csv(folder / "february_wind_mag.csv")
imap["Time_UTC"] = pd.to_datetime(imap["Time_UTC"], utc=True)
wind["Time_UTC"] = pd.to_datetime(wind["Time_UTC"], utc=True)
imap = imap.sort_values("Time_UTC").rename(columns={"Magnitude": "IMAP"})
wind = wind.sort_values("Time_UTC").rename(columns={"Magnitude": "Wind"})
matched = pd.merge_asof(wind[["Time_UTC", "Wind"]], imap[["Time_UTC", "IMAP"]], on="Time_UTC", direction="nearest", tolerance=pd.Timedelta(seconds=0.25))
matched = matched.set_index("Time_UTC").asfreq("3s")
matched.to_csv(folder / "february_mag_matched.csv")
periods = [
    ("Full Observation", "2026-02-02 00:00:00", "2026-02-04 00:00:00", "full"),
    ("Optimal Alignment", "2026-02-02 20:00:00", "2026-02-03 02:00:00", "alignment"),
    ("Magnetic Disturbance", "2026-02-03 17:00:00", "2026-02-03 21:00:00", "disturbance")
]
lags = np.arange(-3600, 3601, 3)
for title, start, end, name in periods:
    subset = matched.loc[start:end]
    correlations = []
    counts = []
    for lag in lags:
        shifted = subset["Wind"].shift(-int(lag / 3))
        valid = subset["IMAP"].notna() & shifted.notna()
        counts.append(valid.sum())
        correlations.append(subset["IMAP"][valid].corr(shifted[valid]) if valid.sum() >= 100 else np.nan)
    correlations = np.array(correlations)
    if np.isnan(correlations).all():
        print(f"{title}: insufficient matched data")
        continue
    best = np.nanargmax(correlations)
    best_lag = lags[best]
    zero = correlations[lags == 0][0]
    print(title.upper())
    print("Matched samples at zero lag:", subset.dropna().shape[0])
    print("Zero-lag correlation:", round(zero, 6))
    print("Maximum correlation:", round(correlations[best], 6))
    print("Best lag (seconds):", best_lag)
    print("Best lag (minutes):", round(best_lag / 60, 2))
    print("Matched samples at best lag:", counts[best])
    pd.DataFrame({"Lag_Seconds": lags, "Correlation": correlations, "Matched_Samples": counts}).to_csv(folder / f"february_correlation_{name}.csv", index=False)
    plt.figure(figsize=(12, 6))
    plt.scatter(lags / 60, correlations, s=5, color="royalblue")
    plt.axvline(0, color="gray", linestyle="--", label="Zero lag")
    plt.axvline(best_lag / 60, color="red", linestyle="--", label=f"Best lag: {best_lag / 60:.2f} min")
    plt.xlabel("Wind Time Delay (Minutes)")
    plt.ylabel("Pearson Correlation Coefficient")
    plt.title(f"IMAP and Wind Magnetic Field Cross-Correlation - {title}")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder / f"february_correlation_{name}.png", dpi=300)
    plt.show()
print("Cross-correlation analysis completed.")