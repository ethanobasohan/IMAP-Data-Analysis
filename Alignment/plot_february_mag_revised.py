import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

base = Path(__file__).resolve().parent
imap = pd.read_csv(base / "february_imap_mag.csv")
wind = pd.read_csv(base / "february_wind_mag.csv")
positions = pd.read_csv(base / "february_alignment.csv")
imap["Time_UTC"] = pd.to_datetime(imap["Time_UTC"], utc=True)
wind["Time_UTC"] = pd.to_datetime(wind["Time_UTC"], utc=True)
positions["Time_UTC"] = pd.to_datetime(positions["Time_UTC"], utc=True)
imap_avg = imap.set_index("Time_UTC")["Magnitude"].resample("1min").mean()
wind_avg = wind.set_index("Time_UTC")["Magnitude"].resample("1min").mean()
alignment = pd.Timestamp("2026-02-02 23:00:00", tz="UTC")

windows = [
    ("full", "2026-02-02 00:00:00", "2026-02-04 00:00:00", "48-Hour Magnetic Field Comparison"),
    ("alignment", "2026-02-02 20:00:00", "2026-02-03 02:00:00", "Magnetic Field Comparison Near Optimal Y-Axis Alignment")
]

for name, start, end, title in windows:
    start = pd.Timestamp(start, tz="UTC")
    end = pd.Timestamp(end, tz="UTC")
    selected = positions[(positions["Time_UTC"] >= start) & (positions["Time_UTC"] < end)].sort_values("Time_UTC")
    annotation_lines = [
        "Spacecraft Separation (km)",
        "IMAP - Wind",
        "Axis: Minimum to Maximum"
    ]
    print("=" * 60)
    print(title)
    print(f"Position samples: {len(selected)}")

    for axis in ["X", "Y", "Z"]:
        separation = (selected[f"IMAP_{axis}"] - selected[f"Wind_{axis}"]).dropna()
        minimum = separation.min()
        maximum = separation.max()
        annotation_lines.append(
            f"{axis}: {minimum:+,.2f} to {maximum:+,.2f}"
        )
        print(f"\n{axis}-AXIS SEPARATION")
        print(f"Minimum: {minimum:+,.2f} km")
        print(f"Maximum: {maximum:+,.2f} km")

    annotation = "\n".join(annotation_lines)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(imap_avg.loc[start:end], color="blue", linewidth=1, label="IMAP (1-min mean)")
    ax.plot(wind_avg.loc[start:end], color="orange", linewidth=1, label="Wind (1-min mean)")
    ax.axvline(alignment, color="red", linestyle="--", linewidth=1, label="Optimal sampled Y-axis alignment")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Magnetic Field Magnitude (nT)")
    ax.set_xlim(start, end)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=6 if name == "full" else 1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    ax.text(
        0.02 if name == "full" else 0.98,
        0.04,
        annotation,
        transform=ax.transAxes,
        fontsize=8,
        verticalalignment="bottom",
        horizontalalignment="left" if name == "full" else "right",
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.95)
    )
    fig.tight_layout()
    fig.savefig(base / f"february_mag_{name}_revised.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved revised {name} magnetic field comparison")