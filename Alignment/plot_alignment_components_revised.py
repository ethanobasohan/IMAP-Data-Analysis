import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import StrMethodFormatter
from pathlib import Path
base = Path(__file__).resolve().parent
df = pd.read_csv(base / "spacecraft_alignment.csv")
df["Time_UTC"] = pd.to_datetime(df["Time_UTC"])
for axis, color in [("X", "blue"), ("Y", "orange"), ("Z", "green")]:
    column = f"Delta_{axis}"
    minimum = df.loc[df[column].abs().idxmin()]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(df["Time_UTC"], df[column], color=color, linewidth=1.5, label=f"Delta {axis}")
    ax.axhline(0, color="gray", linestyle="--", label="Zero separation")
    ax.scatter(minimum["Time_UTC"], minimum[column], color="red", s=35, zorder=5, label="Minimum absolute separation")
    ax.set_title(f"IMAP and Wind {axis}-Axis Separation", fontsize=12)
    ax.set_xlabel("Date (UTC)")
    ax.set_ylabel(f"Delta {axis} (km)")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="both", labelsize=9)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(base / f"spacecraft_delta_{axis.lower()}_revised.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved revised {axis}-axis separation graph")
