import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
base = Path(__file__).resolve().parent
df = pd.read_csv(base / "selected_spacecraft_positions.csv")
for _, row in df.iterrows():
    date = pd.to_datetime(row["Time_UTC"])
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(0, 0, color="gray", s=60, label="Earth")
    ax.scatter(row["IMAP_X"] / 1e6, row["IMAP_Y"] / 1e6, color="blue", s=70, label="IMAP")
    ax.scatter(row["Wind_X"] / 1e6, row["Wind_Y"] / 1e6, color="orange", s=70, label="Wind")
    ax.set_title(f'{row["Configuration"]} - {date:%B %d, %Y %H:%M} UTC')
    ax.set_xlabel("GSE X (million km)")
    ax.set_ylabel("GSE Y (million km)")
    ax.set_xlim(-0.1, 2.0)
    ax.set_ylim(-0.9, 0.5)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(base / f"spacecraft_xy_{date:%Y_%m_%d}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved spacecraft position plot for {date:%Y-%m-%d}")