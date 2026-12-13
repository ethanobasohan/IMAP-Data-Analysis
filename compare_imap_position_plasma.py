from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

folder = Path(__file__).parent

# Load datasets
helio = pd.read_csv(
    folder / "imap_helio_position_2026-07-31.csv"
)

orbit = pd.read_csv(
    folder / "imap_orbit_position_2026-07-31.csv"
)

mag = pd.read_csv(
    folder / "imap_mag_quality_2026-07-31.csv"
)

swapi = pd.read_csv(
    folder / "imap_swapi_proton_quality_2026-07-31.csv"
)

# Convert position timestamps
for df in [helio, orbit]:

    df["timestamp"] = pd.to_datetime(
        df["Time_UTC"],
        utc=True
    )

# Convert MAG and SWAPI timestamps
for df in [mag, swapi]:

    df["timestamp"] = pd.to_datetime(
        df["date"] + " " + df["time"].str[:12],
        format="%d-%m-%Y %H:%M:%S.%f",
        utc=True
    )

helio = helio.sort_values("timestamp")
orbit = orbit.sort_values("timestamp")
mag = mag.sort_values("timestamp")
swapi = swapi.sort_values("timestamp")

# Calculate Earth-centered spacecraft distance
orbit["earth_distance_km"] = np.sqrt(
    orbit["GSE_X"] ** 2
    + orbit["GSE_Y"] ** 2
    + orbit["GSE_Z"] ** 2
)

# Apply SWAPI quality filtering
for column in ["speed", "temperature", "density"]:

    valid = (
        (swapi["quality_flag"] == 0)
        & np.isfinite(swapi[column])
        & (swapi[column] > 0)
        & (swapi[column] < 1e30)
    )

    swapi.loc[~valid, column] = np.nan

print("IMAP POSITION AND PLASMA COMPARISON")
print("=" * 60)

# Report native measurement cadences
datasets = [
    ("Heliocentric position", helio),
    ("Spacecraft orbit", orbit),
    ("MAG", mag),
    ("SWAPI", swapi)
]

for name, df in datasets:

    print("\n" + name)
    print("Records:", len(df))

    print(
        "Median cadence:",
        df["timestamp"].diff().dt.total_seconds().median(),
        "seconds"
    )

# Position statistics
print("\nSPACECRAFT POSITION STATISTICS")
print("=" * 60)

print("\nDistance from Sun (AU):")
print(helio["RAD_AU"].describe())

print("\nDistance from Earth (km):")
print(orbit["earth_distance_km"].describe())

print("\nEarth distance change (km):")

print(
    orbit["earth_distance_km"].iloc[-1]
    - orbit["earth_distance_km"].iloc[0]
)

for column in ["GSE_X", "GSE_Y", "GSE_Z"]:

    print("\n" + column + " (km):")
    print("Minimum:", orbit[column].min())
    print("Maximum:", orbit[column].max())

    print(
        "Net change:",
        orbit[column].iloc[-1]
        - orbit[column].iloc[0]
    )

print("\nSWAPI zero flags:",
      (swapi["quality_flag"] == 0).sum())

# Create shared-time-axis figure
fig, axes = plt.subplots(
    9, 1,
    figsize=(15, 20),
    sharex=True,
    constrained_layout=True
)

measurements = [
    (helio, "RAD_AU", "Sun distance\n(AU)", "brown"),
    (orbit, "earth_distance_km",
     "Earth distance\n(km)", "black"),
    (orbit, "GSE_X", "GSE X (km)", "red"),
    (orbit, "GSE_Y", "GSE Y (km)", "green"),
    (orbit, "GSE_Z", "GSE Z (km)", "blue"),
    (mag, "B_total", "|B| (nT)", "black"),
    (swapi, "speed", "Speed (km/s)", "purple"),
    (swapi, "temperature",
     "Temperature (K)", "orange"),
    (swapi, "density",
     "Density (cm$^{-3}$)", "teal")
]

for ax, (df, column, label, color) in zip(
    axes, measurements
):

    if column == "RAD_AU":

        ax.plot(
            df["timestamp"],
            df[column],
            color=color,
            marker="o",
            markersize=3,
            linestyle="none"
        )

    else:

        ax.plot(
            df["timestamp"],
            df[column],
            color=color,
            linewidth=0.8
        )

    ax.set_ylabel(label)
    ax.grid(True, alpha=0.3)

    ax.ticklabel_format(
        axis="y",
        style="plain",
        useOffset=False
    )

    # Previously identified interval of interest
    ax.axvspan(
        pd.Timestamp("2026-07-31 18:00", tz="UTC"),
        pd.Timestamp("2026-07-31 22:30", tz="UTC"),
        color="gray",
        alpha=0.12
    )

axes[-1].xaxis.set_major_locator(
    mdates.HourLocator(interval=2)
)

axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M")
)

axes[-1].set_xlabel("Time (UTC)")

axes[-1].set_xlim(
    pd.Timestamp("2026-07-31", tz="UTC"),
    pd.Timestamp("2026-08-01", tz="UTC")
)

fig.suptitle(
    "IMAP Spacecraft Position, Magnetic Field "
    "and Solar Wind Protons\n"
    "July 31, 2026 — Native Measurement Cadences",
    fontsize=16
)

output = folder / (
    "imap_position_plasma_comparison_2026-07-31.png"
)

plt.savefig(output, dpi=200)

print("\nSaved:", output)
print("Native measurement cadences preserved.")
print("No additional averaging or interpolation.")
print("Comparison complete.")

plt.show()
