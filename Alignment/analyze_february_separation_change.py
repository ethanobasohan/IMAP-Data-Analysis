import pandas as pd
from pathlib import Path
folder = Path(__file__).resolve().parent
df = pd.read_csv(folder / "february_alignment.csv", parse_dates=["Time_UTC"])
df = df[(df["Time_UTC"] >= "2026-02-02 00:00:00") & (df["Time_UTC"] < "2026-02-04 00:00:00")].sort_values("Time_UTC")
initial = df["Total_Separation"].iloc[0]
final = df["Total_Separation"].iloc[-1]
minimum = df["Total_Separation"].min()
maximum = df["Total_Separation"].max()
mean = df["Total_Separation"].mean()
variation = maximum - minimum
percent_variation = (variation / minimum) * 100
net_change = final - initial
percent_net_change = (net_change / initial) * 100
print("48-Hour Spacecraft Separation Analysis")
print("-------------------------------------")
print(f"Samples: {len(df)}")
print(f"Initial separation: {initial:,.2f} km")
print(f"Final separation: {final:,.2f} km")
print(f"Minimum separation: {minimum:,.2f} km")
print(f"Maximum separation: {maximum:,.2f} km")
print(f"Mean separation: {mean:,.2f} km")
print(f"Total variation: {variation:,.2f} km")
print(f"Percentage variation: {percent_variation:.4f}%")
print(f"Net change: {net_change:,.2f} km")
print(f"Percentage net change: {percent_net_change:.4f}%")
