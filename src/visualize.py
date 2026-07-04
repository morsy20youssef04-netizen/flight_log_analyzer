from pyulog import ULog
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
# Load the outdoor GPS flight log
log = ULog('data/outdoor_flight.ulg')

# Extract position data
pos_data = log.get_dataset('vehicle_local_position').data
df_position = pd.DataFrame(pos_data)

# Quick sanity check
print(f"Position data points: {len(df_position)}")
print(f"X range: {df_position['x'].min():.1f} to {df_position['x'].max():.1f} metres")
print(f"Y range: {df_position['y'].min():.1f} to {df_position['y'].max():.1f} metres")
print(f"Z range: {df_position['z'].min():.1f} to {df_position['z'].max():.1f} metres")
# Convert timestamp from microseconds to seconds since start
t0 = df_position['timestamp'].iloc[0]
df_position['time_s'] = (df_position['timestamp'] - t0) / 1e6

# PX4 logs z as negative-down (NED convention)
# Flip it so positive = up, which is more intuitive for plotting
df_position['alt'] = -df_position['z']
# Create the 3D figure
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Extract the three axes we'll plot
x = df_position['x'].values
y = df_position['y'].values
z = df_position['alt'].values

# Plot the flight path as a continuous line
ax.plot(x, y, z, color='royalblue', linewidth=1.5, label='Flight path')

# Mark start and end points
ax.scatter(x[0],  y[0],  z[0],  color='green', s=80, zorder=5, label='Start')
ax.scatter(x[-1], y[-1], z[-1], color='red',   s=80, zorder=5, label='End')
# Labels and title
ax.set_xlabel('X — East (m)')
ax.set_ylabel('Y — North (m)')
ax.set_zlabel('Altitude (m)')
ax.set_title('PX4 Drone Flight Path — 3D Visualization')
ax.legend()

# Save to output folder
output_path = 'output/flight_path_3d.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n3D plot saved to: {output_path}")

plt.show()