from pyulog import ULog
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# Load the outdoor GPS flight log
log = ULog('data/outdoor_flight.ulg')

# Position data
pos_data = log.get_dataset('vehicle_local_position').data
df_position = pd.DataFrame(pos_data)

# Convert timestamp to seconds from start
t0_pos = df_position['timestamp'].iloc[0]
df_position['time_s'] = (df_position['timestamp'] - t0_pos) / 1e6

# Flip z to altitude (NED convention — negative z = up)
df_position['alt'] = -df_position['z']
# Attitude data
att_data = log.get_dataset('vehicle_attitude').data
df_attitude = pd.DataFrame(att_data)

# Timestamp for attitude
t0_att = df_attitude['timestamp'].iloc[0]
df_attitude['time_s'] = (df_attitude['timestamp'] - t0_att) / 1e6

# Quaternion to Euler conversion (same as parse_log.py)
q0 = df_attitude['q[0]']
q1 = df_attitude['q[1]']
q2 = df_attitude['q[2]']
q3 = df_attitude['q[3]']

df_attitude['roll_deg']  = np.degrees(np.arctan2(2*(q0*q1 + q2*q3), 1 - 2*(q1**2 + q2**2)))
df_attitude['pitch_deg'] = np.degrees(np.arcsin( 2*(q0*q2 - q3*q1)))
df_attitude['yaw_deg']   = np.degrees(np.arctan2(2*(q0*q3 + q1*q2), 1 - 2*(q2**2 + q3**2)))
# Create figure with 4 subplots sharing the same x axis
fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
fig.suptitle('PX4 Flight — Time Series Analysis', fontsize=14)

# Plot 1 — Altitude
axes[0].plot(df_position['time_s'], df_position['alt'], color='royalblue', linewidth=1)
axes[0].set_ylabel('Altitude (m)')
axes[0].grid(True, alpha=0.3)

# Plot 2 — Roll
axes[1].plot(df_attitude['time_s'], df_attitude['roll_deg'], color='tomato', linewidth=1)
axes[1].set_ylabel('Roll (deg)')
axes[1].axhline(0, color='black', linewidth=0.5, linestyle='--')
axes[1].grid(True, alpha=0.3)

# Plot 3 — Pitch
axes[2].plot(df_attitude['time_s'], df_attitude['pitch_deg'], color='seagreen', linewidth=1)
axes[2].set_ylabel('Pitch (deg)')
axes[2].axhline(0, color='black', linewidth=0.5, linestyle='--')
axes[2].grid(True, alpha=0.3)

# Plot 4 — Yaw
axes[3].plot(df_attitude['time_s'], df_attitude['yaw_deg'], color='darkorange', linewidth=1)
axes[3].set_ylabel('Yaw (deg)')
axes[3].set_xlabel('Time (seconds)')
axes[3].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'output/timeseries.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"Time series plot saved to: {output_path}")

plt.show()