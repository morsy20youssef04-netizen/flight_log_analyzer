from pyulog import ULog
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load log
log = ULog('data/outdoor_flight.ulg')

# Position data
pos_data = log.get_dataset('vehicle_local_position').data
df_position = pd.DataFrame(pos_data)

t0 = df_position['timestamp'].iloc[0]
df_position['time_s'] = (df_position['timestamp'] - t0) / 1e6
df_position['alt'] = -df_position['z']

# Attitude data
att_data = log.get_dataset('vehicle_attitude').data
df_attitude = pd.DataFrame(att_data)

df_attitude['time_s'] = (df_attitude['timestamp'] - t0) / 1e6

q0 = df_attitude['q[0]']
q1 = df_attitude['q[1]']
q2 = df_attitude['q[2]']
q3 = df_attitude['q[3]']

df_attitude['roll_deg']  = np.degrees(np.arctan2(2*(q0*q1 + q2*q3), 1 - 2*(q1**2 + q2**2)))
df_attitude['pitch_deg'] = np.degrees(np.arcsin( 2*(q0*q2 - q3*q1)))
df_attitude['yaw_deg']   = np.degrees(np.arctan2(2*(q0*q3 + q1*q2), 1 - 2*(q2**2 + q3**2)))
print("=" * 45)
print("         FLIGHT ANOMALY REPORT")
print("=" * 45)

# --- Check 1: Logging dropouts ---
dropout_count = len(log.dropouts)
print(f"\n[1] Logging Dropouts: {dropout_count} detected")
for i, d in enumerate(log.dropouts):
    print(f"    └─ Dropout {i+1}: {d.duration}ms at t={d.timestamp/1e6:.1f}s")

# --- Check 2: Roll exceedance ---
ROLL_LIMIT = 45.0
roll_flags = df_attitude[df_attitude['roll_deg'].abs() > ROLL_LIMIT]
print(f"\n[2] Roll exceeding ±{ROLL_LIMIT}°: {len(roll_flags)} data points flagged")
if len(roll_flags) > 0:
    print(f"    └─ Max roll: {df_attitude['roll_deg'].abs().max():.1f}°")
    print(f"    └─ First occurrence at t={roll_flags['time_s'].iloc[0]:.1f}s")

# --- Check 3: Pitch exceedance ---
PITCH_LIMIT = 30.0
pitch_flags = df_attitude[df_attitude['pitch_deg'].abs() > PITCH_LIMIT]
print(f"\n[3] Pitch exceeding ±{PITCH_LIMIT}°: {len(pitch_flags)} data points flagged")
if len(pitch_flags) > 0:
    print(f"    └─ Max pitch: {df_attitude['pitch_deg'].abs().max():.1f}°")
    print(f"    └─ First occurrence at t={pitch_flags['time_s'].iloc[0]:.1f}s")

# --- Check 4: GPS quality ---
EPH_LIMIT = 10.0
gps_flags = df_position[df_position['eph'] > EPH_LIMIT]
print(f"\n[4] GPS quality (EPH > {EPH_LIMIT}m): {len(gps_flags)} data points flagged")
if len(gps_flags) > 0:
    print(f"    └─ Max EPH: {df_position['eph'].max():.1f}m")

# --- Check 5: Sudden altitude drops ---
df_position['alt_diff'] = df_position['alt'].diff()
ALT_DROP_LIMIT = -5.0
alt_flags = df_position[df_position['alt_diff'] < ALT_DROP_LIMIT]
print(f"\n[5] Sudden altitude drops (>{abs(ALT_DROP_LIMIT)}m per sample): {len(alt_flags)} detected")
if len(alt_flags) > 0:
    print(f"    └─ Largest drop: {df_position['alt_diff'].min():.1f}m")
    print(f"    └─ At t={alt_flags['time_s'].iloc[alt_flags['alt_diff'].argmin()]:.1f}s")

print("\n" + "=" * 45)
fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
fig.suptitle('Flight Anomaly Detection', fontsize=14)

# Altitude with dropout markers
axes[0].plot(df_position['time_s'], df_position['alt'],
             color='royalblue', linewidth=1, label='Altitude')
for d in log.dropouts:
    axes[0].axvline(d.timestamp/1e6, color='purple',
                    linewidth=1.5, linestyle='--', alpha=0.7)
axes[0].set_ylabel('Altitude (m)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Roll with flagged zones highlighted
axes[1].plot(df_attitude['time_s'], df_attitude['roll_deg'],
             color='tomato', linewidth=1, label='Roll')
axes[1].axhline( ROLL_LIMIT, color='black', linewidth=1, linestyle='--', alpha=0.5)
axes[1].axhline(-ROLL_LIMIT, color='black', linewidth=1, linestyle='--', alpha=0.5)
if len(roll_flags) > 0:
    axes[1].scatter(roll_flags['time_s'], roll_flags['roll_deg'],
                    color='red', s=20, zorder=5, label=f'Exceeded ±{ROLL_LIMIT}°')
axes[1].set_ylabel('Roll (deg)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Pitch with flagged zones highlighted
axes[2].plot(df_attitude['time_s'], df_attitude['pitch_deg'],
             color='seagreen', linewidth=1, label='Pitch')
axes[2].axhline( PITCH_LIMIT, color='black', linewidth=1, linestyle='--', alpha=0.5)
axes[2].axhline(-PITCH_LIMIT, color='black', linewidth=1, linestyle='--', alpha=0.5)
if len(pitch_flags) > 0:
    axes[2].scatter(pitch_flags['time_s'], pitch_flags['pitch_deg'],
                    color='red', s=20, zorder=5, label=f'Exceeded ±{PITCH_LIMIT}°')
axes[2].set_ylabel('Pitch (deg)')
axes[2].set_xlabel('Time (seconds)')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()

output_path = 'output/anomaly_report.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"Anomaly plot saved to: {output_path}")
plt.show()