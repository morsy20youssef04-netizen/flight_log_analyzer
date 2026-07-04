import argparse
import sys
import os
from pyulog import ULog
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
def load_log(filepath):
    if not os.path.exists(filepath):
        print(f"Error: file not found — {filepath}")
        sys.exit(1)
    print(f"Loading: {filepath}")
    return ULog(filepath)


def extract_position(log):
    pos_data = log.get_dataset('vehicle_local_position').data
    df = pd.DataFrame(pos_data)
    t0 = df['timestamp'].iloc[0]
    df['time_s'] = (df['timestamp'] - t0) / 1e6
    df['alt'] = -df['z']
    return df


def extract_attitude(log, t0_ref):
    att_data = log.get_dataset('vehicle_attitude').data
    df = pd.DataFrame(att_data)
    df['time_s'] = (df['timestamp'] - t0_ref) / 1e6
    q0, q1, q2, q3 = df['q[0]'], df['q[1]'], df['q[2]'], df['q[3]']
    df['roll_deg']  = np.degrees(np.arctan2(2*(q0*q1 + q2*q3), 1 - 2*(q1**2 + q2**2)))
    df['pitch_deg'] = np.degrees(np.arcsin( 2*(q0*q2 - q3*q1)))
    df['yaw_deg']   = np.degrees(np.arctan2(2*(q0*q3 + q1*q2), 1 - 2*(q2**2 + q3**2)))
    return df
def plot_3d_path(df_position, output_dir):
    print("Generating 3D flight path...")
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    x = df_position['x'].values
    y = df_position['y'].values
    z = df_position['alt'].values
    ax.plot(x, y, z, color='royalblue', linewidth=1.5, label='Flight path')
    ax.scatter(x[0],  y[0],  z[0],  color='green', s=80, zorder=5, label='Start')
    ax.scatter(x[-1], y[-1], z[-1], color='red',   s=80, zorder=5, label='End')
    ax.set_xlabel('X — East (m)')
    ax.set_ylabel('Y — North (m)')
    ax.set_zlabel('Altitude (m)')
    ax.set_title('PX4 Drone Flight Path — 3D Visualization')
    ax.legend()
    path = os.path.join(output_dir, 'flight_path_3d.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_timeseries(df_position, df_attitude, output_dir):
    print("Generating time series plots...")
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    fig.suptitle('PX4 Flight — Time Series Analysis', fontsize=14)
    axes[0].plot(df_position['time_s'], df_position['alt'], color='royalblue', linewidth=1)
    axes[0].set_ylabel('Altitude (m)')
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(df_attitude['time_s'], df_attitude['roll_deg'], color='tomato', linewidth=1)
    axes[1].set_ylabel('Roll (deg)')
    axes[1].axhline(0, color='black', linewidth=0.5, linestyle='--')
    axes[1].grid(True, alpha=0.3)
    axes[2].plot(df_attitude['time_s'], df_attitude['pitch_deg'], color='seagreen', linewidth=1)
    axes[2].set_ylabel('Pitch (deg)')
    axes[2].axhline(0, color='black', linewidth=0.5, linestyle='--')
    axes[2].grid(True, alpha=0.3)
    axes[3].plot(df_attitude['time_s'], df_attitude['yaw_deg'], color='darkorange', linewidth=1)
    axes[3].set_ylabel('Yaw (deg)')
    axes[3].set_xlabel('Time (seconds)')
    axes[3].grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, 'timeseries.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")
def detect_anomalies(log, df_position, df_attitude, output_dir):
    print("Running anomaly detection...")
    ROLL_LIMIT  = 45.0
    PITCH_LIMIT = 30.0
    EPH_LIMIT   = 10.0
    ALT_DROP    = -5.0

    print("\n" + "=" * 45)
    print("         FLIGHT ANOMALY REPORT")
    print("=" * 45)

    dropout_count = len(log.dropouts)
    print(f"\n[1] Logging Dropouts: {dropout_count} detected")
    for i, d in enumerate(log.dropouts):
        print(f"    └─ Dropout {i+1}: {d.duration}ms at t={d.timestamp/1e6:.1f}s")

    roll_flags  = df_attitude[df_attitude['roll_deg'].abs()  > ROLL_LIMIT]
    pitch_flags = df_attitude[df_attitude['pitch_deg'].abs() > PITCH_LIMIT]
    gps_flags   = df_position[df_position['eph'] > EPH_LIMIT]
    df_position['alt_diff'] = df_position['alt'].diff()
    alt_flags   = df_position[df_position['alt_diff'] < ALT_DROP]

    print(f"\n[2] Roll  > ±{ROLL_LIMIT}°:  {len(roll_flags)} points flagged")
    if len(roll_flags) > 0:
        print(f"    └─ Max: {df_attitude['roll_deg'].abs().max():.1f}° at t={roll_flags['time_s'].iloc[0]:.1f}s")

    print(f"\n[3] Pitch > ±{PITCH_LIMIT}°: {len(pitch_flags)} points flagged")
    if len(pitch_flags) > 0:
        print(f"    └─ Max: {df_attitude['pitch_deg'].abs().max():.1f}° at t={pitch_flags['time_s'].iloc[0]:.1f}s")

    print(f"\n[4] GPS EPH > {EPH_LIMIT}m: {len(gps_flags)} points flagged")
    print(f"\n[5] Altitude drops > {abs(ALT_DROP)}m: {len(alt_flags)} detected")
    print("\n" + "=" * 45)

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    fig.suptitle('Flight Anomaly Detection', fontsize=14)
    axes[0].plot(df_position['time_s'], df_position['alt'],
                 color='royalblue', linewidth=1, label='Altitude')
    for d in log.dropouts:
        axes[0].axvline(d.timestamp/1e6, color='purple',
                        linewidth=1.5, linestyle='--', alpha=0.7)
    axes[0].set_ylabel('Altitude (m)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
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
    path = os.path.join(output_dir, 'anomaly_report.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Anomaly plot saved to: {path}")
def main():
    parser = argparse.ArgumentParser(
        description='PX4 Flight Log Analyzer — 3D path, time series, anomaly detection'
    )
    parser.add_argument('logfile', help='Path to .ulg log file')
    args = parser.parse_args()

    os.makedirs('output', exist_ok=True)

    log         = load_log(args.logfile)
    df_position = extract_position(log)
    t0          = df_position['timestamp'].iloc[0]
    df_attitude = extract_attitude(log, t0)

    plot_3d_path(df_position, 'output')
    plot_timeseries(df_position, df_attitude, 'output')
    detect_anomalies(log, df_position, df_attitude, 'output')

    print("\nAnalysis complete. All outputs saved to output/")


if __name__ == '__main__':
    main()