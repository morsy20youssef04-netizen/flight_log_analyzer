from pyulog import ULog
import pandas as pd
import numpy as np
# Load the ULog file
log = ULog('data/sample_flight.ulg')
# Extract the vehicle_local_position topic
pos_data = log.get_dataset('vehicle_local_position').data
# Convert to pandas DataFrame
df_position = pd.DataFrame(pos_data)
# Show what we extracted
print("=== Flight Position Data ===")
print(f"Total data points recorded: {len(df_position)}")
print(f"\nColumns in this topic:")
print(list(df_position.columns))
print(f"\nFirst 5 rows of data:")
print(df_position.head())
print(f"\nBasic statistics for x, y, z:")
print(df_position[['x', 'y', 'z']].describe())
print(f"\nAll column names one by one:")
for col in df_position.columns:
    print(f"  {col}: min={df_position[col].min():.4f}, max={df_position[col].max():.4f}")
    # Extract attitude topic
att_data = log.get_dataset('vehicle_attitude').data
df_attitude = pd.DataFrame(att_data)

# PX4 logs orientation as quaternions to avoid gimbal lock
# q[0]=w, q[1]=x, q[2]=y, q[3]=z
q0 = df_attitude['q[0]']
q1 = df_attitude['q[1]']
q2 = df_attitude['q[2]']
q3 = df_attitude['q[3]']

df_attitude['roll_rad']  = np.arctan2(2*(q0*q1 + q2*q3), 1 - 2*(q1**2 + q2**2))
df_attitude['pitch_rad'] = np.arcsin( 2*(q0*q2 - q3*q1))
df_attitude['yaw_rad']   = np.arctan2(2*(q0*q3 + q1*q2), 1 - 2*(q2**2 + q3**2))

# Convert to degrees for readability
df_attitude['roll_deg']  = np.degrees(df_attitude['roll_rad'])
df_attitude['pitch_deg'] = np.degrees(df_attitude['pitch_rad'])
df_attitude['yaw_deg']   = np.degrees(df_attitude['yaw_rad'])

print("\n=== Attitude Data ===")
print(f"Total data points: {len(df_attitude)}")
print(f"Roll  range: {df_attitude['roll_deg'].min():.2f}° to {df_attitude['roll_deg'].max():.2f}°")
print(f"Pitch range: {df_attitude['pitch_deg'].min():.2f}° to {df_attitude['pitch_deg'].max():.2f}°")
print(f"Yaw   range: {df_attitude['yaw_deg'].min():.2f}° to {df_attitude['yaw_deg'].max():.2f}°")

# Extract raw IMU data
sens_data = log.get_dataset('sensor_combined').data
df_sensors = pd.DataFrame(sens_data)

print("\n=== Raw Sensor Data (IMU) ===")
print(f"Total data points: {len(df_sensors)}")
print(f"Columns: {list(df_sensors.columns)}")

# Log dropout count from flight
print("\n=== Logging Dropouts ===")
print(f"Dropouts detected: {len(log.dropouts)}")

print("\n--- Extraction complete ---")
print(f"  df_position : {len(df_position)} rows")
print(f"  df_attitude : {len(df_attitude)} rows")
print(f"  df_sensors  : {len(df_sensors)} rows")