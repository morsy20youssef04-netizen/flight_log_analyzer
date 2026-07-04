# PX4 Flight Log Analyzer

A Python command-line tool for analyzing PX4 drone flight logs (.ulg format).
Parses real ULog binary files to produce a 3D flight path visualization,
time-series plots of attitude and altitude, and an automated anomaly detection report.

## Outputs

### 3D Flight Path
![3D Flight Path](output/flight_path_3d.png)

### Time Series Analysis
![Time Series](output/timeseries.png)

### Anomaly Detection Report
![Anomaly Detection](output/anomaly_report.png)

## Tech Stack

- **pyulog** — parses PX4 ULog binary flight log format
- **pandas** — structures raw topic data into DataFrames for analysis
- **numpy** — quaternion-to-Euler angle conversion for attitude data
- **matplotlib** — 3D path visualization and time-series plotting

## Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/flight_log_analyzer.git
cd flight_log_analyzer

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
py analyze.py data/your_flight.ulg
```

All outputs are saved automatically to the `output/` folder:
- `flight_path_3d.png` — 3D spatial path with start/end markers
- `timeseries.png` — altitude, roll, pitch, yaw over time
- `anomaly_report.png` — flagged attitude exceedances and dropout markers

## What the Anomaly Detection Checks

| Check | Threshold | What it catches |
|-------|-----------|-----------------|
| Roll exceedance | ±45° | Unrecoverable tilt |
| Pitch exceedance | ±30° | Extreme nose attitude |
| GPS quality | EPH > 10m | Poor position estimate |
| Altitude drops | >5m per sample | Sudden loss of altitude |
| Logging dropouts | Any | SD card write failures |

## Sample Results — Outdoor GPS Flight (9 min, 1.33 km, 253m altitude)

- **4 logging dropouts** detected, all post-landing
- **28 roll exceedances** flagged at t=543.8s, peak 134.4° (drone tip-over on landing)
- **3 pitch exceedances** at t=543.7s, peak 30.4° (same landing event)
- **GPS quality clean** throughout — EPH never exceeded 10m
- **No sudden altitude drops** during flight