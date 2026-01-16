import subprocess
import pandas as pd
from datetime import datetime, timedelta
import time

# --- Function to fetch logs from the last N seconds ---
def fetch_recent_logs(seconds=30):
    # Get time 'N seconds ago' in format Windows Event Viewer understands
    since_time = (datetime.now() - timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%S")

    # PowerShell command to fetch logs from the 'Security' log
    cmd = [
        "powershell",
        f"Get-WinEvent -FilterHashtable @{{LogName='Security'; StartTime='{since_time}'}} | "
        "Select-Object TimeCreated, Id, Message | ConvertTo-Json -Compress"
    ]

    # Run PowerShell command
    result = subprocess.run(cmd, capture_output=True, text=True)

    # Try to parse the JSON output into a DataFrame
    try:
        logs_df = pd.read_json(result.stdout)
        return logs_df
    except Exception as e:
        print("⚠️ No new logs or error occurred:", e)
        return pd.DataFrame()

# --- Main loop to continuously monitor logs every 30 seconds ---
if __name__ == "__main__":
    print("🟢 Real-Time Monitoring Started... (fetches every 30 seconds)\n")

    while True:
        # Fetch logs from the last 30 seconds
        logs = fetch_recent_logs(30)

        # If logs were found, show basic info
        if not logs.empty:
            print(f"✅ Found {len(logs)} new logs.")
            print(logs[["TimeCreated", "Id"]].head())  # show just time and event ID
        else:
            print("⏳ No new logs found.")

        # Wait 30 seconds before checking again
        time.sleep(30)
