import argparse
import logging
import sys
import time
from typing import Dict, List
import warnings

import pandas as pd
import numpy as np
import pyodbc
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Suppress sklearn warnings about feature names (cleaner logs)
warnings.filterwarnings('ignore')

# -------------------------------------------------------------------------
# LOGGING SETUP
# -------------------------------------------------------------------------
# FIX: Added encoding='utf-8' to FileHandler to prevent file write errors
# FIX: Removed StreamHandler encoding reliance by removing emojis from text
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# 1. File Handler (Saves to disk)
file_handler = logging.FileHandler("sql_anomaly.log", encoding='utf-8')
file_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
logger.addHandler(file_handler)

# 2. Console Handler (Prints to screen)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
logger.addHandler(console_handler)

class SQLAnomalyDetector:
    def __init__(self, server: str, database: str, simulation: bool = False):
        self.server = server
        self.database = database
        self.simulation = simulation
        self.features = ['CXPACKET', 'PAGEIOLATCH_SH', 'SOS_SCHEDULER_YIELD', 'LCK_M_X']
        self.model = None
        self.scaler = None
        
        # Connection string for SQL Server Authentication or Windows Auth
        self.conn_str = (
            f'DRIVER={{ODBC Driver 17 for SQL Server}};'
            f'SERVER={self.server};DATABASE={self.database};Trusted_Connection=yes;'
        )

    def _get_connection(self):
        """Creates a database connection with error handling."""
        if self.simulation:
            return None
        try:
            return pyodbc.connect(self.conn_str)
        except pyodbc.Error as e:
            logger.error(f"[CONNECTION ERROR] Database Connection Failed: {e}")
            raise

    def fetch_training_data(self) -> pd.DataFrame:
        """Loads historical data to train the AI."""
        if self.simulation:
            logger.info("[SIMULATION] Generating synthetic history.")
            return self._generate_dummy_history()

        query = """
        SELECT TOP 2000 CXPACKET, PAGEIOLATCH_SH, SOS_SCHEDULER_YIELD, LCK_M_X 
        FROM dbo.WaitStatsHistory 
        ORDER BY LogDate DESC
        """
        try:
            with self._get_connection() as conn:
                logger.info("[DATA LOAD] Fetching training history from SQL Server...")
                df = pd.read_sql(query, conn)
                if df.empty:
                    logger.warning("[WARNING] History table is empty. Model cannot train properly.")
                return df
        except Exception as e:
            logger.error(f"[DATA ERROR] Error fetching history: {e}")
            return pd.DataFrame()

    def _generate_dummy_history(self, n_samples=1000) -> pd.DataFrame:
        np.random.seed(42)
        data = {
            'CXPACKET': np.random.normal(50, 10, n_samples),
            'PAGEIOLATCH_SH': np.random.normal(20, 5, n_samples),
            'SOS_SCHEDULER_YIELD': np.random.normal(30, 8, n_samples),
            'LCK_M_X': np.random.exponential(5, n_samples)
        }
        # Inject some "normal" high load events
        indices = np.random.choice(n_samples, int(n_samples * 0.1), replace=False)
        data['PAGEIOLATCH_SH'][indices] += 200
        return pd.DataFrame(data)

    def train(self):
        """Trains the Isolation Forest model."""
        df = self.fetch_training_data()
        if df.empty:
            logger.error("[ERROR] No training data available. Aborting.")
            return False

        try:
            X = df[self.features]
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)

            # contamination=0.05 means we assume 5% of history was 'noise/anomalies'
            self.model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
            self.model.fit(X_scaled)
            logger.info("[TRAINING] Model successfully trained and baseline established.")
            return True
        except Exception as e:
            logger.error(f"[TRAINING ERROR] Error during training: {e}")
            return False

    def get_live_snapshot(self) -> pd.DataFrame:
        """Captures a 10-second delta of wait stats."""
        if self.simulation:
            # Simulate a specific anomaly
            return pd.DataFrame({
                'CXPACKET': [60], 'PAGEIOLATCH_SH': [25], 
                'SOS_SCHEDULER_YIELD': [800], 'LCK_M_X': [500]
            })

        try:
            with self._get_connection() as conn:
                logger.info("[MEASURING] Taking 10-second sample...")
                
                # Snapshot A
                sql = f"SELECT wait_type, wait_time_ms FROM sys.dm_os_wait_stats WHERE wait_type IN ({','.join(["'"+f+"'" for f in self.features])})"
                df_a = pd.read_sql(sql, conn).set_index('wait_type')
                
                time.sleep(10)
                
                # Snapshot B
                df_b = pd.read_sql(sql, conn).set_index('wait_type')

                # Calculate Delta
                delta = {}
                for feature in self.features:
                    val_a = df_a.at[feature, 'wait_time_ms'] if feature in df_a.index else 0
                    val_b = df_b.at[feature, 'wait_time_ms'] if feature in df_b.index else 0
                    # Ensure no negative numbers if server restarted
                    delta[feature] = [max(0, val_b - val_a)]
                
                return pd.DataFrame(delta)

        except Exception as e:
            logger.error(f"[SNAPSHOT ERROR] Error capturing snapshot: {e}")
            return pd.DataFrame()

    def detect(self):
        """Analyzes current server state against the model."""
        if self.model is None:
            logger.error("Model is not trained.")
            return

        df_current = self.get_live_snapshot()
        if df_current.empty:
            return

        X_scaled = self.scaler.transform(df_current[self.features])
        prediction = self.model.predict(X_scaled)[0] # -1 = Anomaly, 1 = Normal
        score = self.model.decision_function(X_scaled)[0] # Lower score = More anomalous

        if prediction == -1:
            logger.warning(f"!!! ANOMALY DETECTED (Score: {score:.4f})")
            logger.warning(f"Stats: {df_current.to_dict(orient='records')[0]}")
        else:
            logger.info(f"STATUS NORMAL (Score: {score:.4f})")

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="SQL Server AI Anomaly Detector")
    parser.add_argument("--server", required=True, help="SQL Server Instance Name")
    parser.add_argument("--database", default="DBA_Tools", help="Database name (default: DBA_Tools)")
    parser.add_argument("--simulation", action="store_true", help="Run in simulation mode (no DB required)")
    parser.add_argument("--loop", action="store_true", help="Run continuously every 60 seconds")
    
    args = parser.parse_args()

    # Initialize
    detector = SQLAnomalyDetector(args.server, args.database, args.simulation)
    
    # Train (Once at startup)
    if not detector.train():
        sys.exit(1)

    # Detect
    if args.loop:
        logger.info("[START] Continuous Monitoring Loop (Ctrl+C to stop)...")
        try:
            while True:
                detector.detect()
                time.sleep(60) # Wait 60s before next check
        except KeyboardInterrupt:
            logger.info("[STOP] Monitoring stopped by user.")
    else:
        detector.detect()

if __name__ == "__main__":
    main()