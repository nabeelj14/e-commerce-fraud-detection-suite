# features.py
import pandas as pd
import numpy as np

def engineer_features(df):
    print("Engineering transactional velocity and ratio indicators...")
    # Clean, convert timestamps, and sort chronologically
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(by=['user_id', 'timestamp']).reset_index(drop=True)
    
    # Feature A: Amount Ratio (Current amount vs. User's typical median spending habit)
    user_medians = df.groupby('user_id')['amount'].transform('median')
    df['amount_ratio'] = df['amount'] / (user_medians + 0.001)
    
    # Feature B: Velocity (Count of how many purchases the user made in a rolling 1-hour window)
    df = df.set_index('timestamp')
    df['velocity_1h'] = (
        df.groupby('user_id')['amount']
        .rolling('1h')
        .count()
        .reset_index(level=0, drop=True)
    )
    df = df.reset_index()
    
    # Isolate independent variables (X) and target variable label (y)
    X = df[['amount', 'amount_ratio', 'velocity_1h']]
    y = df['is_fraud']
    
    return X, y