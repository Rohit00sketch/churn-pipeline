import pandas as pd
import xgboost as xgb
import joblib
from sklearn.model_selection import train_test_split

def feature_engineering():
    print("Engineering features from logs...")
    logs = pd.read_csv('data/raw_logs.csv')
    targets = pd.read_csv('data/targets.csv')
    
    logs['timestamp'] = pd.to_datetime(logs['timestamp'])
    
    # Aggregate features per user
    features = logs.groupby('user_id').agg(
        total_logins=('event_type', lambda x: (x == 'login').sum()),
        total_tickets=('event_type', lambda x: (x == 'support_ticket').sum()),
        last_active=('timestamp', 'max')
    ).reset_index()
    
    # Calculate "Days Since Last Active" (Crucial feature)
    snapshot_date = logs['timestamp'].max()
    features['days_since_active'] = (snapshot_date - features['last_active']).dt.days
    features = features.drop(columns=['last_active'])
    
    # Merge with target
    full_df = pd.merge(features, targets, on='user_id')
    return full_df

def train():
    df = feature_engineering()
    X = df.drop(columns=['user_id', 'churn'])
    y = df['churn']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train XGBoost
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    model.fit(X_train, y_train)
    
    # Save artifacts
    joblib.dump(model, 'model.pkl')
    # Save the feature names to ensure order during inference
    joblib.dump(X.columns.tolist(), 'features.pkl') 
    
    print("Model trained and saved.")

if __name__ == "__main__":
    train()