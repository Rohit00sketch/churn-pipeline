import pandas as pd
import xgboost as xgb
import shap
import joblib
import sqlite3
from sqlalchemy import create_engine

def run_batch_job():
    print("Starting Monthly Churn Prediction Batch...")
    
    # 1. Load Artifacts
    model = joblib.load('model.pkl')
    feature_names = joblib.load('features.pkl')
    
    # 2. Simulating "New Data" (In reality, you'd fetch last 30 days logs)
    # We will reuse the data generation logic for demo purposes
    # Assume we already have a 'current_month_features.csv' generated
    # For this demo, let's just regenerate the feature set 
    from train_model import feature_engineering
    df_new = feature_engineering() # In prod, this would be new data only
    
    X_new = df_new[feature_names]
    user_ids = df_new['user_id']
    
    # 3. Predict Probability
    probs = model.predict_proba(X_new)[:, 1]
    
    # 4. SHAP Explanations (The "Why")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_new)
    
    # 5. Filter High Risk Customers (> 70% probability)
    results = []
    for i, prob in enumerate(probs):
        if prob > 0.7:
            # Find top reason
            top_feature_idx = np.argmax(np.abs(shap_values[i]))
            top_reason = feature_names[top_feature_idx]
            
            results.append({
                'user_id': user_ids.iloc[i],
                'churn_probability': float(prob),
                'top_risk_factor': top_reason,
                'prediction_date': pd.Timestamp.now()
            })
            
    # 6. Push to SQL Database
    if results:
        results_df = pd.DataFrame(results)
        
        # Connect to SQLite (or Postgres in real life)
        engine = create_engine('sqlite:///churn_risk.db')
        results_df.to_sql('high_risk_users', engine, if_exists='append', index=False)
        print(f"SUCCESS: {len(results)} high-risk users pushed to DB.")
    else:
        print("No high-risk users found.")

if __name__ == "__main__":
    import numpy as np
    run_batch_job()