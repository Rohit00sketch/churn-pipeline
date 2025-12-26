import pandas as pd
import numpy as np
from faker import Faker
import random
from datetime import datetime, timedelta

fake = Faker()

def generate_event_logs(n_users=1000, days=30):
    print("Generating raw event logs...")
    data = []
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    
    user_ids = [fake.uuid4() for _ in range(n_users)]
    
    for uid in user_ids:
        # Simulate user behavior profiles
        is_churner = random.random() < 0.15 # 15% churn rate
        activity_level = 0.2 if is_churner else 0.8
        
        # Generate events
        current = start_date
        while current < end_date:
            if random.random() < activity_level:
                event_type = random.choice(['login', 'view_feature', 'purchase'])
                data.append([uid, current, event_type])
            
            # Support tickets (churners have more issues)
            if random.random() < (0.05 if is_churner else 0.01):
                data.append([uid, current, 'support_ticket'])
                
            current += timedelta(hours=random.randint(4, 48))

    df_logs = pd.DataFrame(data, columns=['user_id', 'timestamp', 'event_type'])
    
    # Save raw logs (simulating a Data Lake)
    df_logs.to_csv('data/raw_logs.csv', index=False)
    
    # Create Ground Truth (Target Variable) for training
    # In reality, this comes from a separate subscription table
    churn_labels = pd.DataFrame({'user_id': user_ids})
    # Logic: If no login in last 7 days = Churned
    last_logins = df_logs[df_logs['event_type'] == 'login'].groupby('user_id')['timestamp'].max()
    cutoff = end_date - timedelta(days=7)
    
    churn_labels['churn'] = churn_labels['user_id'].apply(
        lambda x: 1 if x not in last_logins.index or last_logins[x] < cutoff else 0
    )
    
    churn_labels.to_csv('data/targets.csv', index=False)
    print(f"Generated {len(df_logs)} events for {n_users} users.")

if __name__ == "__main__":
    import os
    os.makedirs('data', exist_ok=True)
    generate_event_logs()