import pandas as pd
import sqlite3

# Connect to the database
conn = sqlite3.connect('churn_risk.db')

# Read the table
df = pd.read_sql("SELECT * FROM high_risk_users", conn)

# Show the top 5 risky users
print("\n--- 🚨 HIGH RISK USERS 🚨 ---")
print(df.head(5))
print("\nTotal Risky Users Found:", len(df))