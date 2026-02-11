import pandas as pd
import numpy as np

def generate_final_dataset(n=1200):
    np.random.seed(42)
    # 1. Mandatory & Advanced Features
    data = {
        'Nitrogen': np.random.uniform(20, 140, n),
        'Phosphorus': np.random.uniform(5, 145, n),
        'Potassium': np.random.uniform(5, 205, n),
        'pH': np.random.uniform(4.5, 9.0, n),
        'Rainfall': np.random.uniform(200, 1500, n),
        'Temperature': np.random.uniform(15, 45, n),
        'Humidity': np.random.uniform(30, 90, n),
        'Fertilizer': np.random.uniform(50, 300, n),
        'Pesticide': np.random.uniform(5, 25, n),
        'Irrigation': np.random.uniform(5, 50, n)
    }
    df = pd.DataFrame(data)
    
    # 2. Linear Regression Logic: Yield = f(Rain, Fertilizer, Nitrogen)
    df['Yield'] = (df['Rainfall'] * 0.004) + (df['Fertilizer'] * 0.015) + (df['Nitrogen'] * 0.02) + np.random.normal(0, 1, n)
    
    # 3. Logistic Regression Logic: Health (1: Healthy, 0: Unhealthy)
    # Healthy if pH is optimal (6-7.5) and Temperature is not extreme
    df['Health'] = ((df['pH'] >= 6.0) & (df['pH'] <= 7.5) & (df['Temperature'] < 38)).astype(int)
    
    # 4. KNN Logic: Suitability (0: Low, 1: Medium, 2: High)
    df['Suitability'] = pd.qcut(df['Yield'], 3, labels=[0, 1, 2]).astype(int)
    
    # 5. Save the file
    df.to_csv('agricultural_data.csv', index=False)
    print("Dataset 'agricultural_data.csv' generated successfully!")

if __name__ == "__main__":
    generate_final_dataset()