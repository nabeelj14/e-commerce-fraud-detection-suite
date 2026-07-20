# train.py
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split, GridSearchCV  # Added GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Import your engineered feature engine from features.py
from features import engineer_features

def generate_mock_data():
    print("Generating synthetic transaction records...")
    np.random.seed(42)
    
    base_time = datetime(2026, 7, 18, 10, 0, 0)
    user_ids = [101, 102, 103, 104, 105] * 40  # 200 total transactions
    
    data = []
    for i, user in enumerate(user_ids):
        timestamp = base_time + timedelta(minutes=int(np.random.randint(5, 45) * i))
        amount = float(np.random.uniform(10, 100))
        is_fraud = 0
        
        # Inject anomalous high-velocity spending for User 101
        if user == 101 and i > 150:
            amount = float(np.random.uniform(800, 1500))
            timestamp = base_time + timedelta(minutes=15)
            is_fraud = 1
            
        data.append({
            'user_id': user,
            'timestamp': timestamp,
            'amount': amount,
            'is_fraud': is_fraud
        })
        
    return pd.DataFrame(data)

def export_feature_importance_plot(model, feature_names):
    """Generates and saves a clean horizontal bar chart of feature weights."""
    print("Generating feature importance visualization...")
    importances = model.feature_importances_
    
    indices = np.argsort(importances)
    sorted_names = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]
    
    plt.figure(figsize=(8, 4))
    plt.barh(sorted_names, sorted_importances, color='#3498db', edgecolor='#2980b9', height=0.6)
    
    plt.title("Random Forest - Feature Importance Weights", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Relative Importance Score", fontsize=11, labelpad=10)
    plt.xlim(0, max(importances) + 0.1)
    
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.tight_layout()
    
    output_filename = 'feature_importances.png'
    plt.savefig(output_filename, dpi=300)
    plt.close()
    print(f"SUCCESS: Visual asset exported as '{output_filename}'")

def run_pipeline():
    # 1. Gather raw data logs
    raw_df = generate_mock_data()
    
    # 2. Extract engineered matrices from the imported module
    X, y = engineer_features(raw_df)
    
    # 3. Stratified splitting to protect against data imbalance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 4. Define the hyperparameter search space grid
    param_grid = {
        'n_estimators': [10, 50, 100],
        'max_depth': [4, 6, 8],
        'min_samples_split': [2, 5]
    }
    
    # Base Estimator setup
    base_rf = RandomForestClassifier(
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    
    # 5. Initialize GridSearchCV with 5-fold cross-validation targeting f1-score
    print("Initiating Hyperparameter Optimization via GridSearchCV (5-Fold CV)...")
    grid_search = GridSearchCV(
        estimator=base_rf,
        param_grid=param_grid,
        cv=5,
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    
    # Execute the cross-validated grid search on training data
    grid_search.fit(X_train, y_train)
    
    # Extract the mathematically optimal estimator configuration found
    best_model = grid_search.best_estimator_
    print(f"\nOPTIMIZATION COMPLETE. Best Parameters Found:")
    print(f" -> max_depth: {grid_search.best_params_['max_depth']}")
    print(f" -> n_estimators: {grid_search.best_params_['n_estimators']}")
    print(f" -> min_samples_split: {grid_search.best_params_['min_samples_split']}")
    
    # 6. Export optimized model weights to disk for your UI to ingest instantly
    print("\nSaving optimized model weights to disk as 'fraud_model.pkl'...")
    joblib.dump(best_model, 'fraud_model.pkl')
    
    # 7. Generate and save the Matplotlib chart using the optimized model
    export_feature_importance_plot(best_model, X.columns.tolist())
    
    # 8. Output Performance Diagnostics from test evaluation
    y_pred = best_model.predict(X_test)
    print("\n================ METRICS REPORT ================")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    print("============== CONFUSION MATRIX ==============")
    print(confusion_matrix(y_test, y_pred))
    
    print("\n============= FEATURE IMPORTANCES =============")
    for name, importance in sorted(zip(X.columns, best_model.feature_importances_), key=lambda x: x[1], reverse=True):
        print(f"{name:<15}: {importance:.4f}")

if __name__ == "__main__":
    run_pipeline()