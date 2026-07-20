# main.py
import os
from train import run_pipeline

def main():
    print("==============================================")
    print("STARTING E-COMMERCE FRAUD DETECTION PIPELINE")
    print("==============================================")
    
    # Trigger the modular training pipeline and file save steps
    run_pipeline()
    
    print("\n==============================================")
    print("CHECKING ARTIFACTS...")
    if os.path.exists('fraud_model.pkl'):
        print("SUCCESS: 'fraud_model.pkl' generated perfectly.")
        print("You can now safely run: python dashboard.py")
    else:
        print("WARNING: Model artifact was not found. Check system permissions.")
    print("==============================================")

if __name__ == "__main__":
    main()