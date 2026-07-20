# dashboard.py
import customtkinter as ctk
import pandas as pd
import joblib
import os
from tkinter import filedialog, messagebox

# Set modern dark visual theme
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class AdvancedFraudDashboard(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        # Configure Window
        self.title("Enterprise Fraud Analytics Suite")
        self.geometry("600x650")
        self.resizable(False, False)
        
        # Load the saved Random Forest Model
        if os.path.exists('fraud_model.pkl'):
            self.model = joblib.load('fraud_model.pkl')
        else:
            self.model = None
            messagebox.showerror("Artifact Error", "fraud_model.pkl not found! Run main.py first.")

        # ---- UI LAYOUT ----
        self.title_label = ctk.CTkLabel(
            self, text="FRAUD DETECTION CONTROL CENTER", 
            font=ctk.CTkFont(size=22, weight="bold")
        )
        self.title_label.pack(pady=15)
        
        # Create Tabs for Single vs Bulk processing
        self.tabview = ctk.CTkTabview(self, width=560, height=550)
        self.tabview.pack(padx=20, pady=10, fill="both", expand=True)
        
        self.tab_single = self.tabview.add("Real-Time Simulator")
        self.tab_bulk = self.tabview.add("Bulk Batch Processing")
        
        self.setup_single_inference_tab()
        self.setup_bulk_processing_tab()

    def setup_single_inference_tab(self):
        # Slider 1: Transaction Amount
        self.amt_label = ctk.CTkLabel(self.tab_single, text="Transaction Amount ($): 50", font=ctk.CTkFont(size=13))
        self.amt_label.pack(pady=(15, 2))
        self.amt_slider = ctk.CTkSlider(self.tab_single, from_=10, to=1500, command=self.update_amt)
        self.amt_slider.set(50)
        self.amt_slider.pack(pady=5, padx=40, fill="x")
        
        # Slider 2: Amount Ratio
        self.ratio_label = ctk.CTkLabel(self.tab_single, text="Amount Ratio (vs Median): 1.0x", font=ctk.CTkFont(size=13))
        self.ratio_label.pack(pady=10)
        self.ratio_slider = ctk.CTkSlider(self.tab_single, from_=0.5, to=20.0, command=self.update_ratio)
        self.ratio_slider.set(1.0)
        self.ratio_slider.pack(pady=5, padx=40, fill="x")
        
        # Slider 3: Velocity 1h
        self.vel_label = ctk.CTkLabel(self.tab_single, text="Transactions in Last Hour: 1", font=ctk.CTkFont(size=13))
        self.vel_label.pack(pady=10)
        self.vel_slider = ctk.CTkSlider(self.tab_single, from_=1, to=15, number_of_steps=14, command=self.update_vel)
        self.vel_slider.set(1)
        self.vel_slider.pack(pady=5, padx=40, fill="x")
        
        # Predict Button
        self.predict_btn = ctk.CTkButton(
            self.tab_single, text="Run Real-Time Risk Evaluation", 
            font=ctk.CTkFont(size=14, weight="bold"),
            height=40,
            command=self.calculate_risk
        )
        self.predict_btn.pack(pady=25)
        
        # Output Display Card
        self.result_card = ctk.CTkFrame(self.tab_single, fg_color="#2c3e50")
        self.result_card.pack(pady=10, padx=40, fill="x")
        
        self.result_label = ctk.CTkLabel(
            self.result_card, text="System Armed. Awaiting Parameters...", 
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color="#ecf0f1"
        )
        self.result_label.pack(pady=25)

    def setup_bulk_processing_tab(self):
        # Description
        self.bulk_desc = ctk.CTkLabel(
            self.tab_bulk, 
            text="Upload raw logs (.csv) containing transaction attributes.\nThe pipeline will append risks assessments automatically.",
            justify="center", font=ctk.CTkFont(size=13)
        )
        self.bulk_desc.pack(pady=20)
        
        # Upload Button
        self.upload_btn = ctk.CTkButton(
            self.tab_bulk, text="Select CSV Log File", 
            fg_color="#16a085", hover_color="#1abc9c",
            command=self.process_bulk_csv
        )
        self.upload_btn.pack(pady=10)
        
        # Status Label
        self.bulk_status = ctk.CTkLabel(self.tab_bulk, text="No file selected.", font=ctk.CTkFont(slant="italic"))
        self.bulk_status.pack(pady=10)
        
        # Export Button (Initially hidden/disabled)
        self.export_btn = ctk.CTkButton(
            self.tab_bulk, text="Export Annotated Results", 
            state="disabled", fg_color="#2980b9",
            command=self.export_bulk_results
        )
        self.export_btn.pack(pady=20)
        
        self.bulk_df_results = None

    # ---- UPSTREAM CONTROL UPDATERS ----
    def update_amt(self, value):
        self.amt_label.configure(text=f"Transaction Amount ($): {int(value)}")
        
    def update_ratio(self, value):
        self.ratio_label.configure(text=f"Amount Ratio (vs Median): {value:.1f}x")
        
    def update_vel(self, value):
        self.vel_label.configure(text=f"Transactions in Last Hour: {int(value)}")

    # ---- SINGLE INFERENCE LOGIC ----
    def calculate_risk(self):
        if not self.model: return
        
        input_data = pd.DataFrame([{
            'amount': self.amt_slider.get(),
            'amount_ratio': self.ratio_slider.get(),
            'velocity_1h': self.vel_slider.get()
        }])
        
        prob = self.model.predict_proba(input_data)[0][1]
        prob_pct = prob * 100
        
        if prob_pct < 30:
            status, color = "CLEARED (Low Risk)", "#2ecc71"
        elif prob_pct < 70:
            status, color = "REVIEW REQUIRED (Medium Risk)", "#f39c12"
        else:
            status, color = "FRAUD ALERT (High Risk)", "#e74c3c"
            
        self.result_label.configure(
            text=f"Status: {status}\nFraud Probability: {prob_pct:.1f}%",
            text_color=color
        )

    # ---- BATCH PROCESSING LOGIC ----
    def process_bulk_csv(self):
        if not self.model: return
        
        file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if not file_path: return
        
        try:
            df = pd.read_csv(file_path)
            
            # Verify columns match training features
            required_cols = ['amount', 'amount_ratio', 'velocity_1h']
            if not all(col in df.columns for col in required_cols):
                messagebox.showerror("Schema Error", f"CSV must contain headers: {required_cols}")
                return
            
            # Execute batch model predictions
            features = df[required_cols]
            df['fraud_probability_%'] = self.model.predict_proba(features)[:, 1] * 100
            df['fraud_prediction'] = self.model.predict(features)
            df['risk_status'] = df['fraud_probability_%'].apply(
                lambda x: "LOW" if x < 30 else ("MEDIUM" if x < 70 else "HIGH")
            )
            
            self.bulk_df_results = df
            self.bulk_status.configure(
                text=f"Successfully processed {len(df)} transactions!\nReady for file export.",
                text_color="#2ecc71"
            )
            self.export_btn.configure(state="normal")
            
        except Exception as e:
            messagebox.showerror("Parsing Error", f"Could not process file:\n{str(e)}")

    def export_bulk_results(self):
        if self.bulk_df_results is None: return
        
        save_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv")],
            initialfile="fraud_audit_report.csv"
        )
        if not save_path: return
        
        self.bulk_df_results.to_csv(save_path, index=False)
        messagebox.showinfo("Export Success", f"Audit report successfully saved to:\n{save_path}")

if __name__ == "__main__":
    app = AdvancedFraudDashboard()
    app.mainloop()