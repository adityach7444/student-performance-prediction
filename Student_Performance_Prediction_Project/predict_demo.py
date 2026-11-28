from pathlib import Path
import joblib, pandas as pd, numpy as np

ROOT=Path(__file__).resolve().parent; OUT=ROOT/"outputs"
FEATURES=["attendance","study_hours","previous_marks","assignment_score","sleep_hours","parental_support"]

def ask(label,default,lo,hi,integer=False):
    while True:
        s=input(f"{label} [{default}]: ").strip()
        if not s: return default
        try:
            v=int(s) if integer else float(s)
            if lo<=v<=hi: return v
        except ValueError: pass
        print(f"Enter a valid value from {lo} to {hi}.")

def main():
    rp=OUT/"best_regression_model.joblib"; cp=OUT/"best_classification_model.joblib"
    if not rp.exists() or not cp.exists():
        print("Models missing. Run: python ml_run.py"); return
    reg=joblib.load(rp); clf=joblib.load(cp)
    print("\\n=== NEW STUDENT PREDICTION ===")
    print("Press Enter to use the sample values.")
    row={"attendance":ask("Attendance %",85,35,100),
      "study_hours":ask("Daily study hours",4,0,9),
      "previous_marks":ask("Previous marks",70,20,98),
      "assignment_score":ask("Assignment score",75,10,100),
      "sleep_hours":ask("Sleep hours",7,3.5,10),
      "parental_support":ask("Parental support (0 none, 1 low, 2 medium, 3 high)",2,0,3,True)}
    X=pd.DataFrame([row],columns=FEATURES)
    score=float(np.clip(reg.predict(X)[0],0,100)); result=int(clf.predict(X)[0])
    prob=float(clf.predict_proba(X)[0][1])
    print("\\nPredicted final score:",round(score,2),"/ 100")
    print("Predicted result:", "PASS" if result else "FAIL")
    print("Pass probability:",round(prob*100,2),"%")
    print("\\nNote: Educational demonstration using synthetic data only.")

if __name__=="__main__": main()
