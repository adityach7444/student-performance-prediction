from pathlib import Path
import json, joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (r2_score, mean_absolute_error, mean_squared_error,
 accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
 ConfusionMatrixDisplay)

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"; OUT.mkdir(exist_ok=True)
FEATURES=["attendance","study_hours","previous_marks","assignment_score","sleep_hours","parental_support"]

def generate_data(n=1000, seed=42):
    rng=np.random.default_rng(seed)
    a=rng.uniform(35,100,n); h=rng.uniform(0,9,n); p=rng.uniform(20,98,n)
    ass=rng.uniform(10,100,n); sl=rng.uniform(3.5,10,n); par=rng.integers(0,4,n)
    score=.22*a+2.25*h+.30*p+.16*ass+1.05*sl+1.15*par-15+rng.normal(0,5.5,n)
    score=np.clip(score,0,100).round(2)
    return pd.DataFrame({"attendance":a.round(2),"study_hours":h.round(2),
      "previous_marks":p.round(2),"assignment_score":ass.round(2),
      "sleep_hours":sl.round(2),"parental_support":par,
      "final_score":score,"result":(score>=40).astype(int)})

def pipe(model):
    return Pipeline([("scaler",StandardScaler()),("model",model)])

def main():
    print("\\n=== STUDENT PERFORMANCE PREDICTION SYSTEM ===")
    df=generate_data(); df.to_csv(ROOT/"student_data.csv",index=False)
    print(f"Dataset: {len(df)} synthetic student records; missing values: {df.isna().sum().sum()}")
    X=df[FEATURES]; yr=df.final_score; yc=df.result
    Xtr,Xte,yrtr,yrte,yctr,ycte=train_test_split(X,yr,yc,test_size=.2,random_state=42,stratify=yc)

    regs={"Linear Regression":LinearRegression(),
      "Decision Tree":DecisionTreeRegressor(max_depth=5,random_state=42),
      "Random Forest":RandomForestRegressor(n_estimators=180,max_depth=8,min_samples_leaf=3,random_state=42,n_jobs=-1)}
    clfs={"Logistic Regression":LogisticRegression(max_iter=2000),
      "Decision Tree":DecisionTreeClassifier(max_depth=5,random_state=42),
      "Random Forest":RandomForestClassifier(n_estimators=180,max_depth=8,min_samples_leaf=3,random_state=42,n_jobs=-1)}
    rr={}; rm={}
    print("\\nREGRESSION RESULTS")
    for name,m in regs.items():
        model=pipe(m).fit(Xtr,yrtr); pred=model.predict(Xte); rm[name]=model
        rr[name]={"R2":round(r2_score(yrte,pred),4),"MAE":round(mean_absolute_error(yrte,pred),4),
                  "RMSE":round(float(np.sqrt(mean_squared_error(yrte,pred))),4)}
        print(name,rr[name])
    cr={}; cm={}; cp={}
    print("\\nCLASSIFICATION RESULTS")
    for name,m in clfs.items():
        model=pipe(m).fit(Xtr,yctr); pred=model.predict(Xte); cm[name]=model; cp[name]=pred
        cr[name]={"Accuracy":round(accuracy_score(ycte,pred),4),
          "Precision":round(precision_score(ycte,pred,zero_division=0),4),
          "Recall":round(recall_score(ycte,pred,zero_division=0),4),
          "F1-score":round(f1_score(ycte,pred,zero_division=0),4)}
        print(name,cr[name])
    best_r=max(rr,key=lambda k:rr[k]["R2"]); best_c=max(cr,key=lambda k:cr[k]["F1-score"])
    # Visual outputs
    plt.figure(figsize=(8,5)); plt.hist(df.final_score,bins=20,edgecolor="black")
    plt.title("Distribution of Final Scores"); plt.xlabel("Final score"); plt.ylabel("Students")
    plt.tight_layout(); plt.savefig(OUT/"score_distribution.png",dpi=150); plt.close()
    corr=df.corr(numeric_only=True)
    plt.figure(figsize=(8,6)); plt.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1); plt.colorbar()
    plt.xticks(range(len(corr)),corr.columns,rotation=45,ha="right"); plt.yticks(range(len(corr)),corr.columns)
    plt.title("Correlation Heatmap")
    for i in range(len(corr)):
        for j in range(len(corr)): plt.text(j,i,f"{corr.iloc[i,j]:.2f}",ha="center",va="center",fontsize=7)
    plt.tight_layout(); plt.savefig(OUT/"correlation_heatmap.png",dpi=150); plt.close()
    pred=rm[best_r].predict(Xte)
    plt.figure(figsize=(7,5)); plt.scatter(yrte,pred,alpha=.7); plt.plot([0,100],[0,100],"--")
    plt.xlabel("Actual score"); plt.ylabel("Predicted score"); plt.title("Actual vs Predicted - "+best_r)
    plt.tight_layout(); plt.savefig(OUT/"actual_vs_predicted.png",dpi=150); plt.close()
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,(name,pred) in zip(axs,cp.items()):
        ConfusionMatrixDisplay(confusion_matrix(ycte,pred,labels=[0,1]),display_labels=["Fail","Pass"]).plot(ax=ax,colorbar=False)
        ax.set_title(name,fontsize=8)
    plt.tight_layout(); plt.savefig(OUT/"confusion_matrices.png",dpi=150); plt.close()
    imp=pd.Series(rm["Random Forest"].named_steps["model"].feature_importances_,index=FEATURES).sort_values()
    plt.figure(figsize=(8,5)); imp.plot(kind="barh"); plt.title("Feature Importance - Random Forest")
    plt.tight_layout(); plt.savefig(OUT/"feature_importance.png",dpi=150); plt.close()
    joblib.dump(rm[best_r],OUT/"best_regression_model.joblib")
    joblib.dump(cm[best_c],OUT/"best_classification_model.joblib")
    summary={"dataset_rows":len(df),"train_rows":len(Xtr),"test_rows":len(Xte),
      "regression":rr,"classification":cr,"best_regression_model":best_r,
      "best_classification_model":best_c,"features":FEATURES,
      "note":"Synthetic dataset; results are for demonstration only."}
    (OUT/"results.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("\\nSaved dataset, model metrics, trained models and five charts.")
    print("Best models:",best_r,"and",best_c)
    print("Next command: python predict_demo.py")

if __name__=="__main__": main()
