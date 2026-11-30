from pathlib import Path
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,classification_report
from src.simulator import make_readings
ROOT=Path(__file__).parent; out=ROOT/"output"; out.mkdir(exist_ok=True)
df=make_readings(800,42); X=df[["temperature_c","vibration_mm_s"]]; y=df["needs_inspection"]
xtr,xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
model=RandomForestClassifier(n_estimators=120,random_state=42,class_weight="balanced"); model.fit(xtr,ytr)
pred=model.predict(xte)
metrics={"accuracy":round(float(accuracy_score(yte,pred)),4),"report":classification_report(yte,pred,output_dict=True,zero_division=0)}
(out/"model_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
result=xte.copy(); result["actual_needs_inspection"]=yte.values; result["predicted_needs_inspection"]=pred
result.to_csv(out/"predictions.csv",index=False); print("Test accuracy:",metrics["accuracy"])
