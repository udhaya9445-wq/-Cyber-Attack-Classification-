import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path
from src.preprocessing import align_features
from src.risk_scoring import risk_for

ROOT=Path(__file__).resolve().parent
ARTIFACT=ROOT/"models"/"intrusion_detection_pipeline.joblib"
st.set_page_config(page_title="Network Intrusion Detection",page_icon="🛡️",layout="wide")
st.title("🛡️ Intelligent Network Intrusion Detection")
st.caption("Multiclass classification of Normal Traffic, DoS, DDoS, Port Scanning, Brute Force, Web Attacks and Bots")

@st.cache_resource
def load_artifact(): return joblib.load(ARTIFACT)
if not ARTIFACT.exists():
    st.error("Trained model not found. Run: python -m src.train_model")
    st.stop()
a=load_artifact(); model=a["model"]; prep=a["preprocessor"]; enc=a["label_encoder"]; features=a["feature_names"]

def predict(frame):
    X=align_features(frame,features); Xt=prep.transform(X); ids=model.predict(Xt); labels=enc.inverse_transform(ids)
    out=frame.copy(); out["Predicted Attack"]=labels
    risks=[risk_for(x) for x in labels]; out["Risk Level"]=[r["risk_level"] for r in risks]; out["Risk Score"]=[r["risk_score"] for r in risks]
    if hasattr(model,"predict_proba"): out["Confidence"] = model.predict_proba(Xt).max(axis=1)
    return out

page=st.sidebar.radio("Page",["Dashboard","Batch prediction","Single prediction","Model information"])
if page=="Dashboard":
    st.metric("Model",a.get("best_model_name",type(model).__name__))
    report=ROOT/"outputs"/"model_comparison.csv"
    if report.exists():
        df=pd.read_csv(report); st.dataframe(df,use_container_width=True)
        st.plotly_chart(px.bar(df,x="model",y="f1_macro",title="Macro F1 comparison"),use_container_width=True)
elif page=="Batch prediction":
    f=st.file_uploader("Upload feature CSV",type="csv")
    if f:
        raw=pd.read_csv(f); st.dataframe(raw.head(),use_container_width=True)
        if st.button("Predict",type="primary"):
            result=predict(raw); st.dataframe(result,use_container_width=True)
            st.plotly_chart(px.histogram(result,x="Predicted Attack",color="Risk Level"),use_container_width=True)
            st.download_button("Download predictions",result.to_csv(index=False),"intrusion_predictions.csv","text/csv")
elif page=="Single prediction":
    st.info("Enter all model features. Defaults are zero and are demonstration values only.")
    values={}
    with st.form("single"):
        cols=st.columns(3)
        for i,name in enumerate(features): values[name]=cols[i%3].number_input(name,value=0.0,format="%.6f")
        submit=st.form_submit_button("Predict")
    if submit:
        out=predict(pd.DataFrame([values])).iloc[0]
        st.success(f"Prediction: {out['Predicted Attack']}")
        c1,c2,c3=st.columns(3); c1.metric("Risk",out["Risk Level"]); c2.metric("Risk score",int(out["Risk Score"])); c3.metric("Confidence",f"{out.get('Confidence',0):.1%}")
else:
    st.write("Algorithm:",a.get("best_model_name",type(model).__name__))
    st.write("Classes:",", ".join(enc.classes_)); st.write("Number of features:",len(features)); st.dataframe(pd.DataFrame({"Feature":features}),use_container_width=True)
