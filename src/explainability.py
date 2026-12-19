import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
from .config import DATA_PATH, MODEL_DIR, OUTPUT_DIR, TARGET
from .preprocessing import load_dataset, clean_dataframe


def main(sample_size=500):
    artifact=joblib.load(MODEL_DIR/"intrusion_detection_pipeline.joblib")
    model=artifact["model"]; prep=artifact["preprocessor"]; features=artifact["feature_names"]
    if not hasattr(model,"feature_importances_"):
        raise TypeError("The selected model is not tree-based. Use feature_importance.csv or train a tree model.")
    df=clean_dataframe(load_dataset(DATA_PATH),TARGET).sample(n=min(sample_size,300000),random_state=42)
    X=df[features]; Xt=prep.transform(X)
    explainer=shap.TreeExplainer(model); values=explainer.shap_values(Xt)
    shap.summary_plot(values,Xt,feature_names=features,show=False,max_display=20)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"shap_summary.png",dpi=170,bbox_inches="tight"); plt.close()
    print("Saved SHAP summary")
if __name__=="__main__": main()
