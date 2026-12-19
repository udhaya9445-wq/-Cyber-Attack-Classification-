import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix


def evaluate_predictions(y_true, y_pred, class_names, output_dir, prefix):
    metrics={
        "accuracy": accuracy_score(y_true,y_pred),
        "precision_macro": precision_score(y_true,y_pred,average="macro",zero_division=0),
        "recall_macro": recall_score(y_true,y_pred,average="macro",zero_division=0),
        "f1_macro": f1_score(y_true,y_pred,average="macro",zero_division=0),
        "f1_weighted": f1_score(y_true,y_pred,average="weighted",zero_division=0),
    }
    pd.DataFrame(classification_report(y_true,y_pred,target_names=class_names,output_dict=True,zero_division=0)).T.to_csv(output_dir/f"{prefix}_classification_report.csv")
    cm=confusion_matrix(y_true,y_pred)
    plt.figure(figsize=(10,8)); sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=class_names,yticklabels=class_names)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.xticks(rotation=35,ha="right"); plt.tight_layout()
    plt.savefig(output_dir/f"{prefix}_confusion_matrix.png",dpi=170); plt.close()
    with open(output_dir/f"{prefix}_metrics.json","w") as f: json.dump(metrics,f,indent=2)
    return metrics
