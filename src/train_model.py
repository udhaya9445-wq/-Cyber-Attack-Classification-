import json, time, warnings
warnings.filterwarnings("ignore")
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from xgboost import XGBClassifier
from .config import DATA_PATH, MODEL_DIR, OUTPUT_DIR, TARGET, TEST_SIZE, RANDOM_STATE
from .preprocessing import load_dataset, clean_dataframe
from .evaluate_model import evaluate_predictions


def main():
    df=clean_dataframe(load_dataset(DATA_PATH),TARGET)
    X=df.drop(columns=[TARGET]); y_text=df[TARGET].astype(str)
    encoder=LabelEncoder(); y=encoder.fit_transform(y_text)
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=TEST_SIZE,random_state=RANDOM_STATE,stratify=y)
    feature_names=X.columns.tolist()
    numeric_pipeline=Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())])
    preprocessor=ColumnTransformer([("numeric",numeric_pipeline,feature_names)],remainder="drop")
    Xtr=preprocessor.fit_transform(X_train); Xte=preprocessor.transform(X_test)

    # Oversampling is performed only after splitting, preventing test-data leakage.
    sampler=RandomOverSampler(random_state=RANDOM_STATE)
    Xbal,ybal=sampler.fit_resample(Xtr,y_train)

    models={
      "logistic_regression": LogisticRegression(max_iter=1500,n_jobs=-1,class_weight="balanced"),
      "knn": KNeighborsClassifier(n_neighbors=5,n_jobs=-1),
      "decision_tree": DecisionTreeClassifier(random_state=RANDOM_STATE,class_weight="balanced"),
      "random_forest": RandomForestClassifier(n_estimators=180,random_state=RANDOM_STATE,n_jobs=-1,class_weight="balanced_subsample"),
      "xgboost": XGBClassifier(n_estimators=180,max_depth=8,learning_rate=.08,subsample=.9,colsample_bytree=.9,objective="multi:softprob",eval_metric="mlogloss",random_state=RANDOM_STATE,n_jobs=-1),
    }
    rows=[]; best=None; best_name=None; best_score=-1; best_pred=None
    for name,model in models.items():
        start=time.time(); model.fit(Xbal,ybal); pred=model.predict(Xte)
        score=f1_score(y_test,pred,average="macro",zero_division=0)
        metrics=evaluate_predictions(y_test,pred,encoder.classes_.tolist(),OUTPUT_DIR,name)
        rows.append({"model":name,**metrics,"training_seconds":round(time.time()-start,2)})
        if score>best_score: best_score,best,best_name,best_pred=score,model,name,pred
    pd.DataFrame(rows).sort_values("f1_macro",ascending=False).to_csv(OUTPUT_DIR/"model_comparison.csv",index=False)
    artifact={"model":best,"preprocessor":preprocessor,"label_encoder":encoder,"feature_names":feature_names,"best_model_name":best_name}
    joblib.dump(artifact,MODEL_DIR/"intrusion_detection_pipeline.joblib")
    with open(OUTPUT_DIR/"training_summary.json","w") as f: json.dump({"best_model":best_name,"best_macro_f1":best_score,"classes":encoder.classes_.tolist(),"features":feature_names},f,indent=2)
    if hasattr(best,"feature_importances_"):
        pd.DataFrame({"feature":feature_names,"importance":best.feature_importances_}).sort_values("importance",ascending=False).to_csv(OUTPUT_DIR/"feature_importance.csv",index=False)
    print(f"Best model: {best_name}; macro F1: {best_score:.4f}")

if __name__=="__main__": main()
