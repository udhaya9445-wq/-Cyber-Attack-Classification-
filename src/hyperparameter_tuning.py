import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler
from .config import DATA_PATH, MODEL_DIR, OUTPUT_DIR, TARGET, RANDOM_STATE, TEST_SIZE
from .preprocessing import load_dataset, clean_dataframe


def main():
    df=clean_dataframe(load_dataset(DATA_PATH),TARGET)
    X=df.drop(columns=[TARGET]); enc=LabelEncoder(); y=enc.fit_transform(df[TARGET].astype(str))
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=TEST_SIZE,stratify=y,random_state=RANDOM_STATE)
    pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),("sample",RandomOverSampler(random_state=RANDOM_STATE)),("model",RandomForestClassifier(random_state=RANDOM_STATE,n_jobs=-1))])
    params={"model__n_estimators":[120,180,250],"model__max_depth":[None,15,25],"model__min_samples_split":[2,5,10],"model__max_features":["sqrt",.5]}
    search=RandomizedSearchCV(pipe,params,n_iter=12,scoring="f1_macro",cv=3,n_jobs=-1,random_state=RANDOM_STATE,verbose=2)
    search.fit(Xtr,ytr)
    joblib.dump({"pipeline":search.best_estimator_,"label_encoder":enc,"feature_names":X.columns.tolist()},MODEL_DIR/"tuned_random_forest.joblib")
    pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(OUTPUT_DIR/"tuning_results.csv",index=False)
    print(search.best_params_, search.best_score_)
if __name__=="__main__": main()
