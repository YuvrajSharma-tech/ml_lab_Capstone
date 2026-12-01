import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, confusion_matrix
from sklearn.base import clone

CLASSIFIERS={'Logistic Regression':LogisticRegression(max_iter=2000),'K-Nearest Neighbors':KNeighborsClassifier(),'Decision Tree':DecisionTreeClassifier(random_state=42)}
REGRESSORS={'Linear Regression':LinearRegression()}

def make_pipeline(X, estimator, scale=True):
    nums=X.select_dtypes(include=np.number).columns.tolist()
    cats=X.select_dtypes(exclude=np.number).columns.tolist()
    transformers=[]
    if nums:
        steps=[('imputer',SimpleImputer(strategy='median'))]
        if scale: steps.append(('scaler',StandardScaler()))
        transformers.append(('num',Pipeline(steps),nums))
    if cats:
        transformers.append(('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cats))
    prep=ColumnTransformer(transformers)
    return Pipeline([('preprocess',prep),('model',clone(estimator))])

def train_model(df, features, target, algorithm, test_size=0.2, random_state=42, threshold=0.5):
    X=df[features].copy(); y=df[target].copy()
    classification=algorithm in CLASSIFIERS
    if classification and y.nunique()<2: raise ValueError('The target needs at least two classes.')
    stratify=y if classification and y.value_counts().min()>=2 else None
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size,random_state=random_state,stratify=stratify)
    estimator=CLASSIFIERS[algorithm] if classification else REGRESSORS[algorithm]
    pipe=make_pipeline(X,estimator,scale=algorithm!='Decision Tree')
    pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
    result={'pipeline':pipe,'X_test':Xte,'y_test':yte,'predictions':pred,'classification':classification,'algorithm':algorithm}
    if classification:
        labels=list(pipe.named_steps['model'].classes_)
        result['metrics']={
          'Accuracy':accuracy_score(yte,pred),
          'Precision':precision_score(yte,pred,average='weighted',zero_division=0),
          'Recall':recall_score(yte,pred,average='weighted',zero_division=0),
          'F1-score':f1_score(yte,pred,average='weighted',zero_division=0)}
        result['confusion']=confusion_matrix(yte,pred,labels=labels); result['labels']=labels
        if hasattr(pipe,'predict_proba'):
            probs=pipe.predict_proba(Xte)
            result['probabilities']=probs
            result['threshold']=threshold
    else:
        mse=mean_squared_error(yte,pred)
        result['metrics']={'MAE':mean_absolute_error(yte,pred),'MSE':mse,'RMSE':np.sqrt(mse),'R² Score':r2_score(yte,pred)}
    return result

def apply_threshold(result, threshold):
    pipe=result['pipeline']; X=result['X_test']; y=result['y_test']
    if not hasattr(pipe,'predict_proba') or len(pipe.named_steps['model'].classes_)!=2: return None
    classes=pipe.named_steps['model'].classes_; p=pipe.predict_proba(X)[:,1]
    pred=np.where(p>=threshold,classes[1],classes[0])
    return pred,p
