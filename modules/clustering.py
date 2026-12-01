import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

def prepare(X):
    numeric=X.select_dtypes(include=np.number)
    if numeric.shape[1] < 1:
        raise ValueError('Select at least one numeric feature for clustering or PCA.')
    if len(numeric) < 2:
        raise ValueError('At least two rows are required for this analysis.')
    numeric=numeric.replace([np.inf,-np.inf],np.nan)
    numeric=numeric.dropna(axis=1,how='all')
    if numeric.shape[1] < 1:
        raise ValueError('The selected numeric features contain no usable values.')
    X=SimpleImputer(strategy='median').fit_transform(numeric)
    return StandardScaler().fit_transform(X)

def cluster_data(X, algorithm='K-Means', n_clusters=3):
    if X.shape[1]<1: raise ValueError('Select at least one numeric feature.')
    if len(X)<=n_clusters: raise ValueError('The dataset must contain more rows than clusters.')
    model=KMeans(n_clusters=n_clusters,random_state=42,n_init=10) if algorithm=='K-Means' else AgglomerativeClustering(n_clusters=n_clusters)
    labels=model.fit_predict(X)
    score=silhouette_score(X,labels) if len(set(labels))>1 and len(set(labels))<len(X) else float('nan')
    return labels,score,model

def elbow_scores(X, max_k=10):
    upper=min(max_k,len(X)-1)
    return [(k,KMeans(n_clusters=k,random_state=42,n_init=10).fit(X).inertia_) for k in range(2,max(2,upper)+1)]

def pca_transform(X):
    if X.shape[0] < 2 or X.shape[1] < 2:
        raise ValueError('PCA visualization needs at least two rows and two usable numeric features.')
    model=PCA(n_components=2,random_state=42)
    coords=model.fit_transform(X)
    return coords,model.explained_variance_ratio_,model
