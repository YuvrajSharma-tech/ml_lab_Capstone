from .supervised import train_model

def compare_models(df, features, target, algorithms, test_size=0.2):
    rows=[]; results={}
    for name in algorithms:
        try:
            r=train_model(df,features,target,name,test_size)
            results[name]=r
            rows.append({'Algorithm':name,**r['metrics']})
        except Exception as e:
            rows.append({'Algorithm':name,'Error':str(e)})
    return rows,results
