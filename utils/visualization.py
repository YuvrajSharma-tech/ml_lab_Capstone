import plotly.express as px
import plotly.graph_objects as go

def actual_predicted(y,pred,classification=False):
    import pandas as pd
    d=pd.DataFrame({'Actual':y.astype(str).values if classification else y.values,'Predicted':pred.astype(str) if classification else pred})
    if classification: return px.histogram(d,x='Actual',color='Predicted',barmode='group',title='Actual vs predicted classes',template='plotly_dark')
    return px.scatter(d,x='Actual',y='Predicted',title='Actual vs predicted values',template='plotly_dark').add_trace(go.Scatter(x=[d.Actual.min(),d.Actual.max()],y=[d.Actual.min(),d.Actual.max()],mode='lines',name='Perfect prediction'))

def scatter_2d(x,y,color,title):
    import pandas as pd
    return px.scatter(pd.DataFrame({'Component 1':x,'Component 2':y,'Group':color.astype(str)}),x='Component 1',y='Component 2',color='Group',title=title,template='plotly_dark')
