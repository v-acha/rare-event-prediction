from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from imblearn.over_sampling import RandomOverSampler, SMOTE, ADASYN
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, precision_recall_curve, brier_score_loss)
from sklearn.calibration import calibration_curve

st.set_page_config(page_title='Beyond Analytical | Rare-event prediction', layout='wide')
ROOT = Path(__file__).resolve().parent
BLUE, RED, TEAL, GRAY, GOLD = '#315C9B', '#C44958', '#00877C', '#AAB6C5', '#D49432'
COLORS = [BLUE, TEAL, GOLD, RED, '#8064A2']
st.markdown('''<style>
.stApp {background: #F4F7FB;}
.block-container {max-width: 1600px; padding: 5rem 2.5rem 3rem;}
[data-testid="stHeader"] {background: rgba(244,247,251,.9);}
[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #DFE6EF; border-radius: 14px;
    padding: 16px 18px; min-height: 105px; box-shadow: 0 2px 8px #26374A0A;
}
[data-testid="stMetricLabel"] {color: #52657A; font-weight: 600;}
[data-testid="stMetricValue"] {font-size: clamp(1.25rem, 2vw, 1.8rem); color: #20334A;}
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {color: #20334A; letter-spacing: -.02em;}
.stTabs [data-baseweb="tab-list"] {gap: 8px; border-bottom: 1px solid #DFE6EF;}
.stTabs [data-baseweb="tab"] {
    min-height: 50px; padding: 0 16px; font-weight: 650; color: #52657A;
}
.stTabs [aria-selected="true"] {color: #315C9B;}
[data-testid="stPlotlyChart"] {
    background: #FFFFFF; border: 1px solid #E1E8F0; border-radius: 14px;
    padding: 8px; box-shadow: 0 3px 12px #26374A0A;
}
@media (max-width: 760px) {
    .block-container {padding: 4.5rem 1rem 2rem;}
    .stTabs [data-baseweb="tab"] {padding: 0 9px; font-size: .85rem;}
}
</style>''', unsafe_allow_html=True)

@st.cache_data
def load_data():
    val = pd.read_csv(ROOT / 'models/all_val_predictions_combined.csv')
    test = pd.read_csv(ROOT / 'predictions/brf_final_thresh75_test_predictions.csv')
    with np.load(ROOT / 'data/train_splits/preprocessed_splits.npz', allow_pickle=True) as d:
        return val, test, d['X_train_std'], d['Y_train'].ravel(), [str(x) for x in d['feature_names']]
try:
    val, test, X, y, features = load_data()
except (OSError, KeyError, ValueError) as e:
    st.error(f'Unable to load experiment artifacts: {e}'); st.stop()

FAMILIES = {'lgb':'LightGBM','xgb':'XGBoost','rf':'Random Forest','logreg':'Logistic Regression','brf':'Balanced Random Forest'}
METHODS = {'baseline':'Baseline','upsampled':'Random oversampling','smote':'SMOTE','adasyn':'ADASYN','balanced':'Class weighting'}
def label(slug):
    parts = slug.split('_'); family = FAMILIES.get(parts[0], parts[0])
    if parts[0] == 'brf': return family + ' — ' + ' / '.join(parts[1:]).replace('thresh','cutoff ')
    return family + ' — ' + METHODS.get('_'.join(parts[1:]), '_'.join(parts[1:]))
def metrics(a,p,h):
    tn,fp,fn,tp = confusion_matrix(a,h,labels=[0,1]).ravel()
    return {'Recall':recall_score(a,h,zero_division=0),'Precision':precision_score(a,h,zero_division=0),
        'F1':f1_score(a,h,zero_division=0),'ROC AUC':roc_auc_score(a,p) if len(np.unique(a))==2 else np.nan,
        'Average precision':average_precision_score(a,p),'Brier score':brier_score_loss(a,p),
        'Caught':int(tp),'False alarms':int(fp),'Missed':int(fn),'Correct negatives':int(tn)}

chart_index = 0
def chart(fig, height=410):
    global chart_index
    chart_index += 1
    fig.update_layout(template='plotly_white',height=height,margin=dict(l=55,r=30,t=88,b=75),
        font=dict(family='Arial, sans-serif',size=13,color='#26374A'),
        title_x=.02,title_xanchor='left',title_y=.98,title_yanchor='top',title_font_size=18,
        legend=dict(orientation='h',y=-.2,x=0,yanchor='top',font=dict(size=11)),
        paper_bgcolor='#FFFFFF',plot_bgcolor='#FFFFFF',hoverlabel=dict(bgcolor='white',font_color='#26374A'))
    fig.update_xaxes(gridcolor='#E8EDF3'); fig.update_yaxes(gridcolor='#E8EDF3')
    st.plotly_chart(fig,width='stretch',theme=None,key=f'dashboard_plot_{chart_index}')
def kpis(m):
    for c,(name,value,help_) in zip(st.columns(4), [('Bankruptcies caught',f"{m['Caught']} / {m['Caught']+m['Missed']}",'True positives / actual bankruptcies'),('False alarms',str(m['False alarms']),'Surviving companies flagged'),('Recall',f"{m['Recall']:.1%}",'Share of bankruptcies detected'),('Precision',f"{m['Precision']:.1%}",'Share of alerts that are bankruptcies')]):
        c.metric(name,value,help=help_)
def pr_plot(a,p,h,title):
    precision,recall,_=precision_recall_curve(a,p)
    f=go.Figure(go.Scatter(x=recall,y=precision,mode='lines',name='Score ranking',line=dict(color=BLUE,width=3)))
    f.add_scatter(x=[recall_score(a,h,zero_division=0)],y=[precision_score(a,h,zero_division=0)],mode='markers',name='Operating point',marker=dict(color=RED,size=13,symbol='diamond'))
    f.add_hline(y=float(np.mean(a)),line_dash='dot',line_color=GRAY,annotation_text='Prevalence baseline')
    f.update_layout(title=title,xaxis_title='Recall',yaxis_title='Precision'); f.update_xaxes(tickformat='.0%',range=[0,1.02]); f.update_yaxes(tickformat='.0%',range=[0,1.05]); return f

keys = sorted(val.model_name.unique(),key=lambda k:(k.split('_')[0],k))
st.caption('BEYOND ANALYTICAL  /  EXPERIMENT EXPLORER')
st.title('When accuracy is not enough')
st.markdown('How do we detect rare bankruptcies, rank companies by risk, and decide which predictions deserve attention?')
for c,(n,v) in zip(st.columns(4), [('Training companies',f'{len(y):,}'),('Training prevalence',f'{np.mean(y):.2%}'),('Saved validation runs',str(len(keys))),('Held-out companies',f'{len(test):,}')]): c.metric(n,v)
st.divider()
t1,t2,t3,t4=st.tabs(['01  Class imbalance','02  Scores to decisions','03  Model strategies','04  Held-out evaluation'])

@st.cache_data(show_spinner=False)
def resample(method, ratio):
    if method=='Original': return X,y,np.zeros(len(y),dtype=int)
    sampler={'Random oversampling':RandomOverSampler,'SMOTE':SMOTE,'ADASYN':ADASYN}[method]
    kw={'random_state':42,'sampling_strategy':ratio}
    if method=='SMOTE': kw['k_neighbors']=min(5,int(y.sum())-1)
    if method=='ADASYN': kw['n_neighbors']=min(5,int(y.sum())-1)
    s=sampler(**kw); xx,yy=s.fit_resample(X,y)
    duplicates=np.bincount(s.sample_indices_,minlength=len(y))-1 if method=='Random oversampling' else np.zeros(len(y),dtype=int)
    return xx,yy,duplicates

def sample_plot(xx,yy,dup,ix,iy,method):
    f=go.Figure(); rng=np.random.default_rng(42)
    maj=np.flatnonzero(y==0); maj=rng.choice(maj,min(2500,len(maj)),replace=False)
    minority=np.flatnonzero(y==1)
    f.add_scattergl(x=X[maj,ix],y=X[maj,iy],mode='markers',name='Surviving',marker=dict(color=GRAY,size=5,opacity=.35))
    if len(yy)>len(y) and method!='Random oversampling':
        new=np.arange(len(y),len(yy)); new=rng.choice(new,min(3500,len(new)),replace=False)
        f.add_scattergl(x=xx[new,ix],y=xx[new,iy],mode='markers',name='Synthetic',marker=dict(color=TEAL,size=5,opacity=.45))
    f.add_scattergl(x=X[minority,ix],y=X[minority,iy],mode='markers',name='Original bankruptcy',marker=dict(color=RED,size=8,opacity=.9))
    if method=='Random oversampling':
        ids=np.flatnonzero(dup>0)
        f.add_scattergl(x=X[ids,ix],y=X[ids,iy],mode='markers',name='Duplicated (size = copies)',customdata=dup[ids],hovertemplate='Additional copies: %{customdata}<extra></extra>',marker=dict(color=TEAL,size=9+3*np.sqrt(dup[ids]),symbol='circle-open',line=dict(width=2)))
    f.update_layout(title=method,xaxis_title=features[ix],yaxis_title=features[iy]); return f

with t1:
    st.header('What changes when we rebalance the training data?')
    st.write('Compare the same original observations with a resampled training set. Sampling changes the data available to the learner, not the real-world prevalence.')
    a,b,c=st.columns([1.2,1,1]); method=a.selectbox('Sampling technique',['Original','Random oversampling','SMOTE','ADASYN'],index=2)
    fx=b.selectbox('Horizontal feature',features,index=0); fy=c.selectbox('Vertical feature',features,index=min(1,len(features)-1))
    ratio=st.select_slider('Target minority-to-majority ratio',options=[.10,.25,.50,.75,1.0],value=.50,disabled=method=='Original')
    descriptions={'Original':'No observations are added. The learner sees the original imbalance.', 'Random oversampling':'Copies existing bankruptcies. Rings show where copies accumulate; no new feature values are created.', 'SMOTE':'Interpolates between minority neighbors in the full standardized feature space.', 'ADASYN':'Allocates more synthetic samples to minority observations with more majority neighbors. It can also amplify noise.'}
    st.info(descriptions[method])
    try: xx,yy,dup=resample(method,ratio)
    except ValueError as e:
        st.warning(f'Sampling could not be completed: {e}'); xx,yy,dup=X,y,np.zeros(len(y),dtype=int); method='Original'
    counts=pd.DataFrame({'Dataset':['Original','Original','Resampled','Resampled'],'Class':['Surviving','Bankrupt']*2,'Count':[int((y==0).sum()),int((y==1).sum()),int((yy==0).sum()),int((yy==1).sum())]})
    for col,(n,v) in zip(st.columns(4), [('Original bankruptcies',f'{int(y.sum()):,}'),('Added observations',f'{len(yy)-len(y):,}'),('Resulting minority share',f'{np.mean(yy):.1%}'),('Resulting training size',f'{len(yy):,}')]): col.metric(n,v)
    f=px.bar(counts,x='Count',y='Dataset',color='Class',orientation='h',color_discrete_map={'Surviving':GRAY,'Bankrupt':RED},text_auto=True,barmode='stack',title='Training composition before and after'); chart(f,230)
    ix,iy=features.index(fx),features.index(fy)
    left,right=st.columns(2)
    with left: chart(sample_plot(X,y,np.zeros(len(y)),ix,iy,'Original'),450)
    with right: chart(sample_plot(xx,yy,dup,ix,iy,method),450)
    st.caption('Sampling uses the full training set and all standardized features. Only the plotted majority and synthetic points are capped for rendering. Two-dimensional views are projections, not decision boundaries. ADASYN may produce a slightly different ratio from the target.')
    st.markdown('**What this does not establish:** a more balanced training set does not necessarily improve ranking, probability reliability or decisions on unseen companies. The next tabs investigate those outcomes.')

with t2:
    st.header('The same scores can lead to different decisions')
    slug=st.selectbox('Validation run',keys,format_func=label,key='decision_model')
    d=val[val.model_name==slug]; a=d.actual.to_numpy(); p=d.predicted_prob.to_numpy()
    threshold=st.slider('Decision cutoff',0.0,1.0,.75 if 'thresh75' in slug else .50,.01,key='cutoff_'+slug)
    h=(p>=threshold).astype(int); m=metrics(a,p,h); kpis(m)
    st.caption(f"Ranking stays fixed as the cutoff changes: ROC AUC {m['ROC AUC']:.3f} · Average precision {m['Average precision']:.3f} · F1 at this cutoff {m['F1']:.3f}.")
    l,r=st.columns([1.25,1])
    with l:
        f=go.Figure()
        for cls,name,color in [(0,'Surviving',BLUE),(1,'Bankrupt',RED)]:
            f.add_histogram(x=p[a==cls],name=name,marker_color=color,opacity=.65,histnorm='percent',xbins=dict(start=0,end=1.01,size=.05))
        f.add_vline(x=threshold,line_dash='dash',line_color=TEAL,annotation_text=f'Cutoff {threshold:.2f}'); f.update_layout(title='Score distributions within each class',barmode='overlay',xaxis_title='Model score',yaxis_title='Within-class percent'); chart(f)
    with r:
        cm=confusion_matrix(a,h,labels=[0,1]); f=px.imshow(cm,text_auto=True,color_continuous_scale=['#F0F4F8',BLUE],x=['Not flagged','Flagged'],y=['Surviving','Bankrupt'],title='Decision outcomes'); f.update_layout(coloraxis_showscale=False); chart(f)
    l,r=st.columns(2)
    with l: chart(pr_plot(a,p,h,'Precision–recall trade-off'))
    with r:
        ts=np.linspace(0,1,101); rows=[(t,int(((p>=t)&(a==1)).sum()),int(((p>=t)&(a==0)).sum())) for t in ts]
        f=px.line(pd.DataFrame(rows,columns=['Cutoff','Caught','False alarms']),x='Cutoff',y=['Caught','False alarms'],color_discrete_sequence=[TEAL,RED],title='Alert burden across cutoffs'); f.add_vline(x=threshold,line_dash='dash'); chart(f)
    st.caption('Validation exploration only. Moving the cutoff changes classifications, not the underlying scores or their calibration.')

with t3:
    st.header('Did the training strategy improve the model?')
    rows=[]
    for k in keys:
        d=val[val.model_name==k]; parts=k.split('_'); rows.append({'Run':label(k),'Family':FAMILIES.get(parts[0],parts[0]),'Strategy':METHODS.get('_'.join(parts[1:]),'_'.join(parts[1:])),'Slug':k,**metrics(d.actual,d.predicted_prob,d.predicted_class)})
    results=pd.DataFrame(rows)
    selected=st.multiselect('Model families',results.Family.unique().tolist(),default=results.Family.unique().tolist()); view=results[results.Family.isin(selected)]
    if view.empty: st.info('Select at least one model family.')
    else:
        f=px.scatter(view,x='Recall',y='Precision',color='Family',hover_name='Run',hover_data=['Caught','False alarms','Average precision','ROC AUC'],size='Average precision',color_discrete_sequence=COLORS,title='Saved validation operating points'); f.update_xaxes(range=[0,1.05],tickformat='.0%'); f.update_yaxes(range=[0,1.05],tickformat='.0%'); chart(f,440)
        baseline=results[results.Strategy=='Baseline'].set_index('Family'); changes=[]
        for _,row in view.iterrows():
            if row.Family in baseline.index and row.Strategy!='Baseline':
                base=baseline.loc[row.Family]; changes.append({'Run':row.Run,'Family':row.Family,'Additional caught':row.Caught-base.Caught,'Additional false alarms':row['False alarms']-base['False alarms'],'Change in average precision':row['Average precision']-base['Average precision']})
        if changes:
            delta=pd.DataFrame(changes); f=px.scatter(delta,x='Additional false alarms',y='Additional caught',color='Family',hover_name='Run',hover_data=['Change in average precision'],color_discrete_sequence=COLORS,title='Change relative to each model family’s baseline'); f.add_hline(y=0,line_dash='dot'); f.add_vline(x=0,line_dash='dot'); chart(f)
        st.caption('Saved predicted classes define these operating points; cutoffs may differ. Balanced Random Forest has no matching baseline in this comparison. Baseline deltas assume the same validation cohort within each family.')
        st.dataframe(view.drop(columns='Slug').sort_values('Average precision',ascending=False),width='stretch',hide_index=True,column_config={k:st.column_config.NumberColumn(format='%.3f') for k in ['Recall','Precision','F1','ROC AUC','Average precision','Brier score']})
    st.subheader('Ranking versus probability reliability')
    chosen=st.selectbox('Inspect validation probability reliability',keys,format_func=label,key='calibration_model'); d=val[val.model_name==chosen]; a=d.actual.to_numpy(); p=d.predicted_prob.to_numpy()
    bins=pd.DataFrame({'Score':p,'Actual':a}); bins['Bin']=pd.cut(bins.Score,np.linspace(0,1,11),include_lowest=True); grouped=bins.groupby('Bin',observed=True).agg(Mean_score=('Score','mean'),Observed_rate=('Actual','mean'),Count=('Actual','size')).reset_index()
    f=px.scatter(grouped,x='Mean_score',y='Observed_rate',size='Count',hover_data=['Count'],title='Reliability diagram (validation)',color_discrete_sequence=[TEAL]); f.add_scatter(x=[0,1],y=[0,1],mode='lines',name='Perfect reliability',line=dict(color=GRAY,dash='dash')); f.update_xaxes(range=[0,1],tickformat='.0%'); f.update_yaxes(range=[0,1],tickformat='.0%'); chart(f)
    st.caption(f'Brier score: {brier_score_loss(a,p):.4f} · Constant-prevalence reference (same cohort): {np.mean((a-a.mean())**2):.4f}. Bubble size indicates bin support. Sparse positive cases make observed rates uncertain. This diagnoses reliability; it does not fit a calibrator.')

with t4:
    st.header('What happened on unseen companies?')
    a=test.actual.to_numpy(); p=test.predicted_prob.to_numpy(); h=test.predicted_class.to_numpy(); m=metrics(a,p,h)
    st.write(f'Final saved Balanced Random Forest test predictions · cutoff 0.75 · {len(a):,} companies · {a.mean():.2%} bankruptcies. This view does not tune the test threshold.')
    kpis(m)
    for c,(n,v) in zip(st.columns(4), [('ROC AUC',m['ROC AUC']),('Average precision',m['Average precision']),('F1',m['F1']),('Brier score',m['Brier score'])]): c.metric(n,f'{v:.3f}')
    outcomes=np.select([(a==0)&(h==0),(a==0)&(h==1),(a==1)&(h==0),(a==1)&(h==1)],['Correct negative','False alarm','Missed bankruptcy','Caught bankruptcy'],default='Unknown')
    errors=pd.DataFrame({'Outcome':outcomes,'Score':p,'Distance from cutoff':p-.75})
    l,r=st.columns(2)
    with l:
        f=px.box(errors,x='Outcome',y='Score',color='Outcome',points='all',category_orders={'Outcome':['Correct negative','False alarm','Missed bankruptcy','Caught bankruptcy']},color_discrete_map={'Correct negative':GRAY,'False alarm':GOLD,'Missed bankruptcy':RED,'Caught bankruptcy':TEAL},title='Scores by actual decision outcome'); f.add_hline(y=.75,line_dash='dash',annotation_text='Saved cutoff'); f.update_layout(showlegend=False); chart(f,440)
    with r: chart(pr_plot(a,p,h,'Held-out precision–recall curve'),440)
    st.subheader('Investigate the mistakes')
    choice=st.radio('Outcome to inspect',['Missed bankruptcy','False alarm','Caught bankruptcy','Correct negative'],horizontal=True)
    subset=errors[errors.Outcome==choice].copy(); subset['Absolute distance']=subset['Distance from cutoff'].abs(); st.dataframe(subset.sort_values('Absolute distance').drop(columns='Absolute distance'),width='stretch',hide_index=True)
    st.caption('Scores nearest the cutoff are shown first. A score is not necessarily a calibrated probability. No company identifiers or causal explanations are inferred from these prediction files.')
    st.markdown(f"**What can we trust?** At the saved operating point, the model detected {m['Caught']} bankruptcies, missed {m['Missed']} and generated {m['False alarms']} false alarms. Ranking performance, probability reliability and the cost of acting on alerts are separate questions. A small number of bankruptcies limits the precision of these estimates; further validation on new cohorts is needed.")
