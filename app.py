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
BLUE, RED, TEAL, GRAY, GOLD = '#3266D5', '#D94F70', '#0F9D8A', '#A7B5C8', '#E8A23B'
COLORS = [BLUE, TEAL, GOLD, RED, '#8064A2']
st.markdown('''<style>
html {scroll-behavior: smooth; scrollbar-width: thin; scrollbar-color: #9AAFC6 #EAF0F6;}
[data-testid="stMain"] {
    scroll-behavior: smooth; scrollbar-width: thin;
    scrollbar-color: #9AAFC6 #EAF0F6;
}
[data-testid="stMain"]::-webkit-scrollbar {width: 10px;}
[data-testid="stMain"]::-webkit-scrollbar-track {background: #EAF0F6; border-radius: 8px;}
[data-testid="stMain"]::-webkit-scrollbar-thumb {
    background: #9AAFC6; border: 2px solid #EAF0F6; border-radius: 8px;
}
[data-testid="stMain"]::-webkit-scrollbar-thumb:hover {background: #7189A4;}
.stApp {background: linear-gradient(145deg, #EEF4FC 0%, #F7F9FC 52%, #EEF7F5 100%);}
.block-container {max-width: 1580px; padding: 4rem 2rem 5rem;}
[data-testid="stHeader"] {
    background: rgba(247,249,252,.88); backdrop-filter: blur(12px);
}
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #FFFFFF, #F8FAFD);
    border: 1px solid #DCE5F0; border-radius: 16px;
    padding: 12px 15px; min-height: 86px; box-shadow: 0 5px 16px #20334A0D;
    transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-2px); border-color: #B7C9E2;
    box-shadow: 0 9px 22px #20334A15;
}
[data-testid="stMetricLabel"] {color: #536981; font-weight: 650;}
[data-testid="stMetricValue"] {font-size: clamp(1.25rem, 2vw, 1.85rem); color: #1D3553;}
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {
    color: #1D3553; letter-spacing: -.025em; line-height: 1.2;
}
[data-testid="stMarkdownContainer"] h1 {font-size: clamp(2.2rem, 4vw, 3.1rem);}
[role="tablist"][aria-orientation="horizontal"] {
    position: sticky !important; top: .35rem !important; z-index: 10 !important;
    gap: 7px; padding: 7px; border: 1px solid #DCE5F0; border-radius: 16px;
    background: rgba(255,255,255,.92) !important; box-shadow: 0 5px 18px #20334A10;
    backdrop-filter: blur(12px);
}
[role="tablist"][aria-orientation="horizontal"] [data-testid="stTab"] {
    min-height: 44px; padding: 0 16px; border-radius: 11px;
    font-weight: 650; color: #536981; transition: background .18s ease, color .18s ease;
}
[role="tablist"][aria-orientation="horizontal"] [data-testid="stTab"]:hover {
    background: #F0F5FC; color: #244F9E;
}
[role="tablist"][aria-orientation="horizontal"] [data-testid="stTab"][aria-selected="true"] {
    color: #244F9E; background: #EAF1FC; box-shadow: inset 0 0 0 1px #D8E4F6;
}
[data-testid="stPlotlyChart"] {
    background: rgba(255,255,255,.96); border: 1px solid #DCE5F0;
    border-radius: 16px; padding: 8px; box-shadow: 0 6px 20px #20334A0C;
}
[data-testid="stAlert"] {
    border-radius: 13px; border: 1px solid #DCE5F0; box-shadow: 0 3px 12px #20334A08;
}
[data-testid="stDataFrame"] {
    border: 1px solid #DCE5F0; border-radius: 13px; overflow: hidden;
    box-shadow: 0 4px 14px #20334A08;
}
@media (max-width: 760px) {
    .block-container {padding: 4.5rem 1rem 3rem;}
    [role="tablist"][aria-orientation="horizontal"] {gap: 2px; padding: 4px;}
    [role="tablist"][aria-orientation="horizontal"] [data-testid="stTab"] {
        padding: 0 9px; font-size: .85rem;
    }
}
</style>''', unsafe_allow_html=True)


FAMILIES = {'logreg':'Logistic Regression','rf':'Random Forest','xgb':'XGBoost','lgb':'LightGBM'}
METHODS = {'baseline':'Baseline','upsampled':'Random oversampling','smote':'SMOTE','adasyn':'ADASYN','balanced':'Class weighting'}
STRATEGY_COLORS = dict(zip(METHODS.values(), [GRAY,BLUE,TEAL,GOLD,'#8064A2']))
OUTCOMES = {'Correct non-bankrupt':GRAY,'False alarm':GOLD,'Missed bankruptcy':RED,'Detected bankruptcy':TEAL}

@st.cache_data
def load_data():
    val = pd.read_csv(ROOT/'models/all_val_predictions_combined.csv')
    with np.load(ROOT/'data/train_splits/preprocessed_splits.npz',allow_pickle=True) as d:
        return val,d['X_train_std'],d['Y_train'].ravel(),[str(x) for x in d['feature_names']]
try:
    val,X,y,features=load_data()
except (OSError,KeyError,ValueError) as e:
    st.error(f'Unable to load experiment artifacts: {e}'); st.stop()
keys=[f'{f}_{m}' for f in FAMILIES for m in METHODS if f'{f}_{m}' in set(val.model_name)]

def chart(fig,key,height=330,legend_y=-.2,bottom_margin=68):
    fig.update_layout(template='plotly_white',height=height,margin=dict(l=52,r=28,t=68,b=bottom_margin),font=dict(family='Arial, sans-serif',size=12,color='#26374A'),title_x=.02,title_xanchor='left',title_font_size=16,paper_bgcolor='white',plot_bgcolor='white',legend=dict(orientation='h',y=legend_y,x=0,yanchor='top',font=dict(size=11)),hoverlabel=dict(bgcolor='#FFFFFF',font_color='#20334A'))
    fig.update_xaxes(gridcolor='#E7EDF5',zerolinecolor='#D7E1EC'); fig.update_yaxes(gridcolor='#E7EDF5',zerolinecolor='#D7E1EC')
    st.plotly_chart(fig,width='stretch',theme=None,key=key)

def metrics(a,p,h):
    a,p,h=np.asarray(a),np.asarray(p),np.asarray(h)
    tn,fp,fn,tp=confusion_matrix(a,h,labels=[0,1]).ravel()
    return {'Accuracy':float(np.mean(a==h)),'Recall':recall_score(a,h,zero_division=0),'Precision':precision_score(a,h,zero_division=0),'F1':f1_score(a,h,zero_division=0),'ROC AUC':roc_auc_score(a,p) if len(np.unique(a))==2 else np.nan,'Average precision':average_precision_score(a,p),'Brier score':brier_score_loss(a,p),'Detected':int(tp),'False alarms':int(fp),'Missed':int(fn),'Correct non-bankrupt':int(tn)}

def kpis(m):
    for c,(n,v) in zip(st.columns(5), [('Detected',f"{m['Detected']} / {m['Detected']+m['Missed']}"),('False alarms',str(m['False alarms'])),('Recall',f"{m['Recall']:.1%}"),('Precision',f"{m['Precision']:.1%}"),('Accuracy',f"{m['Accuracy']:.1%}")]): c.metric(n,v)

def family_control(key,available):
    return st.radio('Model family',available,format_func=lambda f:FAMILIES[f],key=key)

def outcome_plot(m):
    f=go.Figure()
    for name,value,group in [('Correct non-bankrupt',m['Correct non-bankrupt'],'Non-bankrupt'),('False alarm',m['False alarms'],'Non-bankrupt'),('Missed bankruptcy',m['Missed'],'Bankrupt'),('Detected bankruptcy',m['Detected'],'Bankrupt')]:
        total=(m['Correct non-bankrupt']+m['False alarms']) if group=='Non-bankrupt' else (m['Missed']+m['Detected'])
        f.add_bar(y=[group],x=[100*value/max(total,1)],orientation='h',name=name,marker_color=OUTCOMES[name],text=[str(value)],textposition='auto',customdata=[value],hovertemplate='%{customdata} companies<extra>'+name+'</extra>')
    f.update_layout(barmode='stack',title='What happened to each actual class?',xaxis_title='Share of actual class (%)'); f.update_xaxes(range=[0,100]); return f

def pr_plot(a,p,h):
    prec,rec,_=precision_recall_curve(a,p); f=go.Figure(go.Scatter(x=rec,y=prec,name='Ranking curve',line=dict(color=BLUE,width=3)))
    f.add_scatter(x=[recall_score(a,h,zero_division=0)],y=[precision_score(a,h,zero_division=0)],mode='markers',name='Selected decision rule',marker=dict(color=RED,size=12)); f.add_hline(y=float(np.mean(a)),line_dash='dot',annotation_text='Prevalence'); f.update_layout(title='Precision versus recall',xaxis_title='Recall',yaxis_title='Precision'); f.update_xaxes(range=[0,1],tickformat='.0%'); f.update_yaxes(range=[0,1],tickformat='.0%'); return f

@st.cache_data(show_spinner=False)
def resample(X,y,method,ratio):
    if method=='Original': return X,y,np.zeros(len(y),int)
    cls={'Random oversampling':RandomOverSampler,'SMOTE':SMOTE,'ADASYN':ADASYN}[method]
    kw=dict(random_state=42,sampling_strategy=ratio)
    if method=='SMOTE': kw['k_neighbors']=min(5,int(y.sum())-1)
    if method=='ADASYN': kw['n_neighbors']=min(5,int(y.sum())-1)
    sampler=cls(**kw); xx,yy=sampler.fit_resample(X,y)
    dup=np.bincount(sampler.sample_indices_,minlength=len(y))-1 if method=='Random oversampling' else np.zeros(len(y),int)
    return xx,yy,dup

@st.cache_data(show_spinner=False)
def neighborhoods(X,y):
    from sklearn.neighbors import NearestNeighbors
    ids=np.flatnonzero(y==1); k=min(5,len(ids)-1)
    near=NearestNeighbors(n_neighbors=k+1).fit(X[ids]).kneighbors(X[ids],return_distance=False)
    allnear=NearestNeighbors(n_neighbors=min(6,len(y))).fit(X).kneighbors(X[ids],return_distance=False)
    neighbors=[ids[row[row!=i][:k]] for i,row in enumerate(near)]
    difficulty=np.array([np.mean(y[row[row!=idx][:5]]==0) for idx,row in zip(ids,allnear)])
    return ids,neighbors,difficulty

st.caption('BEYOND ANALYTICAL  /  EXPERIMENT EXPLORER')
st.title('When accuracy is not enough')
st.markdown('An interactive investigation of bankruptcy prediction — from imbalanced training data to decisions on unseen companies.')
t1,t2,t3,t4=st.tabs(['01  Class imbalance','02  Predictions to decisions','03  Model strategies','04  Unseen companies'])

with t1:
    st.header('What does balancing actually change?')
    st.write('Bankrupt companies are rare in the original training data. Explore how copying or creating training observations changes their representation without changing the real-world bankruptcy rate.')
    left,right=st.columns([1,3.6],gap='large')
    with left:
        method=st.radio('Balancing technique',['Original','Random oversampling','SMOTE','ADASYN'],index=1)
        ratio=st.select_slider('Bankrupt / non-bankrupt ratio',[.10,.25,.50,.75,1.0],value=.50,disabled=method=='Original',format_func=lambda x:f'{x:.0%}')
        st.caption('100% means one bankrupt training observation for every non-bankrupt observation, not 100% bankrupt.')
        descriptions={'Original':'Keep every original row unchanged.','Random oversampling':'Copy existing bankrupt rows exactly.','SMOTE':'Create new rows between neighboring bankrupt rows.','ADASYN':'Create more synthetic rows around bankrupt rows surrounded by non-bankrupt neighbors.'}
        st.info(descriptions[method])
    with right:
        try: xx,yy,dup=resample(X,y,method,ratio)
        except ValueError as e:
            st.warning(f'Resampling unavailable: {e}'); xx,yy,dup=X,y,np.zeros(len(y),int)
        for c,(n,v) in zip(st.columns(3), [('Original bankrupt share',f'{y.mean():.1%}'),('Added training rows',f'{len(yy)-len(y):,}'),('Resulting bankrupt share',f'{yy.mean():.1%}')]): c.metric(n,v)
        f=go.Figure()
        for name,color,counts in [('Non-bankrupt',GRAY,[int((y==0).sum()),int((yy==0).sum())]),('Original bankrupt',RED,[int(y.sum()),int(y.sum())]),('Added bankrupt rows',TEAL,[0,len(yy)-len(y)])]:
            f.add_bar(y=['Before','After'],x=counts,name=name,orientation='h',marker_color=color,text=[str(v) if v else '' for v in counts],textposition='auto')
        f.update_layout(title='Same original companies, different training composition',barmode='stack',xaxis_title='Training observations',legend=dict(traceorder='normal'))
        f.update_yaxes(categoryorder='array',categoryarray=['After','Before']); chart(f,'composition',235)
        st.caption('Added rows are copies or synthetic training examples, not newly observed companies.')
    st.subheader('Follow two real training rows')
    st.write('Select a bankrupt company (row A) and one of its nearest bankrupt neighbors (row B). See how their standardized financial features would be treated by each technique.')
    ids,neighbors,difficulty=neighborhoods(X,y)
    l,r=st.columns([1,3.6],gap='large')
    with l:
        i=st.selectbox('Row A',range(len(ids)),format_func=lambda i:f'Training row {ids[i]}')
        ai=ids[i]; bi=st.selectbox('Row B (minority neighbor)',neighbors[i].tolist(),format_func=lambda j:f'Training row {j}',key=f'neighbor_{ai}')
        lam=st.slider('Interpolation fraction',0.,1.,.5,.05)
        st.caption(f'Row A: {difficulty[i]:.0%} non-bankrupt among its nearest neighbors (up to five).')
    with r:
        chosen=st.multiselect('Financial features to inspect',features,default=features[:min(4,len(features))],max_selections=6)
        if chosen:
            ix=[features.index(n) for n in chosen]; A=X[ai,ix]; B=X[bi,ix]; C=A+lam*(B-A)
            table=pd.DataFrame({'Feature':chosen,'Original A':A,'Original B':B,'Random copy of A':A,'SMOTE example':C,'ADASYN example':C})
            st.dataframe(table,width='stretch',hide_index=True,column_config={n:st.column_config.NumberColumn(format='%.3f') for n in table.columns[1:]})
            f=go.Figure()
            for j,n in enumerate(chosen):
                f.add_scatter(x=[A[j],B[j]],y=[n,n],mode='lines',line=dict(color=GRAY,width=3),showlegend=False,hoverinfo='skip')
            for name,values,color,symbol in [('Row A',A,RED,'circle'),('Row B',B,BLUE,'circle'),('Interpolated example',C,TEAL,'diamond')]:
                f.add_scatter(x=values,y=chosen,mode='markers',name=name,marker=dict(color=color,size=11,symbol=symbol))
            f.update_layout(title='Where a synthetic row gets its feature values',xaxis_title='Standardized financial value'); chart(f,'row_demo',290)
        st.caption('The interpolation is an illustrative calculation using actual neighboring rows, not a recovered synthetic row from the sampler. SMOTE and ADASYN share interpolation mechanics; ADASYN differs in how many examples it allocates to difficult neighborhoods.')
        st.write(f'**Actual random oversampling result for row A:** {int(dup[ai])} additional copies at the selected ratio.' if method=='Random oversampling' else '**Random oversampling:** a copy of A has exactly the same feature values as A.')
    st.subheader('Why ADASYN treats neighborhoods differently')
    f=px.histogram(x=difficulty,nbins=6,title='Non-bankrupt neighbors around original bankrupt rows',labels={'x':'Fraction of non-bankrupt neighbors'},color_discrete_sequence=[TEAL]); f.update_xaxes(tickformat='.0%'); f.update_yaxes(title='Bankrupt training rows'); chart(f,'difficulty',260)
    st.caption('Higher fractions indicate more local class overlap, not necessarily greater true bankruptcy risk. Class weighting, unlike these sampling methods, changes the training loss rather than adding rows.')

with t2:
    st.header('How does a score become a decision?')
    st.write('A model assigns each company a score. A cutoff turns that score into an alert. Move the cutoff to see how many bankruptcies are detected and how many non-bankrupt companies are flagged unnecessarily.')
    l,r=st.columns([1,3.6],gap='large')
    with l:
        fam=family_control('decision_family',[f for f in FAMILIES if any(k.startswith(f+'_') for k in keys)])
        slug=st.radio('Training strategy',[k for k in keys if k.startswith(fam+'_')],format_func=lambda k:METHODS[k.split('_',1)[1]],key='decision_'+fam)
        threshold=st.slider('Flag at score ≥',0.,1.,.50,.01,key='cutoff_'+slug)
        st.caption('Scores are not necessarily calibrated probabilities. A score of 0.80 does not automatically mean an 80% chance of bankruptcy.')
    with r:
        d=val[val.model_name==slug]; a=d.actual.to_numpy(); p=d.predicted_prob.to_numpy(); h=(p>=threshold).astype(int); m=metrics(a,p,h); kpis(m)
        st.write(f"**At this cutoff:** {m['Detected']} bankruptcies detected, {m['Missed']} missed, and {m['False alarms']} false alarms. Predicting every company as non-bankrupt would achieve {1-a.mean():.1%} accuracy.")
        c1,c2=st.columns(2)
        with c1: chart(outcome_plot(m),'decision_outcomes',420,legend_y=-.3,bottom_margin=105)
        with c2:
            cm=confusion_matrix(a,h,labels=[0,1]); f=px.imshow(cm,text_auto=True,color_continuous_scale=['#F0F4F8',BLUE],x=['Not flagged','Flagged'],y=['Non-bankrupt','Bankrupt'],title='Confusion matrix: actual vs predicted'); f.update_layout(coloraxis_showscale=False); chart(f,'decision_cm',420)
        f=go.Figure()
        for cls,name,color in [(0,'Non-bankrupt',GRAY),(1,'Bankrupt',RED)]:
            f.add_histogram(x=p[a==cls],name=name,marker_color=color,opacity=.7,histnorm='percent',xbins=dict(start=0,end=1.01,size=.05))
        f.add_vline(x=threshold,line_dash='dash',line_color=BLUE,annotation_text=f'Cutoff {threshold:.2f}'); f.update_layout(title='How scores differ between actual classes',barmode='overlay',xaxis_title='Predicted bankruptcy score',yaxis_title='Share within class (%)'); chart(f,'decision_scores',310)
        st.caption('Each class is normalized separately so rare bankruptcies remain visible. Scores to the right of the cutoff trigger alerts.')
        c1,c2=st.columns(2)
        with c1: chart(pr_plot(a,p,h),'decision_pr')
        with c2:
            ts=np.linspace(0,1,101); rows=[(t,int(((p>=t)&(a==1)).sum()),int(((p>=t)&(a==0)).sum())) for t in ts]; f=px.line(pd.DataFrame(rows,columns=['Cutoff','Detected','False alarms']),x='Cutoff',y=['Detected','False alarms'],color_discrete_sequence=[TEAL,GOLD],title='Alerts as the cutoff changes'); f.add_vline(x=threshold,line_dash='dash'); chart(f,'decision_tradeoff')
        st.caption(f"Ranking does not change with the cutoff: ROC AUC {m['ROC AUC']:.3f} · Average precision {m['Average precision']:.3f}. F1 at this cutoff: {m['F1']:.3f}.")

with t3:
    st.header('Which training strategy improves prediction?')
    st.write('Compare the original model with four interventions on validation data. A strategy may detect more bankruptcies but also generate more false alarms, or improve ranking without improving the saved decisions.')
    l,r=st.columns([1,3.6],gap='large')
    with l:
        fam=family_control('compare_family',[f for f in FAMILIES if any(k.startswith(f+'_') for k in keys)])
        rule=st.radio('Decision rule',['Saved predictions','Common cutoff'],key='compare_rule')
        cutoff=st.slider('Common cutoff',0.,1.,.5,.01,disabled=rule=='Saved predictions')
    with r:
        rows=[]; cohort=[]
        for k in keys:
            if not k.startswith(fam+'_'): continue
            d=val[val.model_name==k]; a=d.actual.to_numpy(); p=d.predicted_prob.to_numpy(); h=d.predicted_class.to_numpy() if rule=='Saved predictions' else (p>=cutoff).astype(int)
            rows.append({'Strategy':METHODS[k.split('_',1)[1]],**metrics(a,p,h)}); cohort.append((len(a),int(a.sum())))
        results=pd.DataFrame(rows)
        if len(set(cohort))>1: st.warning('Validation cohort sizes or class counts differ; direct comparisons may be misleading.')
        st.caption('Saved predictions may use different cutoffs. Common cutoff applies the same score rule, not necessarily the same risk level.')
        for c,(_,row) in zip(st.columns(len(results)),results.iterrows()):
            with c:
                st.markdown('**'+row.Strategy+'**'); st.metric('Detected',f"{row.Detected} / {row.Detected+row.Missed}"); st.metric('False alarms',str(row['False alarms']))
        f=px.bar(results,x='Strategy',y=['Recall','Precision','Accuracy'],barmode='group',text_auto='.0%',color_discrete_sequence=[TEAL,BLUE,GRAY],title='Detection, alert quality and overall accuracy'); f.update_yaxes(tickformat='.0%',range=[0,1.12]); chart(f,'strategy_rates',350)
        st.caption('Recall = share of bankruptcies detected. Precision = share of alerts that are actual bankruptcies. Accuracy = share of all correct decisions.')
        f=px.bar(results,x='Strategy',y=['Detected','Missed','False alarms'],barmode='group',text_auto=True,color_discrete_sequence=[TEAL,RED,GOLD],title='What each strategy means in numbers of companies'); chart(f,'strategy_counts',330)
        base=results[results.Strategy=='Baseline']
        if not base.empty and len(set(cohort))==1:
            b=base.iloc[0]; delta=results[results.Strategy!='Baseline'].copy(); delta['Extra bankruptcies detected']=delta.Detected-b.Detected; delta['Extra false alarms']=delta['False alarms']-b['False alarms']; delta['Change in average precision']=delta['Average precision']-b['Average precision']
            st.subheader('What changed compared with the baseline?')
            for _,row in delta.iterrows():
                st.write(f"**{row.Strategy}:** {row['Extra bankruptcies detected']:+d} detected bankruptcies; {row['Extra false alarms']:+d} false alarms; {row['Change in average precision']:+.3f} average precision.")
            st.caption('Count differences assume matching validation companies; equal class counts alone do not establish identical cohorts.')
        f=px.bar(results,x='Strategy',y=['ROC AUC','Average precision'],barmode='group',text_auto='.3f',color_discrete_sequence=[BLUE,TEAL],title='Ranking quality independent of cutoff'); f.update_yaxes(range=[0,1.12]); chart(f,'strategy_rank',330)
        st.dataframe(results,width='stretch',hide_index=True,column_config={k:st.column_config.NumberColumn(format='%.3f') for k in ['Accuracy','Recall','Precision','F1','ROC AUC','Average precision','Brier score']})
        st.subheader('Are the scores reliable as probabilities?')
        f=go.Figure(); f.add_scatter(x=[0,1],y=[0,1],name='Perfect reliability',line=dict(color=GRAY,dash='dash'))
        for k in keys:
            if not k.startswith(fam+'_'): continue
            d=val[val.model_name==k]; b=pd.DataFrame({'score':d.predicted_prob,'actual':d.actual}); b['bin']=pd.cut(b.score,np.linspace(0,1,11),include_lowest=True); g=b.groupby('bin',observed=True).agg(score=('score','mean'),rate=('actual','mean'),n=('actual','size')); name=METHODS[k.split('_',1)[1]]
            f.add_scatter(x=g.score,y=g.rate,mode='lines+markers',name=name,marker=dict(color=STRATEGY_COLORS[name]),customdata=g.n,hovertemplate='Mean score %{x:.1%}<br>Observed rate %{y:.1%}<br>Companies %{customdata}<extra>'+name+'</extra>')
        f.update_layout(title='Predicted scores versus observed bankruptcy rates',xaxis_title='Mean predicted score',yaxis_title='Observed bankruptcy rate'); f.update_xaxes(range=[0,1],tickformat='.0%'); f.update_yaxes(range=[0,1],tickformat='.0%'); chart(f,'reliability',390)
        st.caption('Closer to the diagonal indicates better agreement. Small bins are uncertain. Brier score measures squared probability error (lower is better). This is a diagnostic, not probability recalibration.')

@st.cache_data
def read_test(path,mtime):
    return pd.read_csv(path)

with t4:
    st.header('What happens on companies the models have not seen?')
    st.write('Inspect saved held-out predictions for each model family. The operating point is fixed: this section evaluates decisions rather than tuning them on the test set.')
    l,r=st.columns([1,3.6],gap='large')
    with l:
        fam=family_control('test_family',list(FAMILIES))
        strategy=st.radio('Training strategy',list(METHODS),format_func=lambda k:METHODS[k],key='test_strategy_'+fam)
    with r:
        slug=f'{fam}_{strategy}'; candidates=[ROOT/'predictions'/f'{slug}_test_predictions.csv',ROOT/'models'/f'{slug}_test_predictions.csv']
        combined=[ROOT/'predictions/all_test_predictions_combined.csv',ROOT/'models/all_test_predictions_combined.csv']
        d=None; source=None
        for path in combined:
            if path.exists():
                raw=read_test(str(path),path.stat().st_mtime_ns)
                if 'model_name' in raw and slug in set(raw.model_name): d=raw[raw.model_name==slug].copy(); source=path; break
        if d is None:
            for path in candidates:
                if path.exists(): d=read_test(str(path),path.stat().st_mtime_ns); source=path; break
        if d is None:
            st.info(f'No saved held-out predictions found for {FAMILIES[fam]} — {METHODS[strategy]}.')
            st.write('Export predictions from the fitted model on the untouched test split using the decision rule selected on validation data. The dashboard will display them automatically.')
            st.code(f'predictions/{slug}_test_predictions.csv',language=None)
            st.caption('Required columns: actual, predicted_prob, predicted_class. Optional: company_id, threshold. Alternatively use predictions/all_test_predictions_combined.csv with model_name. Balanced Random Forest is intentionally excluded.')
        elif not {'actual','predicted_prob','predicted_class'}.issubset(d.columns) or d.empty:
            st.error('Test artifact is empty or missing required prediction columns.')
        else:
            a=d.actual.to_numpy(); p=d.predicted_prob.to_numpy(); h=d.predicted_class.to_numpy(); m=metrics(a,p,h); kpis(m)
            st.caption(f'{len(a):,} held-out companies · {a.mean():.2%} bankrupt · Source: {source.name}')
            st.write(f"ROC AUC **{m['ROC AUC']:.3f}** · Average precision **{m['Average precision']:.3f}** · F1 **{m['F1']:.3f}** · Brier score **{m['Brier score']:.3f}**")
            c1,c2=st.columns(2)
            with c1: chart(outcome_plot(m),'test_outcomes')
            with c2: chart(pr_plot(a,p,h),'test_pr')
            outcome=np.select([(a==0)&(h==0),(a==0)&(h==1),(a==1)&(h==0),(a==1)&(h==1)],list(OUTCOMES),default='Unknown')
            errors=pd.DataFrame({'Outcome':outcome,'Score':p,'Prediction row':np.arange(len(a))})
            if 'company_id' in d: errors['Company ID']=d.company_id.to_numpy()
            f=px.box(errors,x='Outcome',y='Score',color='Outcome',points='all',color_discrete_map=OUTCOMES,category_orders={'Outcome':list(OUTCOMES)},title='Scores for correct and incorrect decisions'); f.update_layout(showlegend=False)
            if 'threshold' in d and d.threshold.nunique()==1:
                t=float(d.threshold.iloc[0]); f.add_hline(y=t,line_dash='dash',annotation_text=f'Saved cutoff {t:.2f}'); errors['Distance from cutoff']=p-t
            chart(f,'test_errors',370)
            choice=st.radio('Inspect outcome',list(OUTCOMES),horizontal=True,key='test_outcome'); st.dataframe(errors[errors.Outcome==choice].sort_values('Score',ascending=False),width='stretch',hide_index=True)
            st.write(f"**What can we trust?** This saved decision rule detected {m['Detected']} bankruptcies, missed {m['Missed']} and raised {m['False alarms']} false alarms. Ranking, probability reliability and operational usefulness remain distinct; a small positive class limits confidence in the estimates.")
