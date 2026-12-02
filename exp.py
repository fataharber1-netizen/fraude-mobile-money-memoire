import numpy as np, pandas as pd, json, warnings
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.inspection import permutation_importance
plt.rcParams.update({'font.family':'serif','font.size':10})
df=pd.read_csv('transactions_simulees.csv')
df=pd.get_dummies(df,columns=['type'],dtype=int)
beh=['n_tx_1h','n_tx_24h','dest_inbound_24h','new_benef','device_changed','dest_age_days','amount_ratio']
y=df.fraud.values
drop=['fraud','pattern','t','day']
X=df.drop(columns=drop)
feats=list(X.columns)
tr=df.day<55; va=(df.day>=55)&(df.day<60); te=df.day>=60
print(tr.sum(),va.sum(),te.sum(), y[tr].sum(),y[va].sum(),y[te].sum())
def models():
    return {
     'Régression logistique':make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=500,C=1.0)),
     'Forêt aléatoire':RandomForestClassifier(n_estimators=300,min_samples_leaf=3,class_weight='balanced_subsample',n_jobs=-1,random_state=0),
     'Gradient boosting':HistGradientBoostingClassifier(max_iter=300,learning_rate=0.08,max_leaf_nodes=31,l2_regularization=1.0,class_weight='balanced',random_state=0),
    }
def best_thr(yv,s):
    p,r,t=precision_recall_curve(yv,s); f=2*p*r/(p+r+1e-12); i=np.nanargmax(f[:-1]); return t[i]
amt=df.amount.values
def evaluate(name,s_va,s_te,cols=None):
    thr=best_thr(y[va],s_va); pred=(s_te>=thr).astype(int)
    yt=y[te]; tn,fp,fn,tp=confusion_matrix(yt,pred).ravel()
    fraud_amt=amt[te][yt==1].sum(); blocked=amt[te][(pred==1)&(yt==1)].sum()
    cost_review=500*(tp+fp)
    return dict(model=name,pr_auc=average_precision_score(yt,s_te),roc_auc=roc_auc_score(yt,s_te),precision=precision_score(yt,pred),recall=recall_score(yt,pred),f1=f1_score(yt,pred),tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),thr=float(thr),blocked_share=blocked/fraud_amt,net_saving=float(blocked-cost_review),fraud_amt=float(fraud_amt),alert_rate=pred.mean())
res=[];scores={}
for nm,m in models().items():
    m.fit(X[tr],y[tr]); sv=m.predict_proba(X[va])[:,1]; st=m.predict_proba(X[te])[:,1]
    scores[nm]=st; res.append(evaluate(nm,sv,st)); models_fit=None
    if nm=='Gradient boosting': gb=m
    if nm=='Forêt aléatoire': rf=m
# undersampling RF
rs=np.random.default_rng(1); idx=np.flatnonzero(tr.values); pos=idx[y[idx]==1]; neg=rs.choice(idx[y[idx]==0],size=len(pos)*10,replace=False)
sub=np.r_[pos,neg]
rfu=RandomForestClassifier(n_estimators=300,min_samples_leaf=3,n_jobs=-1,random_state=0).fit(X.iloc[sub],y[sub])
nm='Forêt aléatoire + sous-échantillonnage'; scores[nm]=rfu.predict_proba(X[te])[:,1]; res.append(evaluate(nm,rfu.predict_proba(X[va])[:,1],scores[nm]))
# Isolation forest (non supervisé)
iso=IsolationForest(n_estimators=300,contamination=0.01,random_state=0,n_jobs=-1).fit(X[tr])
nm='Isolation Forest (non supervisé)'; sv=-iso.score_samples(X[va]); st=-iso.score_samples(X[te]); scores[nm]=st; res.append(evaluate(nm,sv,st))
# Ablation: sans variables comportementales
Xb=X.drop(columns=beh)
gb2=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.08,max_leaf_nodes=31,l2_regularization=1.0,class_weight='balanced',random_state=0).fit(Xb[tr],y[tr])
ab=evaluate('Gradient boosting sans variables comportementales',gb2.predict_proba(Xb[va])[:,1],gb2.predict_proba(Xb[te])[:,1]); res.append(ab)
# Ablation: sans seuil optimisé -> seuil 0.5
gbs=scores['Gradient boosting']
# permutation importance on test sample
samp=np.random.default_rng(3).choice(np.flatnonzero(te.values),30000,replace=False)
pi=permutation_importance(gb,X.iloc[samp],y[samp],scoring='average_precision',n_repeats=5,random_state=0,n_jobs=-1)
imp=pd.Series(pi.importances_mean,index=feats).sort_values(ascending=False)
# par typologie (recall)
best=max([r for r in res if r['model'] in ['Gradient boosting','Forêt aléatoire','Régression logistique']],key=lambda r:r['pr_auc'])
thr=[r for r in res if r['model']=='Gradient boosting'][0]['thr']
pred=(scores['Gradient boosting']>=thr)
pat=df.pattern.values[te]
bypat={p:float(pred[pat==p].mean()) for p in ['takeover','social_eng','agent_cashout']}
# CV temporel stabilité (3 plis glissants) GB
folds=[(range(0,40),range(40,55)),(range(0,55),range(55,70)),(range(0,70),range(70,90))]
cv=[]
for a,b in folds:
    mtr=df.day.isin(list(a)); mte=df.day.isin(list(b))
    g=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.08,max_leaf_nodes=31,l2_regularization=1.0,class_weight='balanced',random_state=0).fit(X[mtr],y[mtr])
    cv.append(average_precision_score(y[mte],g.predict_proba(X[mte])[:,1]))
out=dict(res=res,imp=imp.head(12).to_dict(),bypat=bypat,cv=cv,n=dict(train=int(tr.sum()),val=int(va.sum()),test=int(te.sum()),fr_train=int(y[tr].sum()),fr_val=int(y[va].sum()),fr_test=int(y[te].sum())),feats=feats)
json.dump(out,open('results.json','w'),indent=1,ensure_ascii=False)
pd.DataFrame(res).round(4).to_csv('results.csv',index=False)
# ---------- figures
C={'Régression logistique':'#555','Forêt aléatoire':'#1f77b4','Gradient boosting':'#d62728','Forêt aléatoire + sous-échantillonnage':'#2ca02c','Isolation Forest (non supervisé)':'#9467bd'}
fig,ax=plt.subplots(figsize=(6,4.2))
for nm,s in scores.items():
    p,r,_=precision_recall_curve(y[te],s); ax.plot(r,p,label=nm,color=C[nm],lw=1.6)
ax.axhline(y[te].mean(),ls=':',c='k',lw=.8); ax.set_xlabel('Rappel'); ax.set_ylabel('Précision'); ax.legend(fontsize=7.5); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig('fig/pr.png',dpi=200); plt.close()
fig,ax=plt.subplots(figsize=(6,4.2))
for nm,s in scores.items():
    f,t_,_=roc_curve(y[te],s); ax.plot(f,t_,label=nm,color=C[nm],lw=1.6)
ax.plot([0,1],[0,1],'k:',lw=.8); ax.set_xlabel('Taux de faux positifs'); ax.set_ylabel('Taux de vrais positifs (rappel)'); ax.legend(fontsize=7.5,loc='lower right'); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig('fig/roc.png',dpi=200); plt.close()
g=[r for r in res if r['model']=='Gradient boosting'][0]
cm=np.array([[g['tn'],g['fp']],[g['fn'],g['tp']]])
fig,ax=plt.subplots(figsize=(4.2,3.6)); ax.imshow(np.log1p(cm),cmap='Blues')
for i in range(2):
    for j in range(2): ax.text(j,i,f'{cm[i,j]:,}'.replace(',',' '),ha='center',va='center',color=('w' if np.log1p(cm[i,j])>0.6*np.log1p(cm.max()) else 'k'),fontsize=11)
ax.set_xticks([0,1],['Légitime','Fraude']); ax.set_yticks([0,1],['Légitime','Fraude']); ax.set_xlabel('Classe prédite'); ax.set_ylabel('Classe réelle'); fig.tight_layout(); fig.savefig('fig/cm.png',dpi=200); plt.close()
lab={'n_tx_1h':'Nb transactions (1 h)','n_tx_24h':'Nb transactions (24 h)','dest_inbound_24h':'Entrants destinataire (24 h)','new_benef':'Nouveau bénéficiaire','device_changed':'Changement d’appareil','dest_age_days':'Ancienneté destinataire','amount_ratio':'Montant / habitude','amount_to_balance':'Montant / solde','amount':'Montant','balance_before':'Solde avant','hour':'Heure','is_night':'Nuit','type_TRANSFER':'Type TRANSFER','type_CASH_OUT':'Type CASH_OUT','type_PAYMENT':'Type PAYMENT','type_CASH_IN':'Type CASH_IN','type_AIRTIME':'Type AIRTIME','sender_tenure_days':'Ancienneté expéditeur','sender_avg_amount':'Montant moyen expéditeur'}
top=imp.head(10)[::-1]
fig,ax=plt.subplots(figsize=(6,3.9)); ax.barh([lab.get(i,i) for i in top.index],top.values,color='#1f77b4'); ax.set_xlabel('Baisse de PR-AUC après permutation'); ax.grid(axis='x',alpha=.3); fig.tight_layout(); fig.savefig('fig/imp.png',dpi=200); plt.close()
d0=pd.read_csv('transactions_simulees.csv')
fig,axs=plt.subplots(1,2,figsize=(7.2,3.4))
tt=d0.groupby('type').fraud.mean()*100; axs[0].bar(tt.index,tt.values,color='#d62728'); axs[0].set_ylabel('Taux de fraude (%)'); axs[0].tick_params(axis='x',rotation=40)
hh=d0.groupby('hour').fraud.mean()*100; axs[1].plot(hh.index,hh.values,marker='o',ms=3,color='#1f77b4'); axs[1].set_xlabel('Heure'); axs[1].set_ylabel('Taux de fraude (%)')
for a in axs: a.grid(alpha=.3)
fig.tight_layout(); fig.savefig('fig/eda.png',dpi=200); plt.close()
# architecture
fig,ax=plt.subplots(figsize=(7.4,2.6)); ax.axis('off')
boxes=['Flux de\ntransactions','Prétraitement et\ningénierie des\nvariables','Découpage\ntemporel\n(train/val/test)','Entraînement\ndes modèles','Optimisation\ndu seuil','Évaluation\n(PR-AUC, coût)']
for i,b in enumerate(boxes):
    x=i*1.25; ax.add_patch(plt.Rectangle((x,0.2),1.05,1.1,fc='#e8f0fa',ec='#1f4e8c',lw=1.2)); ax.text(x+.525,.75,b,ha='center',va='center',fontsize=7.5)
    if i<5: ax.annotate('',xy=(x+1.25,.75),xytext=(x+1.05,.75),arrowprops=dict(arrowstyle='->',color='#1f4e8c'))
ax.set_xlim(-.1,7.5); ax.set_ylim(0,1.5); fig.tight_layout(); fig.savefig('fig/archi.png',dpi=200); plt.close()
print(json.dumps(out['n']))
for r in res: print({k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()})
print(imp.head(10)); print(bypat); print(cv)
