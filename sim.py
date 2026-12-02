import numpy as np, pandas as pd
rng = np.random.default_rng(2026)
N_CUST, N_AGENT, N_MULE = 20000, 600, 250
DAYS = 90
N_LEGIT = 295000
# --- customers
tenure = rng.gamma(2.0, 250, N_CUST).clip(5, 2500)          # days of account age
base_amt = np.exp(rng.normal(np.log(12000), 0.6, N_CUST))      # FCFA typical amount
balance0 = base_amt * rng.uniform(1.5, 12, N_CUST)
mules = rng.choice(N_CUST, N_MULE, replace=False)
types = ['CASH_IN','CASH_OUT','TRANSFER','PAYMENT','AIRTIME']
p_types = [0.24,0.30,0.22,0.14,0.10]

rows=[]
# --- legitimate transactions
t = np.sort(rng.uniform(0, DAYS*24, N_LEGIT))
hour_w = np.array([.2,.1,.1,.1,.2,.5,1.2,2,2.5,2.5,2.4,2.3,2.4,2.3,2.2,2.2,2.3,2.5,2.4,2,1.4,.9,.5,.3]); hour_w/=hour_w.sum()
hrs = rng.choice(24, N_LEGIT, p=hour_w); days = rng.integers(0, DAYS, N_LEGIT)
t = days*24 + hrs + rng.uniform(0,1,N_LEGIT)
sender = rng.choice(N_CUST, N_LEGIT)
ty = rng.choice(types, N_LEGIT, p=p_types)
amt = base_amt[sender]*np.exp(rng.normal(0,0.7,N_LEGIT))
dest = np.where(ty=='TRANSFER', rng.choice(N_CUST, N_LEGIT), N_CUST + rng.integers(0,N_AGENT,N_LEGIT))
# legit: mule accounts also receive some legit money
newb = (ty=='TRANSFER') & (rng.random(N_LEGIT)<0.22)
dev = rng.random(N_LEGIT)<0.035
legit = pd.DataFrame(dict(t=t,sender=sender,type=ty,amount=amt,dest=dest,new_benef=newb.astype(int),device_changed=dev.astype(int),fraud=0,pattern=''))

# --- fraud events (3 typologies)
F=[]
n_ev = 1700
for k in range(n_ev):
    pat = rng.choice(['takeover','social_eng','agent_cashout'], p=[.40,.38,.22])
    v = rng.integers(0,N_CUST)
    day = rng.integers(0,DAYS)
    if pat=='takeover':
        h = rng.choice([0,1,2,3,4,5,22,23,10,14,16], p=[.12,.12,.12,.1,.08,.06,.07,.08,.09,.09,.07])
        nt = rng.choice([1,2,3], p=[.5,.3,.2]); dev_p=.88; nb_p=.95
    elif pat=='social_eng':
        h = rng.integers(7,21); nt = rng.choice([1,2],p=[.75,.25]); dev_p=.05; nb_p=.9
    else:
        h = rng.integers(0,24); nt = rng.choice([2,3,4,5],p=[.3,.3,.25,.15]); dev_p=.1; nb_p=.3
    t0 = day*24+h+rng.uniform(0,1)
    for j in range(nt):
        if pat=='agent_cashout': ty_f='CASH_OUT'
        else: ty_f = rng.choice(['TRANSFER','CASH_OUT','PAYMENT'],p=[.7,.2,.1]) if pat=='takeover' else 'TRANSFER'
        share = rng.uniform(.5,.98) if pat=='takeover' else rng.uniform(.2,.7)
        a = min(balance0[v]*share, balance0[v]) if pat!='agent_cashout' else base_amt[v]*np.exp(rng.normal(0.2,.6))
        d = rng.choice(mules) if (ty_f=='TRANSFER' and rng.random()<.6) else (rng.integers(0,N_CUST) if ty_f=='TRANSFER' else N_CUST+rng.integers(0,N_AGENT))
        F.append((t0+j*rng.uniform(.02,.4), v, ty_f, a, d, int(rng.random()<nb_p and ty_f=='TRANSFER' or (ty_f!='TRANSFER' and rng.random()<.2)), int(rng.random()<dev_p), 1, pat))
fr = pd.DataFrame(F, columns=legit.columns)
df = pd.concat([legit,fr],ignore_index=True).sort_values('t').reset_index(drop=True)
df['hour']=(df.t%24).astype(int); df['day']=(df.t//24).astype(int)
df['is_night']=((df.hour<5)|(df.hour>=22)).astype(int)
df['amount']=df.amount.round(-1).clip(lower=100)
df['sender_tenure_days']=tenure[df.sender]+df.day
df['sender_avg_amount']=base_amt[df.sender]
df['balance_before']=balance0[df.sender]*np.exp(rng.normal(0,.25,len(df)))
df['balance_before']=np.maximum(df.balance_before, df.amount*np.where(df.fraud==1,1.0,1.0)*rng.uniform(1.0,1.8,len(df))*(df.fraud==0)+df.amount*(df.fraud==1)*1.0)
df['amount_to_balance']=df.amount/df.balance_before
df['amount_ratio']=df.amount/df.sender_avg_amount
# destination account age
dest_age=np.where(df.dest<N_CUST, tenure[np.minimum(df.dest,N_CUST-1)], 900.0)
is_mule=np.zeros(N_CUST+N_AGENT,bool); is_mule[mules]=True
dm = is_mule[df.dest]
dest_age = np.where(dm & (rng.random(len(df))<.7), rng.uniform(3,60,len(df)), dest_age)
df['dest_age_days']=dest_age
# velocity features (past 1h / 24h, same sender; inbound 24h for dest)
def count_window(keys, times, w):
    out=np.zeros(len(keys)); order=np.lexsort((times,keys)); k=keys[order]; tt=times[order]
    starts=np.r_[0,np.flatnonzero(k[1:]!=k[:-1])+1,len(k)]
    res=np.zeros(len(k))
    for a,b in zip(starts[:-1],starts[1:]):
        seg=tt[a:b]; res[a:b]=np.arange(b-a)-np.searchsorted(seg,seg-w,side='left')
    out[order]=res; return out
T=df.t.values
df['n_tx_1h']=count_window(df.sender.values,T,1)
df['n_tx_24h']=count_window(df.sender.values,T,24)
df['dest_inbound_24h']=count_window(df.dest.values,T,24)
df['amount_sum_24h']=0.0
df.loc[:,'type']=df['type']
df.drop(columns=['amount_sum_24h','sender','dest'],inplace=True)
df.to_csv('transactions_simulees.csv',index=False)
print(df.shape, df.fraud.mean(), df.groupby('pattern').size().to_dict())
print(df.groupby('type').fraud.mean())
