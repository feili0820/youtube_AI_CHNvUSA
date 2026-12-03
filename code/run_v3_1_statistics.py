# -*- coding: utf-8 -*-
"""BERTopic v1.1: compact verification and v3.1 statistical revision.
Input: 02_统计分析精简数据_2175.csv from frozen v1.1 artifact.
Dependencies: numpy scipy statsmodels matplotlib (no pandas required).
Usage: python run_v3_1_statistics.py --input /path/to/02_统计分析精简数据_2175.csv --output /path/output
Only D1-D4 enter inference (n=1,798); D0 stays descriptive.
"""
import argparse, csv, json, math, os, sys, warnings, platform
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime
import numpy as np
import scipy.stats as st
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import NegativeBinomial
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

p=argparse.ArgumentParser()
p.add_argument('--input',required=True)
p.add_argument('--output',required=True)
args=p.parse_args()
OUT=Path(args.output); RESULTS=OUT/'results'; FIG=OUT/'figures'; RESULTS.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True)

def dump(name,rows,fieldnames=None):
    path=RESULTS/name
    rows=list(rows)
    if fieldnames is None: fieldnames=list(rows[0].keys()) if rows else ['empty']
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fieldnames,extrasaction='ignore');w.writeheader();w.writerows(rows)
    return path

def val(r,k):
    return float(r[k]) if r.get(k,'') not in ('',None) else float('nan')

with open(args.input,encoding='utf-8-sig',newline='') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==2175 and len(set(x['doc_key'] for x in rows))==2175
cnt=Counter(x['strategic_dimension'] for x in rows)
assert cnt=={'D1':891,'D2':562,'D3':261,'D4':84,'D0':377},cnt
D=['D1','D2','D3','D4'];MED=['KBS','SBS','MBC'];COU=['中国','美国','中美']; YEARS=['2024','2025','2026'];HALVES=['2024H1','2024H2','2025H1','2025H2','2026H1']
rs=[r for r in rows if r['strategic_dimension'] in D]
n=len(rs);assert n==1798
for r in rs:
    r['year']=r['published_date_kst'][:4]
    r['halfyear']=r['year']+'H'+('1' if int(r['published_date_kst'][5:7])<=6 else '2')
    published=datetime.strptime(r['published_date_kst'],'%Y-%m-%d %H:%M:%S')
    stamp=datetime.fromisoformat(r['stats_collected_at_utc']).replace(tzinfo=None)
    # publication is KST; stamp is UTC, add UTC->KST offset +9h to snapshot
    r['age_days']=(stamp-published).total_seconds()/86400+9/24
    assert r['age_days']>0
    r['nwords']=val(r,'total_eojeol_v2');r['views']=val(r,'viewCount');r['comments']=val(r,'commentCount')
    r['duration']=val(r,'duration_seconds')
    r['log_age']=math.log(r['age_days']);r['log_duration']=math.log(r['duration'])
    r['log_text']=math.log1p(r['nwords']);r['log_views']=math.log1p(r['views']);r['log_comments']=math.log1p(r['comments']) if math.isfinite(r['comments']) else float('nan')
    r['per1000']=1000*r['comments']/r['views'] if math.isfinite(r['comments']) and r['views']>0 else float('nan')
# Warning: displayed 2026 ends at June 30 by frozen research design, not full 2026.

# A1: descriptive statistics length and engagement
lenrows=[];engrows=[]
for grp in ['ALL']+D:
    r0=rs if grp=='ALL' else [r for r in rs if r['strategic_dimension']==grp]
    for var in ['nwords']:
        a=np.array([r[var] for r in r0 if math.isfinite(r[var])])
        lenrows.append(dict(group=grp,n=len(a),minimum=int(a.min()),maximum=int(a.max()),mean=round(float(a.mean()),3),median=float(np.median(a)),std=float(a.std(ddof=1)),q1=float(np.quantile(a,.25)),q3=float(np.quantile(a,.75))))
    for var in ['views','comments','per1000']:
        a=np.array([r[var] for r in r0 if math.isfinite(r[var])])
        engrows.append(dict(group=grp,metric=var,n=len(a),minimum=float(a.min()),maximum=float(a.max()),mean=float(a.mean()),median=float(np.median(a)),q1=float(np.quantile(a,.25)),q3=float(np.quantile(a,.75)),p99=float(np.quantile(a,.99))))
dump('01_文本长度_最小最大平均中位_含四分位.csv',lenrows)
dump('02_观看评论与评论率_描述统计.csv',engrows)

# A2: distribution and chi-square for media, country, year, half-year (descriptive only for half-year)
chirows=[]
for key,levels in [('media',MED),('human_country',COU),('year',YEARS),('halfyear',HALVES)]:
    table=np.zeros((len(levels),4),int)
    for r in rs:table[levels.index(r[key]),D.index(r['strategic_dimension'])]+=1
    assert table.sum()==1798
    obs=[]
    for i,level in enumerate(levels):
        for j,dim in enumerate(D):
            obs.append(dict(variable=key,group=level,dimension=dim,n=int(table[i,j]),group_n=int(table[i].sum()),within_group_pct=float(100*table[i,j]/table[i].sum())))
    dump(f'03_{key}_组内D构成.csv',obs)
    if key!='halfyear':
        stat,pv,df_,expected=st.chi2_contingency(table,correction=False)
        v=np.sqrt(stat/(table.sum()*min(table.shape[0]-1,table.shape[1]-1)))
        chirows.append(dict(variable=key,chi2=float(stat),df=int(df_),p=float(pv),cramers_v=float(v),min_expected=float(expected.min()),small_cells=int(np.sum(expected<5)),n=int(table.sum())))
dump('03_媒体国别年份_卡方检验.csv',chirows)
# quarterly distributions are supplementary descriptive checks (not regression covariates)
quarters=[f'{yy}Q{q}' for yy in ['2024','2025','2026'] for q in (range(1,3) if yy=='2026' else range(1,5))]
quarters_rows=[]
for q in quarters:
    sub=[r for r in rs if r['published_quarter']==q]
    for dim in D:
        n_qd=sum(r['strategic_dimension']==dim for r in sub)
        quarters_rows.append(dict(quarter=q,dimension=dim,n=n_qd,quarter_n=len(sub),within_quarter_pct=100*n_qd/len(sub) if sub else None))
dump('03_附录季度构成_仅描述.csv',quarters_rows)
# D0 excluded from inference but retain transparent sampling/coverage audit.
coverage=[]
for fac,levels in [('media',MED),('human_country',COU)]:
 for lev in levels:
    sub=[r for r in rows if r[fac]==lev]
    nD0=sum(r['strategic_dimension']=='D0' for r in sub)
    nout=sum(r['raw_topic_30']=='-1' for r in sub)
    coverage.append(dict(variable=fac,group=lev,full_n=len(sub),D1_D4_n=len(sub)-nD0,D0_n=nD0,D0_pct=100*nD0/len(sub),raw_outlier_n=nout,D0_boundary_n=nD0-nout))
dump('03_D0覆盖率_只做描述不推断.csv',coverage)

# A3: description of within-country composition separately by media
cross=[]
for m in MED:
 for c in COU:
  group=[r for r in rs if r['media']==m and r['human_country']==c]
  for dim in D:
   count=sum(x['strategic_dimension']==dim for x in group)
   cross.append(dict(media=m,country=c,dimension=dim,n=count,group_n=len(group),pct=100*count/len(group) if group else None))
dump('03_媒体国别联合构成.csv',cross)

# A4: nonparametric tests; mean vs median do not alter these rank tests
krows=[]
for metric in ['nwords','views','comments','per1000']:
    arrays=[np.array([r[metric] for r in rs if r['strategic_dimension']==z and math.isfinite(r[metric])]) for z in D]
    kw=st.kruskal(*arrays)
    nn=sum(map(len,arrays))
    eps=max(0,float((kw.statistic-4+1)/(nn-4)))
    krows.append(dict(metric=metric,n=nn,H=float(kw.statistic),df=3,p=float(kw.pvalue),epsilon_squared=eps))
dump('04_非参数Kruskal_Wallis.csv',krows)
corr=[]
for a,b in [('views','comments'),('views','per1000'),('nwords','views'),('nwords','comments')]:
 for dim in ['ALL']+D:
  sub=rs if dim=='ALL' else [r for r in rs if r['strategic_dimension']==dim]
  pair=[(r[a],r[b]) for r in sub if math.isfinite(r[a]) and math.isfinite(r[b])]
  aa,bb=zip(*pair)
  rho,pv=st.spearmanr(aa,bb)
  corr.append(dict(group=dim,x=a,y=b,n=len(pair),rho=float(rho),p=float(pv)))
dump('04_Spearman相关.csv',corr)

# helpers for matrix model: drop first level, reference categories KBS, 中国, 2024, D1.
def dummies(records,key,levels):
    return np.column_stack([[1. if r[key]==v else 0. for r in records] for v in levels[1:]]).astype(float)

def design(records,parts,ref_labels=False):
    cols=[np.ones(len(records))];labels=['Intercept']
    if 'media' in parts:
        a=dummies(records,'media',MED)
        for j in range(a.shape[1]):cols.append(a[:,j]);labels.append('media:'+MED[j+1])
    if 'country' in parts:
        a=dummies(records,'human_country',COU)
        for j in range(a.shape[1]):cols.append(a[:,j]);labels.append('country:'+COU[j+1])
    if 'year' in parts:
        a=dummies(records,'year',YEARS)
        for j in range(a.shape[1]):cols.append(a[:,j]);labels.append('year:'+YEARS[j+1])
    if 'D' in parts:
        a=dummies(records,'strategic_dimension',D)
        for j in range(a.shape[1]):cols.append(a[:,j]);labels.append('dimension:'+D[j+1])
    for feature in ['log_age','log_duration','log_text','log_views']:
        if feature in parts:
            cols.append(np.array([r[feature] for r in records],dtype=float));labels.append(feature)
    return np.column_stack(cols),labels

# B: multinomial logit: Media only vs Media+Country, +Year, +Text
my=np.array([D.index(r['strategic_dimension']) for r in rs],dtype=int)
Bspec=[('B_Media',['media']),('B0_Media_Country',['media','country']),('B1_Plus_Year',['media','country','year']),('B2_Plus_Text',['media','country','year','log_text'])]
Bmodels={};Brecords=[]
for tag,terms in Bspec:
    xx,names=design(rs,terms)
    with warnings.catch_warnings(record=True) as ww:
        warnings.simplefilter('always')
        fit=sm.MNLogit(my,xx).fit(method='newton',maxiter=300,disp=False)
    if not fit.mle_retvals.get('converged'):print('WARNING: MNLogit',tag,'not converged')
    Bmodels[tag]=(fit,names)
    Brecords.append(dict(model=tag,n=len(my),free_coefficients=int(fit.params.size),llf=float(fit.llf),AIC=float(fit.aic),BIC=float(fit.bic),AIC_per_video=float(fit.aic/len(my)),BIC_per_video=float(fit.bic/len(my)),McFadden_pseudoR2=float(fit.prsquared),converged=bool(fit.mle_retvals.get('converged'))))
for i,rec in enumerate(Brecords):
 rec['delta_AIC_vs_media_only']=rec['AIC']-Brecords[0]['AIC']
 rec['delta_BIC_vs_media_only']=rec['BIC']-Brecords[0]['BIC']
dump('05_MNLogit_媒体基准至文本增量.csv',Brecords)
BLR=[]
for older,newer in zip(Bspec[:-1],Bspec[1:]):
 f0=Bmodels[older[0]][0];f1=Bmodels[newer[0]][0];test=2*(f1.llf-f0.llf);df_=f1.params.size-f0.params.size
 BLR.append(dict(from_model=older[0],to_model=newer[0],LR_chi2=float(test),df=int(df_),p=float(st.chi2.sf(test,df_)),AIC_improvement=float(f0.aic-f1.aic),BIC_improvement=float(f0.bic-f1.bic),delta_pseudo_R2=float(f1.prsquared-f0.prsquared)))
dump('05_MNLogit_嵌套模型LR增量检验.csv',BLR)

# Avg marginal standardized predictions for B0 & B1 over all other covariates
stand=[]
for model_id in ['B0_Media_Country','B1_Plus_Year']:
    terms=dict(Bspec)[model_id];f=Bmodels[model_id][0]
    for factor,levels in [('media',MED),('human_country',COU)]:
      for level in levels:
        changed=[dict(r,**{factor:level}) for r in rs]
        xr,_=design(changed,terms)
        pr=np.asarray(f.predict(xr)).mean(axis=0)
        for i,dim in enumerate(D):stand.append(dict(model=model_id,factor=factor,group=level,dimension=dim,adjusted_probability=float(pr[i])))
dump('05_MNLogit_调整后类别预测概率.csv',stand)
# B1 coefficients RRR (large first-year D4 imprecision emphasized)
coef=[]
f,names=Bmodels['B1_Plus_Year']
for j,dim in enumerate(D[1:]):
 for i,name in enumerate(names):
  beta=float(f.params[i,j]);se=float(f.bse[i,j]);ci=(beta-1.96*se,beta+1.96*se)
  coef.append(dict(target_vs_D1=dim,term=name,beta=beta,RRR=float(np.exp(beta)),CI_lo=float(np.exp(ci[0])),CI_hi=float(np.exp(ci[1])),p=float(f.pvalues[i,j])))
dump('05_MNLogit_B1_RRR.csv',coef)

# C cumulative views: base tech controls, then each main factor block
Cspec=[('C0_controls',['log_age','log_duration','log_text']),('C1_plus_media',['log_age','log_duration','log_text','media']),('C2_plus_country',['log_age','log_duration','log_text','media','country']),('C3_plus_dimension',['log_age','log_duration','log_text','media','country','D'])]
Cy=np.array([r['log_views'] for r in rs]);Cmodels={};Crecords=[]
for tag,terms in Cspec:
    x,names=design(rs,terms);fit=sm.OLS(Cy,x).fit(cov_type='HC3');Cmodels[tag]=(fit,names)
    Crecords.append(dict(model=tag,n=len(Cy),k=len(names),R2=float(fit.rsquared),adjusted_R2=float(fit.rsquared_adj),AIC=float(fit.aic),BIC=float(fit.bic),RMSE_log=float(np.sqrt(np.mean(fit.resid**2)))))
for i,rec in enumerate(Crecords):
 rec['delta_R2']=rec['R2']-(Crecords[i-1]['R2'] if i else 0)
 rec['delta_AIC_vs_previous']=(rec['AIC']-Crecords[i-1]['AIC']) if i else None
dump('06_观看量_逐步加入变量_模型比较.csv',Crecords)
# Wald robust joint for added blocks
cw=[]
for (a,b),terms in [(('C0_controls','C1_plus_media'),['media']), (('C1_plus_media','C2_plus_country'),['country']), (('C2_plus_country','C3_plus_dimension'),['dimension'])]:
 f,names=Cmodels[b]
 indices=[i for i,name in enumerate(names) if name.split(':')[0] in terms]
 R=np.zeros((len(indices),len(names)))
 for j,k in enumerate(indices):R[j,k]=1
 res=f.wald_test(R,scalar=True)
 cw.append(dict(from_model=a,to_model=b,factor=terms[0],Wald_chi2=float(res.statistic),df=len(indices),p=float(res.pvalue)))
dump('06_观看量_稳健Wald增量检验.csv',cw)
cc=[]
f,names=Cmodels['C3_plus_dimension']
for i,name in enumerate(names):
 lo,hi=f.conf_int()[i]
 cc.append(dict(term=name,beta=float(f.params[i]),exp_beta=float(np.exp(f.params[i])),CI_lo=float(np.exp(lo)),CI_hi=float(np.exp(hi)),p_HC3=float(f.pvalues[i])))
dump('06_观看量_C3_HC3系数.csv',cc)
# unique incremental D despite insertion order
base_c2=Cmodels['C2_plus_country'][0];Dmodel=Cmodels['C3_plus_dimension'][0]

# Comment models: include log_views as flexible covariate, step media country dimension
rc=[r for r in rs if math.isfinite(r['comments'])]
assert len(rc)==1797
Dy=np.array([r['comments'] for r in rc]);Dns=[]
Dspec=[('E0_controls',['log_age','log_duration','log_text','log_views']),('E1_plus_media',['log_age','log_duration','log_text','log_views','media']),('E2_plus_country',['log_age','log_duration','log_text','log_views','media','country']),('E3_plus_dimension',['log_age','log_duration','log_text','log_views','media','country','D'])]
Emodels={};Erecords=[]
for tag,terms in Dspec:
    x,names=design(rc,terms)
    with warnings.catch_warnings(record=True) as ww:
        warnings.simplefilter('always')
        fit=NegativeBinomial(Dy,x,loglike_method='nb2').fit(method='bfgs',maxiter=400,disp=False)
    if not fit.mle_retvals.get('converged'):print('WARNING: NB2',tag,'not converged')
    Emodels[tag]=(fit,names)
    Erecords.append(dict(model=tag,n=len(rc),k=len(names)+1,llf=float(fit.llf),AIC=float(fit.aic),BIC=float(fit.bic),alpha=float(fit.params[-1]),converged=bool(fit.mle_retvals.get('converged'))))
for i,rec in enumerate(Erecords):
 rec['delta_AIC_vs_previous']=(rec['AIC']-Erecords[i-1]['AIC']) if i else None
 if i:
  old=Emodels[Erecords[i-1]['model']][0];cur=Emodels[rec['model']][0]
  z=2*(cur.llf-old.llf); df_=len(cur.params)-len(old.params)
  rec['LR_chi2_added']=float(z);rec['LR_df_added']=int(df_);rec['LR_p_added']=float(st.chi2.sf(z,df_))
dump('07_评论数_NB2_逐步加入变量.csv',Erecords)
fc,names=Emodels['E3_plus_dimension']
ci=fc.conf_int();cb=[]
for i,name in enumerate(names+['alpha']):
 lo,hi=ci[i];beta=float(fc.params[i]);isalpha=name=='alpha'
 cb.append(dict(term=name,beta=beta,IRR=float(np.exp(beta)) if not isalpha else None,CI_lo=float(np.exp(lo)) if not isalpha else float(lo),CI_hi=float(np.exp(hi)) if not isalpha else float(hi),p=float(fc.pvalues[i])))
dump('07_评论数_E3_IRR.csv',cb)

# Ratio alternative: descriptive comments/1k views, NB offset vs flexible log views.
xo,offnames=design(rc,['log_age','log_duration','log_text','media','country','D'])
with warnings.catch_warnings(record=True) as ww:
    warnings.simplefilter('always')
    fit_off=NegativeBinomial(Dy,xo,loglike_method='nb2',offset=np.log(np.array([r['views'] for r in rc]))).fit(method='bfgs',maxiter=400,disp=False)
fullx,fullnames=design(rc,E3_terms:=dict(Dspec)['E3_plus_dimension'])
view_idx=fullnames.index('log_views');elasticity=float(fc.params[view_idx]);elasticity_se=float(fc.bse[view_idx])
compare_rate=[dict(spec='E3_flexible_log1p_views',n=1797,AIC=float(fc.aic),BIC=float(fc.bic),llf=float(fc.llf),views_elasticity=elasticity,views_elasticity_se=elasticity_se,alpha=float(fc.params[-1])),dict(spec='NB_offset_log_views',n=1797,AIC=float(fit_off.aic),BIC=float(fit_off.bic),llf=float(fit_off.llf),views_elasticity=1.0,views_elasticity_se=0.0,alpha=float(fit_off.params[-1]))]
# these specs are close but not exactly nested due log1p(view) vs log(view); AIC used only descriptively
for z in compare_rate:z['note']='different log_views transform; do not interpret AIC difference as strict nested LR test'
dump('08_评论率_NB_offset对照.csv',compare_rate)
offcoef=[];ci=fit_off.conf_int()
for i,name in enumerate(offnames+['alpha']):
 lo,hi=ci[i];beta=float(fit_off.params[i]);isalpha=name=='alpha'
 offcoef.append(dict(term=name,beta=beta,IRR=float(np.exp(beta)) if not isalpha else None,CIlo=float(np.exp(lo)) if not isalpha else float(lo),CIhi=float(np.exp(hi)) if not isalpha else float(hi),p=float(fit_off.pvalues[i])))
dump('08_评论率_NB_offset系数.csv',offcoef)

# robustness: atypical spike and M17 uncertainty, same model spec as C3
rob=[];q99=float(np.quantile([r['views'] for r in rs],0.99))
for tag,subset in [('main',rs),('remove_views_gt99pct',[r for r in rs if r['views']<=q99]),('exclude_M17',[r for r in rs if r['middle_topic_id']!='M17'])]:
    XX,NN=design(subset,Cspec[-1][1]);Y=np.array([r['log_views'] for r in subset]);fit=sm.OLS(Y,XX).fit(cov_type='HC3')
    for i,nm in enumerate(NN):
       if nm.startswith('dimension:'):
        lo,hi=fit.conf_int()[i];rob.append(dict(spec=tag,n=len(subset),term=nm,exp_beta=float(np.exp(fit.params[i])),CIlo=float(np.exp(lo)),CIhi=float(np.exp(hi)),p=float(fit.pvalues[i]),R2=float(fit.rsquared)))
dump('09_观看量_极端值与M17敏感性.csv',rob)

# figs: no misleading inferential time-series; five semesters are descriptive only.
for fp in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc','/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc']:
 if os.path.exists(fp):
  font_manager.fontManager.addfont(fp);plt.rcParams['font.family']=font_manager.FontProperties(fname=fp).get_name();break
plt.rcParams.update({'axes.unicode_minus':False,'font.size':10,'savefig.dpi':180})
colors=['#446DA5','#23A28C','#C28A54','#8359A3']
fig,axes=plt.subplots(1,3,figsize=(14.6,4.3),layout='constrained')
for ax,(fac,levels,title) in zip(axes,[('media',MED,'媒体'),('human_country',COU,'报道国别'),('halfyear',HALVES,'半年分组（仅描述性）')]):
    matrix=np.array([[sum(r[fac]==lvl and r['strategic_dimension']==di for r in rs) for di in D] for lvl in levels],dtype=float)
    proportions=matrix/matrix.sum(axis=1,keepdims=True)*100
    y=np.arange(len(levels));left=np.zeros(len(levels))
    for i,di in enumerate(D):
        bar=ax.barh(y,proportions[:,i],left=left,color=colors[i],label=di)
        for j,v in enumerate(proportions[:,i]):
            if v>=11:ax.text(left[j]+v/2,j,f'{v:.0f}%',ha='center',va='center',fontsize=9,color='white')
        left+=proportions[:,i]
    ax.set_yticks(y,levels);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_title(title);ax.set_xlabel('组内百分比 %');ax.spines[['top','right','left']].set_visible(False)
axes[2].set_yticklabels([f'{x} (n={sum(r["halfyear"]==x for r in rs)})' for x in HALVES])
fig.suptitle('D1—D4战略议题构成：媒体、国别与半年（N=1,798）',fontweight='bold',fontsize=14)
fig.legend(axes[0].get_legend_handles_labels()[0],['D1 技术创新','D2 产业经济','D3 安全治理','D4 国际战略'],ncol=4,loc='lower center',bbox_to_anchor=(.5,-.09),frameon=False)
fig.savefig(FIG/'图1_媒体国别半年_战略议题比例.png',bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained')
x=np.arange(4);wid=.33
mean=[next(z['mean'] for z in lenrows if z['group']==di) for di in D];median=[next(z['median'] for z in lenrows if z['group']==di) for di in D]
ax.bar(x-wid/2,mean,wid,label='均值');ax.bar(x+wid/2,median,wid,label='中位数');ax.set_xticks(x,D);ax.set_ylabel('韩语어절数');ax.legend(frameon=False);ax.set_title('平均值与中位数可能给出不同的文本长度排序');ax.spines[['top','right']].set_visible(False)
for xx,yy in zip(x-wid/2,mean):ax.text(xx,yy+4,f'{yy:.1f}',ha='center',fontsize=8)
for xx,yy in zip(x+wid/2,median):ax.text(xx,yy+4,f'{yy:.0f}',ha='center',fontsize=8)
ax.set_ylim(0,max(mean+median)*1.19)
fig.savefig(FIG/'图2_文本长度_均值中位数比较.png',bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
xb=np.arange(len(Brecords));axes[0].plot(xb,[v['McFadden_pseudoR2'] for v in Brecords],marker='o');axes[0].set_xticks(xb,['仅媒体','媒体+国别','+年份','+文本长度'],rotation=15);axes[0].set_title('多项Logistic逐步拟合：McFadden伪R²');axes[0].set_ylabel('伪R²');axes[0].spines[['top','right']].set_visible(False)
xc=np.arange(len(Crecords));axes[1].plot(xc,[v['R2'] for v in Crecords],marker='o');axes[1].set_xticks(xc,['控制变量','+媒体','+国别','+战略类别'],rotation=15);axes[1].set_title('累计观看量逐步拟合：OLS R²');axes[1].set_ylabel('R²');axes[1].spines[['top','right']].set_visible(False)
fig.savefig(FIG/'图3_两类模型逐步加入变量_拟合改善.png',bbox_inches='tight');plt.close(fig)

# Full report machine summary
manifest={
    'frozen_original_n':2175,'D1_D4_inference_n':n,'D0_descriptive_n':cnt['D0'],
    'year_halfyear':Counter(r['halfyear'] for r in rs),
    'A_descriptive':{'length':lenrows,'chi_square':chirows,'kruskal':krows},
    'B_model':Brecords,'B_increment':BLR,
    'C_model':Crecords,'C_wald':cw,
    'E_model':Erecords,'ratio':compare_rate,
    'files_csv':len(list(RESULTS.glob('*.csv'))),
    'environment':{'python':sys.version,'statsmodels':sm.__version__,'numpy':np.__version__}
}
(OUT/'results_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,default=lambda o: dict(o)),encoding='utf-8')
print('DONE',OUT,'stats')
print('LENGTH',lenrows)
print('B',Brecords,'B_INCREMENT',BLR)
print('C',Crecords,'C_WALD',cw)
print('E',Erecords)
print('RATIO',compare_rate)
print('KW',krows)
