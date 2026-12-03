"""Draw a publication-ready, self-contained, static mapping of frozen v1.1 topic hierarchy.
Requires matplotlib and pandas; does not rerun BERTopic. Run from this package root.
"""
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Rectangle, PathPatch
from matplotlib.path import Path as MPath

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'data' / 'topic_mapping.csv'
OUT = BASE / 'outputs' / 'hierarchy'
OUT.mkdir(parents=True, exist_ok=True)
DORDER = ['D1','D2','D3','D4','D0']
COLORS = {'D1':'#2A8D93','D2':'#C48D3D','D3':'#8C6BBB','D4':'#C75D61','D0':'#8F969F'}
DNAME = {'D1':'技术创新与应用','D2':'产业经济与竞争','D3':'安全风险与治理','D4':'国际战略与科技秩序','D0':'其他／不确定'}

with DATA.open(encoding='utf-8-sig', newline='') as f: rows = list(csv.DictReader(f))
by_mid=defaultdict(list)
midname={}
mid_d={}
for r in rows:
 m=r['middle_topic_id'];by_mid[m].append((int(r['raw_topic_30']),int(r['raw_n'])))
 midname[m]=r['middle_topic_cn'];mid_d[m]=r['strategic_dimension']
by_mid['U']=[(-1,301)];midname['U']='算法离群新闻';mid_d['U']='D0'
mid_n={m:sum(c for _,c in v) for m,v in by_mid.items()}
mid_sorted=sorted(by_mid,key=lambda m:(DORDER.index(mid_d[m]), -(mid_n[m]),m))
raw_sorted=[(m,t,n) for m in mid_sorted for (t,n) in sorted(by_mid[m],key=lambda x:-x[1])]
raw_total=sum(n for _,_,n in raw_sorted)
assert raw_total==2175, raw_total
right_n={d:sum(mid_n[m] for m in mid_sorted if mid_d[m]==d) for d in DORDER}
assert right_n=={'D1':891,'D2':562,'D3':261,'D4':84,'D0':377}

# Normalized vertical spaces with light gaps to keep labels distinguishable.
MARGIN=0.02

def positions(groups,gap):
 available=1-2*MARGIN-gap*(len(groups)-1)
 scale=available/sum(n for _,n in groups)
 pos={}; y=1-MARGIN
 for k,n in groups:
  h=n*scale
  pos[k]=(y-h,y)
  y-=h+gap
 return pos

left=positions([((m,t),n) for m,t,n in raw_sorted],.003)
mid=positions([(m,mid_n[m]) for m in mid_sorted],.004)
right=positions([(d,right_n[d]) for d in DORDER],.018)

# Smooth semi-transparent ribbons, order-preserving per middle node
links0=[]
for m in mid_sorted:
 source=[(t,n) for x,t,n in raw_sorted if x==m]
 btm,top=mid[m]
 scale=(top-btm)/sum(n for _,n in source)
 yc=top
 for t,n in source:
  h=n*scale
  links0.append((left[(m,t)],(yc-h,yc),mid_d[m]))
  yc-=h

links1=[]
for d in DORDER:
 mlist=[m for m in mid_sorted if mid_d[m]==d]
 btm,top=right[d]
 scale=(top-btm)/sum(mid_n[m] for m in mlist)
 yc=top
 for m in mlist:
  h=mid_n[m]*scale
  links1.append((mid[m],(yc-h,yc),d))
  yc-=h

rcParams['font.family']='Noto Sans CJK JP'
fig,ax=plt.subplots(figsize=(17,16),dpi=210)
fig.patch.set_facecolor('white'); ax.set_facecolor('white')

def ribbon(x1,yr1,x2,yr2,color,alpha=.32):
 low1,high1=yr1;low2,high2=yr2
 dx=(x2-x1)*.50
 vertices=[(x1,low1),(x1+dx,low1),(x2-dx,low2),(x2,low2),
           (x2,high2),(x2-dx,high2),(x1+dx,high1),(x1,high1),(x1,low1)]
 codes=[MPath.MOVETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4,
        MPath.LINETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4,MPath.CLOSEPOLY]
 ax.add_patch(PathPatch(MPath(vertices,codes),facecolor=color,edgecolor='none',alpha=alpha,zorder=1))

X1,X2,X3=.13,.47,.79
WIDTH=.012
for a,b,d in links0: ribbon(X1+WIDTH,a,X2,b,COLORS[d],.29)
for a,b,d in links1: ribbon(X2+WIDTH,a,X3,b,COLORS[d],.26)
for m,t,n in raw_sorted:
 yl,yh=left[(m,t)];d=mid_d[m]
 ax.add_patch(Rectangle((X1,yl),WIDTH,yh-yl,fc=COLORS[d],lw=0,zorder=4))
 ax.text(X1-.008,(yl+yh)/2,f'Raw {t:>2} ({n})',ha='right',va='center',fontsize=7,color='#344054')
for m in mid_sorted:
 yl,yh=mid[m]; d=mid_d[m]
 ax.add_patch(Rectangle((X2,yl),WIDTH,yh-yl,fc=COLORS[d],lw=0,zorder=4))
 label=midname[m]
 if len(label)>13: label=label[:13]+'…'
 ax.text(X2-.009,(yl+yh)/2,f'{m} {label} ({mid_n[m]})',ha='right',va='center',fontsize=7.7,color='#202939')
for d in DORDER:
 yl,yh=right[d]
 ax.add_patch(Rectangle((X3,yl),WIDTH,yh-yl,fc=COLORS[d],lw=0,zorder=4))
 ax.text(X3+WIDTH+.008,(yl+yh)/2,f'{d} {DNAME[d]} ({right_n[d]})',ha='left',va='center',fontsize=10,color='#202939',fontweight='bold')
ax.text(X1,.997,'第一层：30个原始聚类主题＋离群',ha='center',va='bottom',fontsize=12,fontweight='bold')
ax.text(X2,.997,'第二层：21个研究者审定中层主题＋离群',ha='center',va='bottom',fontsize=12,fontweight='bold')
ax.text(X3,.997,'第三层：四个战略议题＋D0',ha='center',va='bottom',fontsize=12,fontweight='bold')
ax.set_xlim(-.045,1.09);ax.set_ylim(0,1.026);ax.axis('off')
fig.suptitle('韩国三媒体AI新闻的层级主题映射（BERTopic v1.1，N=2,175）',fontsize=17,fontweight='bold',y=.995)
fig.text(.5,.025,'注：Raw30由BERTopic聚类得到；中层21和D类别由研究者审查与理论归纳。线宽与新闻数量成比例。Topic=-1（301条）计入D0，不是语义同质的第五议题。',ha='center',fontsize=9,color='#475467')
plt.subplots_adjust(left=.06,right=.94,top=.955,bottom=.05)
OUT.mkdir(parents=True,exist_ok=True)
for ext in ['png','svg']:
 file=OUT/f'F02b_Raw30_Mid21_D类别_正式静态图.{ext}'
 fig.savefig(file,dpi=220,bbox_inches='tight',facecolor='white')
 print(file)
plt.close(fig)
