# -*- coding: utf-8 -*-
"""Portable Python export of the v2.0 Colab notebook. Model settings unchanged.
Run from repository root; see README. Input/output CLI replaces Colab Drive paths.
"""
import argparse, os
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input', default='data/AI_News_filtered_2175.xlsx')
parser.add_argument('--output', default='outputs/bertopic')
args = parser.parse_args()
os.environ['AI_NEWS_INPUT'] = args.input
os.environ['AI_NEWS_OUTPUT'] = args.output
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
import os, sys, re, gc, json, hashlib, platform, datetime, warnings
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from IPython.display import display
from importlib.metadata import version

# Set paths for your environment (in Colab mount Drive separately if desired).
INPUT_FILE = os.environ.get('AI_NEWS_INPUT', 'data/AI_News_filtered_2175.xlsx')
OUTPUT_ROOT = Path(os.environ.get('AI_NEWS_OUTPUT', 'outputs/bertopic'))
RUN_TAG = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
RUN_DIR = OUTPUT_ROOT / "runs" / RUN_TAG
CACHE_DIR = OUTPUT_ROOT / "cache"  # 缓存跨运行共享
STATS_DIR = RUN_DIR / "00_descriptive"
TOPIC_DIR = RUN_DIR / "01_topics"
FIG_DIR = RUN_DIR / "02_figures"
MODEL_DIR = RUN_DIR / "03_model"
for p in (CACHE_DIR, STATS_DIR, TOPIC_DIR, FIG_DIR, MODEL_DIR): p.mkdir(parents=True, exist_ok=True)
assert Path(INPUT_FILE).is_file(), f"未找到冻结语料：{INPUT_FILE}。请设置AI_NEWS_INPUT或放入data目录。"
print('输入：', INPUT_FILE)
print('输出：', RUN_DIR)
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
print('BERTopic:', version('bertopic'), 'Python:', sys.version.split()[0])
assert version('bertopic') == '0.17.4', '为了结果可复现，请安装稳定版0.17.4'

# %%
REQUIRED = ['media','vid','published_date_kst','title_clean_v2','body_clean_v2','human_country']
df = pd.read_excel(INPUT_FILE, sheet_name='筛选合格2175', engine='openpyxl', dtype={'vid':'string'})
missing = set(REQUIRED) - set(df.columns)
assert not missing, f'缺少必要列：{missing}'
assert len(df) == 2175, f'冻结样本不是2175条：{len(df)}，需查验版本'
for name in ['title_clean_v2','body_clean_v2']:
    df[name] = df[name].fillna('').astype(str).str.strip()
df['media'] = df['media'].astype(str).str.strip()
df['human_country'] = df['human_country'].astype(str).str.strip()
df['vid'] = df['vid'].astype(str).str.strip()
df['doc_key'] = df['media'] + '::' + df['vid']
assert not df['doc_key'].duplicated().any(), '媒体+视频ID存在重复，停止实验'
assert set(df['media']) == {'KBS','SBS','MBC'}, f"媒体名异常：{df['media'].unique()}"
assert set(df['human_country']) == {'中国','美国','中美'}, f"国别异常：{df['human_country'].unique()}"
assert df['title_clean_v2'].ne('').all(), '存在空标题，停止实验'
df['published_dt_kst'] = pd.to_datetime(df['published_date_kst'], errors='coerce')
assert df['published_dt_kst'].notna().all(), '发布日期未能完整解析'
assert df['published_dt_kst'].between('2024-01-01','2026-06-30 23:59:59').all(), '部分记录超出研究期'
df['year'] = df['published_dt_kst'].dt.year
df['quarter'] = df['published_dt_kst'].dt.to_period('Q').astype(str)
df['month'] = df['published_dt_kst'].dt.to_period('M').astype(str)
docs = (df['title_clean_v2'] + '\n' + df['body_clean_v2']).tolist()
assert all(x.strip() for x in docs)
assert df['media'].value_counts().to_dict() == {'KBS':1179,'SBS':781,'MBC':215}, '媒体分布与冻结版本不一致'
assert df['human_country'].value_counts().to_dict() == {'美国':1079,'中国':655,'中美':441}, '国别分布与冻结版本不一致'
df['title_eojeol'] = df['title_clean_v2'].str.split().str.len()
df['body_eojeol'] = df['body_clean_v2'].str.split().str.len()
df['combined_eojeol'] = df['title_eojeol'] + df['body_eojeol']
df['title_chars'] = df['title_clean_v2'].str.len()
df['body_chars'] = df['body_clean_v2'].str.len()
corpus_signature = hashlib.sha256(('\n'.join(df['doc_key']+'\t'+pd.Series(docs))).encode('utf-8')).hexdigest()
source_sha256 = hashlib.sha256(Path(INPUT_FILE).read_bytes()).hexdigest()
print('条数',len(df),'国家组',df['human_country'].value_counts().to_dict())
print('输入文件SHA256:',source_sha256)
print('文本签名SHA256:',corpus_signature)
display(df[['media','vid','quarter','human_country','title_clean_v2','title_eojeol','body_eojeol']].head(5))

# %%
media_order=['KBS','SBS','MBC']
quarter_order=pd.period_range('2024Q1','2026Q2',freq='Q').astype(str).tolist()
qgrid=pd.MultiIndex.from_product([media_order,quarter_order],names=['media','quarter'])
quarter_counts=(df.groupby(['media','quarter']).size().reindex(qgrid,fill_value=0)
                .rename('n').reset_index())
quarter_counts['media_total']=quarter_counts.groupby('media')['n'].transform('sum')
quarter_counts['quarter_total']=quarter_counts.groupby('quarter')['n'].transform('sum')
quarter_counts['pct_within_media']=100*quarter_counts['n']/quarter_counts['media_total']
quarter_counts['pct_within_quarter']=100*quarter_counts['n']/quarter_counts['quarter_total'].replace(0,np.nan)
media_stats=(df.groupby('media',sort=False)
 .agg(n=('vid','size'),title_eojeol_mean=('title_eojeol','mean'),title_eojeol_median=('title_eojeol','median'),
      body_eojeol_mean=('body_eojeol','mean'),body_eojeol_median=('body_eojeol','median'),
      combined_eojeol_mean=('combined_eojeol','mean'),title_chars_mean=('title_chars','mean'),
      body_chars_mean=('body_chars','mean'),empty_body_n=('body_clean_v2',lambda s:int((s=='').sum())))
 .reindex(media_order).reset_index())
media_stats['share_pct']=100*media_stats['n']/len(df)
country_stats=pd.crosstab(df['media'],df['human_country']).reindex(index=media_order,columns=['中国','美国','中美'],fill_value=0)
country_stats['Total']=country_stats.sum(axis=1)
country_stats.loc['Total']=country_stats.sum(axis=0)
overall_stats=pd.DataFrame([{
  'n':len(df),'title_eojeol_mean':df['title_eojeol'].mean(),'title_eojeol_median':df['title_eojeol'].median(),
  'body_eojeol_mean':df['body_eojeol'].mean(),'body_eojeol_median':df['body_eojeol'].median(),
  'title_chars_mean':df['title_chars'].mean(),'body_chars_mean':df['body_chars'].mean(),
  'combined_eojeol_mean':df['combined_eojeol'].mean(),
  'body_empty_n':int((df['body_clean_v2']=='').sum())}])
print('季度数 / 同台季度百分比：')
display(quarter_counts.head(12).round(2))
print('媒体标题／正文长度：')
display(media_stats.round(2))
print('国别分类：'); display(country_stats)
assert int(quarter_counts['n'].sum()) == len(df)
assert (quarter_counts.groupby('media')['pct_within_media'].sum().round(6)==100).all()
quarter_counts.to_csv(STATS_DIR/'quarterly_media_counts_pct.csv',index=False,encoding='utf-8-sig')
media_stats.to_csv(STATS_DIR/'media_text_lengths.csv',index=False,encoding='utf-8-sig')
country_stats.to_csv(STATS_DIR/'media_country_counts.csv',encoding='utf-8-sig')
overall_stats.to_csv(STATS_DIR/'overall_text_lengths.csv',index=False,encoding='utf-8-sig')
with pd.ExcelWriter(STATS_DIR/'descriptive_for_methods.xlsx',engine='openpyxl') as xw:
    quarter_counts.to_excel(xw,sheet_name='quarterly_counts',index=False)
    media_stats.to_excel(xw,sheet_name='media_text_lengths',index=False)
    country_stats.to_excel(xw,sheet_name='media_country')
    overall_stats.to_excel(xw,sheet_name='overall',index=False)
print('已导出',STATS_DIR/'descriptive_for_methods.xlsx')

# %%
# 方法论可用的图：三媒体季度新闻量与同台季度占比
p1=quarter_counts.pivot(index='quarter',columns='media',values='n').reindex(quarter_order)
p2=quarter_counts.pivot(index='quarter',columns='media',values='pct_within_media').reindex(quarter_order)
fig,ax=plt.subplots(figsize=(12,4.5)); p1.plot.bar(ax=ax); ax.set_title('Quarterly News Counts by Broadcaster')
ax.set_ylabel('Number of videos'); ax.set_xlabel('KST quarter'); ax.legend(title='Media')
fig.tight_layout(); fig.savefig(STATS_DIR/'quarterly_counts_by_media.png',dpi=250,bbox_inches='tight'); plt.show()
fig,ax=plt.subplots(figsize=(12,4.5)); p2.plot.line(ax=ax,marker='o'); ax.set_title('Within-Broadcaster Quarterly Distribution')
ax.set_ylabel('Share of broadcaster sample (%)'); ax.set_xlabel('KST quarter'); ax.legend(title='Media')
ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(STATS_DIR/'quarterly_within_media_pct.png',dpi=250,bbox_inches='tight'); plt.show()

# %%
# ===== 最常修改的实验设定 =====
EMBED_MODEL_ID = 'BAAI/bge-m3'  # 如显存或下载受限，可改：sentence-transformers/paraphrase-multilingual-mpnet-base-v2
BATCH_SIZE = 16  # T4建议8或16；如遇CUDA OOM调至8/4
MAX_SEQ_LENGTH = 512
USE_KIWI = True  # 仅影响主题关键词；不影响文档语义向量
USE_KEYBERT_REPRESENTATION = True  # 增强主题表示；如较慢可设False
RUN_SENSITIVITY = True
CLUSTER_SIZES = [15,25,40]       # 参数扫描，但不自动以最少离群率选最优
FINAL_MIN_CLUSTER_SIZE = 25
FINAL_MIN_SAMPLES = 5
N_NEIGHBORS = 15
TOP_N_WORDS = 10
CALCULATE_PROBABILITIES = True
AUTO_REDUCE = True
RANDOM_STATE = 42

CONFIG={'EMBED_MODEL_ID':EMBED_MODEL_ID,'BATCH_SIZE':BATCH_SIZE,'MAX_SEQ_LENGTH':MAX_SEQ_LENGTH,
        'USE_KIWI':USE_KIWI,'USE_KEYBERT_REPRESENTATION':USE_KEYBERT_REPRESENTATION,
        'RUN_SENSITIVITY':RUN_SENSITIVITY,'CLUSTER_SIZES':CLUSTER_SIZES,
        'FINAL_MIN_CLUSTER_SIZE':FINAL_MIN_CLUSTER_SIZE,'FINAL_MIN_SAMPLES':FINAL_MIN_SAMPLES,
        'N_NEIGHBORS':N_NEIGHBORS,'TOP_N_WORDS':TOP_N_WORDS,'CALCULATE_PROBABILITIES':CALCULATE_PROBABILITIES,
        'AUTO_REDUCE':AUTO_REDUCE,'RANDOM_STATE':RANDOM_STATE,
        'corpus_sha256':source_sha256,'doc_text_signature':corpus_signature}
(RUN_DIR/'experiment_settings.json').write_text(json.dumps(CONFIG,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(CONFIG,indent=2,ensure_ascii=False))

# %%
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
safe_model_name = re.sub(r'[^A-Za-z0-9_.-]+','_', EMBED_MODEL_ID)
cache_tag = hashlib.sha256(f'{corpus_signature}|{EMBED_MODEL_ID}|{MAX_SEQ_LENGTH}|normalize'.encode()).hexdigest()[:16]
embedding_path=CACHE_DIR/f'embeddings_{safe_model_name}_{cache_tag}.npy'
if embedding_path.exists():
    embeddings=np.load(embedding_path)
    print('从Drive恢复语义向量：',embedding_path)
else:
    device='cuda' if torch.cuda.is_available() else 'cpu'
    embedder=SentenceTransformer(EMBED_MODEL_ID,device=device)
    embedder.max_seq_length=MAX_SEQ_LENGTH
    # 估算模型截断风险（只记录；不擅自修改冻结正文）
    if hasattr(embedder, 'tokenizer'):
        try:
            token_counts=[]
            for ix in range(0,len(docs),128):
                batch=embedder.tokenizer(docs[ix:ix+128],padding=False,truncation=False,
                                         return_length=True,add_special_tokens=True)
                token_counts.extend(batch['length'])
            truncated=sum(int(n>MAX_SEQ_LENGTH) for n in token_counts)
            print(f'潜在截断记录：{truncated}/{len(docs)} ({truncated/len(docs):.1%})')
            (RUN_DIR/'embedding_token_length_audit.json').write_text(
                json.dumps({'max_seq_length':MAX_SEQ_LENGTH,'above_max_count':truncated,
                            'above_max_share':truncated/len(docs)},ensure_ascii=False,indent=2),encoding='utf-8')
        except Exception as ex:
            print('Tokenizer长度审计跳过：',str(ex)[:200])
    print('编码设备：',device,'最大token长度：',MAX_SEQ_LENGTH)
    try:
        embeddings=embedder.encode(docs,batch_size=BATCH_SIZE,show_progress_bar=True,
                                   convert_to_numpy=True,normalize_embeddings=True)
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError('GPU显存不足，请将BATCH_SIZE调至8或4后重新运行此格') from exc
    np.save(embedding_path,embeddings.astype('float32'))
    del embedder;gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
assert embeddings.shape[0]==2175 and embeddings.ndim==2
assert np.isfinite(embeddings).all()
print('Embeddings:',embeddings.shape, embeddings.dtype, 'cache:',embedding_path)

# %%
from sklearn.feature_extraction.text import CountVectorizer
from bertopic.vectorizers import ClassTfidfTransformer
NEWS_STOPWORDS={'기자','뉴스','영상','사진','보도','취재','오늘','어제','지금','이번','관련','경우','사실','다음','여러','통해','대한','방송'}
if USE_KIWI:
    from kiwipiepy import Kiwi
    kiwi=Kiwi()
    def korean_tokenizer(text):
        toks=kiwi.tokenize(str(text))
        result=[]
        for tok in toks:
            term=tok.form.strip().lower()
            if (tok.tag.startswith('NN') or tok.tag=='SL') and len(term)>=2 and term not in NEWS_STOPWORDS:
                result.append(term)
        return result
    vectorizer=CountVectorizer(tokenizer=korean_tokenizer,token_pattern=None,lowercase=False,
                               ngram_range=(1,2),min_df=1,max_df=1.0)
else:
    # 对照组：基本空格分词，不进行韩语形态素分析
    def whitespace_tokenizer(text):
        return [t.lower() for t in re.findall(r'[가-힣A-Za-z][가-힣A-Za-z0-9-]*',str(text))
                if len(t)>1 and t.lower() not in NEWS_STOPWORDS]
    vectorizer=CountVectorizer(tokenizer=whitespace_tokenizer,token_pattern=None,lowercase=False,
                               ngram_range=(1,2),min_df=1,max_df=1.0)
ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True)
print('tokenizer:', 'Kiwi nouns/foreign' if USE_KIWI else 'whitespace baseline')
print('预览韩语词项：',vectorizer.build_tokenizer()(docs[0])[:30])

# %%
from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
from bertopic.representation import KeyBERTInspired

def new_umap(dim=5, neighbours=N_NEIGHBORS):
    return UMAP(n_neighbors=neighbours,n_components=dim,min_dist=0.0,
                metric='cosine',random_state=RANDOM_STATE)
def new_hdbscan(size=FINAL_MIN_CLUSTER_SIZE):
    return HDBSCAN(min_cluster_size=size,min_samples=FINAL_MIN_SAMPLES,
                   metric='euclidean',cluster_selection_method='eom',prediction_data=True)

scan_records=[]
if RUN_SENSITIVITY:
    for size in CLUSTER_SIZES:
        print('扫描min_cluster_size=',size)
        scan_model=BERTopic(umap_model=new_umap(),hdbscan_model=new_hdbscan(size),
                    vectorizer_model=vectorizer,ctfidf_model=ctfidf_model,
                    nr_topics=None,calculate_probabilities=False,
                    top_n_words=TOP_N_WORDS,verbose=False)
        t,_=scan_model.fit_transform(docs,embeddings)
        non_noise=len(set(t)-{-1})
        scan_records.append({'min_cluster_size':size,'topics_excluding_minus1':non_noise,
                             'outlier_n':int(sum(np.array(t)==-1)),
                             'outlier_pct':round(100*np.mean(np.array(t)==-1),2)})
    scan_df=pd.DataFrame(scan_records)
    scan_df.to_csv(TOPIC_DIR/'parameter_sweep_min_cluster_size.csv',index=False,encoding='utf-8-sig')
    display(scan_df)
    del scan_model
    gc.collect()
else: print('跳过扫描（RUN_SENSITIVITY=False）')

# %%
representation=KeyBERTInspired() if USE_KEYBERT_REPRESENTATION else None
# 正式模型需具有embedding_model，KeyBERTInspired会用到词项嵌入
embedding_backend=SentenceTransformer(EMBED_MODEL_ID,device=('cuda' if torch.cuda.is_available() else 'cpu'))
embedding_backend.max_seq_length=MAX_SEQ_LENGTH
topic_model=BERTopic(embedding_model=embedding_backend,
    umap_model=new_umap(),hdbscan_model=new_hdbscan(),vectorizer_model=vectorizer,
    ctfidf_model=ctfidf_model,representation_model=representation,
    top_n_words=TOP_N_WORDS,nr_topics=None,
    calculate_probabilities=CALCULATE_PROBABILITIES,verbose=True)
raw_topics,raw_probs=topic_model.fit_transform(docs,embeddings)
raw_topics=np.asarray(raw_topics,dtype=int)
assert len(raw_topics)==len(docs)
np.save(TOPIC_DIR/'topics_before_auto.npy',raw_topics)
if raw_probs is not None: np.save(TOPIC_DIR/'probabilities_before_auto.npy',np.asarray(raw_probs))
raw_info=topic_model.get_topic_info()
raw_info.to_csv(TOPIC_DIR/'topics_before_auto_info.csv',index=False,encoding='utf-8-sig')
print('自动合并前：主题数=',len(set(raw_topics)-{-1}),'离群数=',int(sum(raw_topics==-1)))
display(raw_info.head(15))

# %%
if AUTO_REDUCE and len(set(raw_topics)-{-1})>=2:
    print('执行自动主题合并：topic_model.reduce_topics(docs,nr_topics="auto")')
    topic_model.reduce_topics(docs,nr_topics='auto')
final_topics=np.asarray(topic_model.topics_,dtype=int)
final_probs=topic_model.probabilities_
assert len(final_topics)==len(df)
np.save(TOPIC_DIR/'topics_final.npy',final_topics)
if final_probs is not None:
    final_probs=np.asarray(final_probs)
    np.save(TOPIC_DIR/'probabilities_final.npy',final_probs)
final_info=topic_model.get_topic_info()
final_info.to_csv(TOPIC_DIR/'topic_info_final.csv',index=False,encoding='utf-8-sig')
print('最终主题（不含-1）：',len(set(final_topics)-{-1}), 'Topic=-1:',int(sum(final_topics==-1)),
      '离群率%：',round(100*np.mean(final_topics==-1),2))
print('概率shape：', None if final_probs is None else final_probs.shape)
display(final_info.head(20))

# %%
assign=df[['doc_key','media','vid','published_date_kst','quarter','human_country','title_clean_v2','body_clean_v2']].copy()
assign['Topic_before_auto']=raw_topics
assign['Topic']=final_topics
n_non_noise=len(set(final_topics)-{-1})
prob_status='no_probability_matrix'
if final_probs is not None:
    prob_status='shape_unverified'
    if final_probs.ndim==2 and final_probs.shape[0]==len(df) and final_probs.shape[1]==n_non_noise:
        # 0.17.4通常按最终非离群Topic升序对齐，但先与模型Topic列表核查
        p_ids=sorted(set(final_topics)-{-1})
        prob_status='count_matches_non_outlier_topics; inspect_before_using_as_labelled_probabilities'
        assign['membership_max_approx']=final_probs.max(axis=1)
    elif final_probs.ndim==1 and len(final_probs)==len(df):
        prob_status='one_probability_per_document'
        assign['membership_max_approx']=final_probs
    else:
        warnings.warn('主题概率矩阵形状与当前主题数量不同；已保存原始数组，未自动对应具体Topic列')
assign.to_csv(TOPIC_DIR/'document_topic_assignments.csv',index=False,encoding='utf-8-sig')
with pd.ExcelWriter(TOPIC_DIR/'topic_assignments_and_info.xlsx',engine='openpyxl') as writer:
    assign.to_excel(writer,sheet_name='documents_2175',index=False)
    final_info.to_excel(writer,sheet_name='topic_info',index=False)

words=[]
for topic_id in sorted(set(final_topics)):
    pairs=topic_model.get_topic(int(topic_id))
    if not isinstance(pairs,list): continue
    for rank,(word,score) in enumerate(pairs[:TOP_N_WORDS],1):
        words.append({'Topic':int(topic_id),'rank':rank,'keyword':word,'cTFIDF_or_representation_score':float(score)})
pd.DataFrame(words).to_csv(TOPIC_DIR/'topic_top10_keywords.csv',index=False,encoding='utf-8-sig')

examples=[]
for tid in sorted(set(final_topics)-{-1}):
    subset=assign[assign['Topic']==tid]
    for ix,row in subset.head(8).iterrows():
        examples.append({'Topic':int(tid),'media':row['media'],'vid':row['vid'],
                         'title':row['title_clean_v2'],'published_date_kst':str(row['published_date_kst'])})
pd.DataFrame(examples).to_csv(TOPIC_DIR/'topic_example_titles_for_review.csv',index=False,encoding='utf-8-sig')

manifest={'n_docs':len(docs),'n_topics_pre_auto':len(set(raw_topics)-{-1}),
          'n_topics_final':n_non_noise,'topic_minus1_count':int(sum(final_topics==-1)),
          'topic_minus1_pct':float(100*np.mean(final_topics==-1)),
          'probability_shape':None if final_probs is None else list(final_probs.shape),
          'probability_status':prob_status,'input_sha256':source_sha256,
          'doc_signature_sha256':corpus_signature, 'config':CONFIG}
(TOPIC_DIR/'run_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('已导出完整2175条主题分配、主题词与初步代表新闻。')

# %%
# 共用2D投影只计算一次并缓存，用于所有文档聚类图
map_cache=CACHE_DIR/f'visual_umap2d_{cache_tag}_seed{RANDOM_STATE}.npy'
if map_cache.exists(): xy=np.load(map_cache)
else:
    xy=UMAP(n_neighbors=15,n_components=2,min_dist=0.05,metric='cosine',
            random_state=RANDOM_STATE).fit_transform(embeddings)
    np.save(map_cache,xy)
assert xy.shape==(2175,2)
# 中文标题不参与绘图，以Topic编号显示，避免Colab字体问题
fig,ax=plt.subplots(figsize=(11,8.5))
all_ids=sorted(set(final_topics))
for tid in all_ids:
    mask=final_topics==tid
    color='lightgray' if tid==-1 else None
    ax.scatter(xy[mask,0],xy[mask,1],s=11,alpha=.60,c=color,label=f'Topic {tid}' if tid!=-1 else '-1 outliers')
    if tid!=-1 and mask.sum()>=10:
        center=np.median(xy[mask],axis=0)
        ax.text(center[0],center[1],str(tid),fontsize=8,fontweight='bold',ha='center')
ax.set_title(f'BERTopic Document Clusters | N={len(df)} | -1={int(sum(final_topics==-1))}')
ax.set_xlabel('UMAP axis 1 (visualization only)');ax.set_ylabel('UMAP axis 2 (visualization only)')
fig.tight_layout();fig.savefig(FIG_DIR/'document_cluster_map_2d.png',dpi=300,bbox_inches='tight');plt.show()

size_plot=final_info[final_info['Topic']!=-1].head(25)
fig,ax=plt.subplots(figsize=(11,6)); ax.bar(size_plot['Topic'].astype(str),size_plot['Count'])
ax.set(title='Largest BERTopic Clusters',xlabel='Topic ID',ylabel='Number of news videos')
fig.tight_layout();fig.savefig(FIG_DIR/'topic_size_bar.png',dpi=250,bbox_inches='tight');plt.show()

# %%
# Plotly交互主图，逐个安全导出；如个别图不适用于当前主题数不会阻断其它输出
from IPython.display import display

def write_viz(name, fn):
    try:
        fig=fn()
        fig.write_html(str(FIG_DIR/(name+'.html')),include_plotlyjs='cdn')
        display(fig)
        print('保存',name+'.html')
    except Exception as e:
        print(f'图形 {name} 暂未生成：{type(e).__name__}: {str(e)[:300]}')

if n_non_noise>=2:
    write_viz('topic_intertopic_distance_map',lambda:topic_model.visualize_topics())
    write_viz('document_clusters_hover_titles',lambda:topic_model.visualize_documents(
        df['title_clean_v2'].tolist(),reduced_embeddings=xy,hide_annotations=False))
    write_viz('topic_keywords_bar_top10',lambda:topic_model.visualize_barchart(
        top_n_topics=min(n_non_noise,20),n_words=10))
    if n_non_noise>=3:
        write_viz('topic_similarity_heatmap',lambda:topic_model.visualize_heatmap(
            top_n_topics=min(n_non_noise,25)))
        write_viz('topic_hierarchy',lambda:topic_model.visualize_hierarchy(
            top_n_topics=min(n_non_noise,25)))
else:
    print('非离群主题不足2个，略过需要多个主题的交互图。')

# %%
model_save_dir=MODEL_DIR/'bertopic_final_safetensors'
topic_model.save(str(model_save_dir),serialization='safetensors',
                 save_ctfidf=True,save_embedding_model=EMBED_MODEL_ID)
versions={name:version(name) for name in ['bertopic','sentence-transformers','umap-learn','hdbscan','kiwipiepy','scikit-learn','torch','transformers','pandas','numpy']}
versions.update({'python':platform.python_version(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
                 'experiment_time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 'input_excel':INPUT_FILE})
(RUN_DIR/'environment_versions.json').write_text(json.dumps(versions,ensure_ascii=False,indent=2),encoding='utf-8')
print('全部输出目录：',RUN_DIR)
print('下一阶段：请使用document_topic_assignments.csv与topic_info_final.csv离线开展框架和统计研究。')
print('本Notebook结束：未执行战略框架、情感分析或显著性检验。')
