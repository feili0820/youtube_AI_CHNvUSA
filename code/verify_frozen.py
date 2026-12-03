"""Verify the archived (not retrained) corpus, assignments, and statistical input.
Run from repository root: python code/verify_frozen.py --data-dir /path/to/supplement/data
"""
import argparse, csv, hashlib, json
from pathlib import Path
from collections import Counter
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data-dir',type=Path,default=Path('data'))
a=p.parse_args(); d=a.data_dir
root=Path(__file__).resolve().parents[1]
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def idx(rows):
    out={r['doc_key']:r for r in rows}; assert len(out)==len(rows)==2175; return out
manifest=json.loads((root/'results/bertopic/run_manifest.json').read_text(encoding='utf-8'))
assert hashlib.sha256((d/'AI_News_filtered_2175.xlsx').read_bytes()).hexdigest()==manifest['input_sha256'], 'Workbook differs from training input'
stat=read(d/'statistics_input_2175.csv'); full=read(d/'final_corpus_2175_68fields.csv')
ass=read(d/'bertopic_original/document_topic_assignments.csv')
fidx=idx(full); sidx=idx(stat); aidx=idx(ass); assert fidx.keys()==sidx.keys()==aidx.keys()
mapping={int(r['raw_topic_30']):r for r in read(root/'data/topic_mapping.csv')}; assert len(mapping)==30
raw=np.load(d/'bertopic_original/topics_before_auto.npy',allow_pickle=False)
auto=np.load(d/'bertopic_original/topics_final.npy',allow_pickle=False)
assert raw.shape==auto.shape==(2175,)
assert np.array_equal(raw,[int(r['Topic_before_auto']) for r in ass])
assert np.array_equal(auto,[int(r['Topic']) for r in ass])
assert np.load(d/'bertopic_original/probabilities_before_auto.npy',allow_pickle=False).shape==(2175,30)
assert np.load(d/'bertopic_original/probabilities_final.npy',allow_pickle=False).shape==(2175,15)
for key,r in aidx.items():
    f=fidx[key]; s=sidx[key]; t=int(r['Topic_before_auto']); u=int(r['Topic'])
    assert (t,u)==(int(f['raw_topic_30']),int(f['auto_topic_15']))==(int(s['raw_topic_30']),int(s['auto_topic_15']))
    assert r['human_country']==s['human_country']==f['human_country']
    if t==-1: assert s['strategic_dimension']==f['strategic_dimension']=='D0'
    else:
        m=mapping[t]; assert int(m['auto_topic_15'])==u
        assert m['middle_topic_id']==s['middle_topic_id']==f['middle_topic_id']
        assert m['strategic_dimension']==s['strategic_dimension']==f['strategic_dimension']
    for col in s:
        assert s[col]==f[col], (key,col)
assert Counter(r['strategic_dimension'] for r in stat)=={'D1':891,'D2':562,'D3':261,'D4':84,'D0':377}
assert Counter(r['media'] for r in stat)=={'KBS':1179,'SBS':781,'MBC':215}
assert Counter(r['human_country'] for r in stat)=={'中国':655,'美国':1079,'中美':441}
assert Counter(raw.tolist())[-1]==301 and Counter(auto.tolist())[-1]==301
print('PASS: original input SHA-256, 2,175 unique keys, Raw30/Auto15 arrays, probability shapes, mapping and 27 statistical fields.')
