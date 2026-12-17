#!/usr/bin/env python3
"""CLARITY EDA: download pinned blobs (verify git SHA), audit and plot. No eval labels."""
import argparse, hashlib, json, re, urllib.request
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
SOURCES={
 'train':('CLaC-Lab/SemEval-2026-task6-CLARITY','datasets/train_dataset.csv','318cc1da67d501f50a8e70cdb62e905423586579'),
 'dev':('CLaC-Lab/SemEval-2026-task6-CLARITY','datasets/test_dataset.csv','f030d19e6d1c4da208702ace5bdd4b329f7c8041'),
 'eval':('konstantinosftw/CLARITY-SemEval-2026','dataset/clarity_task_evaluation_dataset.csv','4c9b85bcd27c7af9c5ee47894122dd2a5f4a2df4')}
LABELS=['Clear Reply','Ambivalent','Clear Non-Reply']
TOK=re.compile(r"[a-z]+(?:'[a-z]+)?|\d+")
def norm(s): return ' '.join(str(s).lower().split())
def words(s): return TOK.findall(str(s).lower())
def gitsha(b): return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def load(name,root):
    repo,path,sha=SOURCES[name]; f=root/(name+'.csv')
    if not f.exists():
        url=f'https://raw.githubusercontent.com/{repo}/HEAD/{path}'
        with urllib.request.urlopen(url,timeout=90) as r: b=r.read()
        if gitsha(b)!=sha: raise ValueError(f'{name}: upstream blob changed; verify source before proceeding')
        f.write_bytes(b)
    if gitsha(f.read_bytes())!=sha: raise ValueError(f'{f}: unexpected blob SHA')
    return pd.read_csv(f,keep_default_na=False,dtype=str)
def describe(s):
    s=pd.Series(s,dtype=float); return {k:round(float(v),3) for k,v in {'mean':s.mean(),'p25':s.quantile(.25),'median':s.median(),'p75':s.quantile(.75),'p90':s.quantile(.9),'p95':s.quantile(.95),'max':s.max()}.items()}
def counts(s): return {str(k):int(v) for k,v in s.value_counts().items()}
def features(d):
    d=d.copy(); q=d.question.map(words); a=d.interview_answer.map(words)
    d['q_words']=q.map(len); d['a_words']=a.map(len)
    d['overlap']=[len(set(x)&set(y))/max(len(set(x)),1) for x,y in zip(q,a)]
    d['jaccard']=[len(set(x)&set(y))/max(len(set(x)|set(y)),1) for x,y in zip(q,a)]
    d['url_key']=d.url.map(norm); d['answer_key']=d.interview_answer.map(norm); d['question_key']=d.question.map(norm)
    d['pair_key']=d.question_key+'\x01'+d.answer_key
    d['turn_key']=d.url_key+'\x01'+d.interview_question.map(norm)+'\x01'+d.answer_key
    return d

def audit(raw):
    d=features(raw); g=d.groupby('turn_key'); sz=g.size(); pairs=d.groupby('pair_key'); ps=pairs.size(); lab=d.clarity_label.ne(''); annot_cols=['annotator1','annotator2','annotator3']; av=d[annot_cols].ne('').all(axis=1); distinct=d.loc[av,annot_cols].nunique(axis=1)
    out={'n':len(d),'missing':{k:int(raw[k].str.strip().eq('').sum()) for k in raw},'clarity':counts(d.clarity_label),'evasion':counts(d.evasion_label),'president':counts(d.president),'year':counts(d.date.str.extract(r'(\d{4})',expand=False).fillna('')),'urls':d.url_key.nunique(),'turns':len(sz),'multi_turns':int((sz>1).sum()),'multi_rows':int(sz[sz>1].sum()),'mixed_turns':int((d[lab].groupby('turn_key').clarity_label.nunique()>1).sum()),'duplicate_pairs':int(len(d)-len(ps)),'duplicate_groups':int((ps>1).sum()),'conflicting_pair_groups':int((d[lab].groupby('pair_key').clarity_label.nunique()>1).sum()),'full_duplicates':int(raw.duplicated().sum()),'length_thresholds':{str(n):int((d.q_words+d.a_words>n).sum()) for n in [128,256,384,512,1024]},'annotation_distinct':counts(distinct),'annotation_by_clarity':pd.crosstab(d.loc[av,'clarity_label'],distinct).to_dict(orient='index'),'stats':{k:describe(d[k]) for k in ['q_words','a_words','overlap','jaccard']},'by_label':{l:{'n':len(z),'stats':{k:describe(z[k]) for k in ['q_words','a_words','overlap','jaccard']}} for l,z in d[lab].groupby('clarity_label')},'evasion_to_clarity':pd.crosstab(d.loc[lab,'evasion_label'],d.loc[lab,'clarity_label']).to_dict(orient='index')}
    return d,out

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('data'));p.add_argument('--out',type=Path,default=Path('outputs')); args=p.parse_args();args.data.mkdir(parents=True,exist_ok=True);args.out.mkdir(parents=True,exist_ok=True)
    data={};result={'sources':SOURCES,'splits':{},'overlap':{}}
    for name in SOURCES:
        data[name],result['splits'][name]=audit(load(name,args.data))
    for i,a in enumerate(data):
        for b in list(data)[i+1:]:
            result['overlap'][a+'_'+b]={k:len(set(data[a][k])&set(data[b][k])) for k in ['url_key','pair_key','turn_key','answer_key','question_key']}
    (args.out/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
    for name,d in data.items():
        d[['q_words','a_words','overlap','jaccard','clarity_label']].to_csv(args.out/f'{name}_features.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4)); pd.DataFrame({k:v.clarity_label.value_counts(normalize=True) for k,v in data.items() if k!='eval'}).reindex(LABELS).plot.bar(ax=ax,rot=0);ax.set_ylabel('Fraction');fig.tight_layout();fig.savefig(args.out/'class_distribution.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));ax.boxplot([data[k].a_words for k in data],tick_labels=list(data),showfliers=False);ax.set_ylabel('Answer words');fig.tight_layout();fig.savefig(args.out/'answer_lengths.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));ax.boxplot([data['train'].loc[data['train'].clarity_label.eq(k),'overlap'] for k in LABELS],tick_labels=LABELS,showfliers=False);ax.set_ylabel('Question word coverage');fig.tight_layout();fig.savefig(args.out/'overlap_by_class.png',dpi=160);plt.close(fig)
    print('Saved aggregate audit and plots to',args.out)
if __name__=='__main__': main()
