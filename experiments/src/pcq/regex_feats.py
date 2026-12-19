"""D02 regex/TF-IDF features G1 (commitment, question-free) and G2 (responsiveness), ported verbatim from the
D02 prototype (scratchpad d02a/setc.py lines 27-61). Only change: the TF-IDF used by g2 is passed in, so it can be
fit inside each training fold (D05). Check: python -m src.pcq.regex_feats
"""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

def L(*w): return re.compile(r"\b(?:"+"|".join(w)+r")\b",re.I)
HEDGE=L('maybe','perhaps','possibly','might','may','could','i think','i believe','i guess','i suppose','sort of','kind of','hopefully','i hope','we\'ll see','probably','likely','not sure')
REFUSE=L("not going to (?:comment|get into|talk about|discuss|speculate|say|tell)","i'm not going to","i won't","won't (?:comment|get into|say)","(?:can't|cannot|couldn't) (?:comment|tell|say|discuss|get into)","no comment","decline","rather not","not (?:gonna|going to) (?:answer|respond)","that's (?:a )?(?:classified|private)")
IGNOR=L("i don't know","i do not know","i'm not aware","not aware","haven't (?:seen|heard|read)","didn't (?:see|hear)","not familiar","i have no idea","i'm not sure","don't recall","no knowledge")
CLARIF=L("what do you mean","which (?:one|part)","say (?:that )?again","excuse me","i didn't (?:hear|understand)","what was the question","repeat")
DEFLECT=L("let me (?:just )?(?:say|tell|start|talk)","the (?:real )?(?:question|issue|point) is","look","what i (?:would|will) say","the fact (?:of the matter )?is","by the way","in any event","the bottom line","you know what","fake news","you people","the press")
POLAR=re.compile(r"^\W*(?:yes|yeah|yep|no|nope|absolutely|sure|of course|certainly|definitely|not at all|correct|right|i do|i did|i will|i would|we will|we are|we do|i am|i have|we have)\b",re.I)
GENERIC=L('always','never','everybody','everyone','all','nobody','people','the american people','the world','very','great','tremendous','important','strong','freedom','democracy','values','continue')
CAUSE=L('because','since','due to','the reason','so that','in order to','that\'s why','as a result')
TIME=re.compile(r"\b(?:today|tomorrow|yesterday|tonight|next (?:week|month|year)|last (?:week|month|year)|(?:19|20)\d\d|january|february|march|april|may|june|july|august|september|october|november|december|monday|tuesday|wednesday|thursday|friday|weeks?|months?|days?|soon|immediately|by the end)\b",re.I)
NUM=re.compile(r"\b\d[\d,.]*\b|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|billion|percent)\b",re.I)
PROPER=re.compile(r"(?<=[a-z,;] )[A-Z][a-z]+")
QT={'q_yn':r'^\W*(?:is|are|do|does|did|will|would|can|could|should|has|have|was|were|am)\b','q_why':r'\bwhy\b','q_how':r'\bhow\b(?! (?:much|many))','q_when':r'\bwhen\b|\bwhat time\b|how long|how soon','q_num':r'how (?:much|many)','q_who':r'\bwho\b|\bwhich\b','q_what':r'\bwhat\b'}
def sents(a): return [x for x in re.split(r'(?<=[.?!])\s*(?=[A-Z])',a) if x.strip()] or ['']
def fit_vec(df):
    return TfidfVectorizer(stop_words='english',sublinear_tf=True).fit(pd.concat([df.question,df.interview_answer]))
def rate(rx,t,n): return len(rx.findall(t))/max(n,1)
def g1(a):  # question-free commitment features
    S=sents(a); w=a.split(); n=len(w); first=S[0]; head=' '.join(S[:2])
    return dict(len=np.log1p(n),nsent=np.log1p(len(S)),hedge=rate(HEDGE,a,n)*100,hedge_head=float(bool(HEDGE.search(head))),
        refuse=float(bool(REFUSE.search(a))),refuse_head=float(bool(REFUSE.search(head))),ignor=float(bool(IGNOR.search(a))),ignor_head=float(bool(IGNOR.search(head))),
        clarif=float(bool(CLARIF.search(head))),deflect=rate(DEFLECT,a,n)*100,polar_open=float(bool(POLAR.search(first))),
        generic=rate(GENERIC,a,n)*100,num=rate(NUM,a,n)*100,time=rate(TIME,a,n)*100,proper=rate(PROPER,a,n)*100,cause=rate(CAUSE,a,n)*100,
        we_i=(len(re.findall(r'\bwe\b',a,re.I))+1)/(len(re.findall(r'\bi\b',a,re.I))+1),qmark=a.count('?')/max(len(S),1),short=float(n<25))
def g2(q,a,vec):  # question-conditioned responsiveness features
    S=sents(a); c=(vec.transform(S)@vec.transform([q]).T).toarray().ravel(); b=int(c.argmax()); best=S[b]
    qt={k:float(bool(re.search(p,q.strip(),re.I))) for k,p in QT.items()}
    qw=set(vec.build_analyzer()(q)); aw=set(vec.build_analyzer()(a)); hw=set(vec.build_analyzer()(' '.join(S[:3])))
    pre_tok=len(' '.join(S[:b]).split())
    f=dict(al_max=c.max(),al_mean=c.mean(),al_head=c[:3].max(),al_frac=(c>0.1).mean(),al_bestpos=b/len(S),best_after512=float(pre_tok>380),
           cov=len(qw&aw)/max(len(qw),1),cov_head=len(qw&hw)/max(len(qw),1),qlen=np.log1p(len(q.split())),**qt)
    # type match: does the best-aligned region contain the answer type the question asks for?
    reg=' '.join(S[max(0,b-1):b+2])
    f.update(m_when=qt['q_when']*float(bool(TIME.search(reg))),m_num=qt['q_num']*float(bool(NUM.search(reg))),m_why=qt['q_why']*float(bool(CAUSE.search(reg))),
             m_yn=qt['q_yn']*float(bool(POLAR.search(S[0]))),m_who=qt['q_who']*float(bool(PROPER.search(reg))),best_hedge=float(bool(HEDGE.search(best))),best_refuse=float(bool(REFUSE.search(best) or IGNOR.search(best))))
    return f
def feats(d,vec,qcol='question'):
    G1=pd.DataFrame([g1(a) for a in d.interview_answer],index=d.index); G2=pd.DataFrame([g2(q,a,vec) for q,a in zip(d[qcol],d.interview_answer)],index=d.index)
    return G1,G2


if __name__ == "__main__":  # must reproduce the D02 cache when the TF-IDF is fit on all of train
    tr = pd.read_parquet("data/processed/train.parquet").reset_index(drop=True)
    G1, G2 = feats(tr, fit_vec(tr))
    ref = pd.read_pickle("/home/tcyang/.cache/claude-tmp/claude-1000032/s/603415528257/scratchpad/d02a/featcache.pkl")
    assert np.allclose(G1.values, ref[0].values) and np.allclose(G2.values, ref[1].values), "port differs from D02"
    print("regex_feats OK", G1.shape, G2.shape)
