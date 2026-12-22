"""4.2开头的词表覆盖诊断：未优化cos差异与全样本聚类/收录关联。

maxcos差异保留为4.3之后的补充结果；4.2的样本选择不依赖该最优值。
只读数据库和模型；不以显著性本身作为删除词项或确认因果的依据。
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import importlib.util
import sqlite3

import fasttext
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.stats import mannwhitneyu, chi2_contingency
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score

ROOT=Path(__file__).resolve().parents[2]
CATEGORIES=('VV','Vs','pV','V (一語化)')


# 统计 JSON 保留机器字段，表格显示论文记号。
BASELINE_LABELS = {
    'cos前复合': 'cos〈vec_复合动词, vec_前项〉',
    'cos后复合': 'cos〈vec_复合动词, vec_后项〉',
    'cos_5_5': 'cos〈vec_复合动词, vec_合成(5,5)〉',
}


def summary(values):
    values=np.asarray(values,float)
    return {'n':len(values),'mean':float(values.mean()),'median':float(np.median(values)),
            'q1':float(np.quantile(values,.25)),'q3':float(np.quantile(values,.75))}


def contrast(x,y):
    u,p=mannwhitneyu(x,y,alternative='two-sided',method='asymptotic')
    return {'directly_listed':summary(x),'not_all_listed':summary(y),'U':float(u),'p':float(p),
            'p_display':f'{p:.6g}' if p else '<1e-300 (浮点下溢)',
            'rank_biserial':float(2*u/(len(x)*len(y))-1),
            'test':'双侧Mann–Whitney U（含并列值校正）；分布/秩差异，不是无条件的中位数差异检验'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'fastcomp.db')
    parser.add_argument('--model',type=Path,default=ROOT/'source/cc.ja.100.bin')
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'coverage')
    args=parser.parse_args();out=args.results;out.mkdir(parents=True,exist_ok=True)
    path=ROOT/'visualization/vec-pca/main.py'
    spec=importlib.util.spec_from_file_location('vector_clustering',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    records,vec_复合动词,excluded=mod.read_vectors(args.source)
    if excluded:raise ValueError('整体向量排除情况改变，请先核对：'+str(excluded))
    model=fasttext.load_model(str(args.model))
    compound_iv=np.array([model.get_word_id(w['compound'])>=0 for w in records])
    three_iv=np.array([model.get_word_id(w['compound'])>=0 and model.get_word_id(w['pre'])>=0
                       and model.get_word_id(w['post'])>=0 for w in records])
    if not np.array_equal(three_iv,[w['allThreeInVocab'] for w in records]):
        raise ValueError('数据库的三词收录标记与模型不一致，停止统计。')
    valid=np.array([w['maxcos'] is not None for w in records])
    maxcos=np.array([w['maxcos'] if w['maxcos'] is not None else np.nan for w in records])
    db=sqlite3.connect(args.source.resolve().as_uri()+'?mode=ro',uri=True)
    originals=db.execute('SELECT "复合动词","前项动词","后项动词","vec前项","vec后项" FROM fastcomp ORDER BY "复合动词","前项动词","后项动词"').fetchall();db.close()
    assert [(r['compound'],r['pre'],r['post']) for r in records]==[r[:3] for r in originals]
    vec_前项=np.array([json.loads(r[3]) for r in originals]);vec_后项=np.array([json.loads(r[4]) for r in originals])
    lengths=[np.linalg.norm(x,axis=1) for x in (vec_复合动词,vec_前项,vec_后项)]
    independent_valid=(lengths[0]>0)&(lengths[1]>0)&(lengths[2]>0)
    assert np.array_equal(independent_valid,valid),'独立向量有效性与既有计算样本不一致'
    baseline={}
    α, β = 5, 5
    vec_合成 = α * vec_前项 + β * vec_后项
    for name,vec in [('cos前复合',vec_前项),('cos后复合',vec_后项),('cos_5_5',vec_合成)]:
        values=np.full(len(records),np.nan)
        denominator=lengths[0]*np.linalg.norm(vec,axis=1)
        np.divide(np.einsum('ij,ij->i',vec_复合动词,vec),denominator,out=values,where=denominator>0)
        baseline[name]=contrast(values[valid&three_iv],values[valid&~three_iv])
    running=0
    for rank,name in enumerate(sorted(baseline,key=lambda k:baseline[k]['p'])):
        running=max(running,baseline[name]['p']*(3-rank));baseline[name]['p_holm_three_baselines']=min(1.,running)
    unit=vec_复合动词/np.linalg.norm(vec_复合动词,axis=1)[:,None]
    coord,explained,_=mod.pca_2d(unit)
    best=None
    for restart in range(10):
        centers,labels=kmeans2(unit,2,iter=60,minit='++',seed=2026+200+restart)
        inertia=float(np.sum((unit-centers[labels])**2))
        if len(np.unique(labels))==2 and (best is None or inertia<best[0]):best=(inertia,labels)
    labels=best[1];order=np.argsort([coord[labels==i,0].mean() for i in range(2)])
    mapping=np.empty(2,int);mapping[order]=np.arange(2);labels=mapping[labels]
    tests={name:contrast(maxcos[valid&flag],maxcos[valid&~flag])
           for name,flag in [('compound_iv',compound_iv),('three_iv',three_iv)]}
    ordered=sorted(tests,key=lambda key:tests[key]['p']);running=0
    for rank,key in enumerate(ordered):
        running=max(running,tests[key]['p']*(2-rank));tests[key]['p_holm_two_definitions']=min(1.,running)
    associations={}
    for name,flag in [('compound_iv',compound_iv),('three_iv',three_iv)]:
        table=np.array([[np.sum((flag==state)&(labels==cluster)) for cluster in range(2)] for state in (False,True)])
        chi,p,df,expected=chi2_contingency(table,correction=False)
        associations[name]={'rows':['未收录/不完全收录','直接收录'],'columns':['C1','C2'],'counts':table.tolist(),
            'chi2':float(chi),'df':int(df),'p':float(p),'p_display':f'{p:.6g}' if p else '<1e-300 (浮点下溢)',
            'minimum_expected_count':float(expected.min()),'cramers_v':float(np.sqrt(chi/table.sum())),
            'ARI':float(adjusted_rand_score(flag,labels)),
            'AMI':float(adjusted_mutual_info_score(flag,labels,average_method='arithmetic'))}
        with (out/f'{name}_cluster_contingency.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow(['收录状态','C1','C2']);writer.writerows(zip(associations[name]['rows'],*table.T))
    by_category={}
    grammar=np.array([r['category'] for r in records])
    for category in CATEGORIES:
        mask=valid&(grammar==category)
        by_category[category]=contrast(maxcos[mask&three_iv],maxcos[mask&~three_iv])
    ordered=sorted(by_category,key=lambda key:by_category[key]['p']);running=0
    for rank,key in enumerate(ordered):
        running=max(running,by_category[key]['p']*(len(ordered)-rank));by_category[key]['p_holm']=min(1.,running)
    result={'source':str(args.source.resolve()),'source_sha256':hashlib.sha256(args.source.read_bytes()).hexdigest(),
        'model':str(args.model.resolve()),'total':len(records),'valid_maxcos':int(valid.sum()),
        'compound_iv':int(compound_iv.sum()),'compound_oov':int((~compound_iv).sum()),
        'three_iv':int(three_iv.sum()),'not_three_iv':int((~three_iv).sum()),
        'unoptimized_baseline_comparisons_three_iv':baseline,
        'maxcos_comparisons':tests,'maxcos_position':'补充诊断，安排在4.3最优化定义之后；不用于4.2开头选择样本。',
        'within_category_three_iv_comparisons':by_category,
        'cluster_associations':associations,'clustering':{'K':2,'dimension':vec_复合动词.shape[1],'unit_vectors':True,
             'restarts':10,'iterations':60,'seed_base':2026,'inertia':best[0],'pca_variance':explained.tolist()},
        'interpretation':'χ²检验关联、Cramér V表示强度；ARI/AMI表示分类一致性。该诊断不是独立语义类别验证。',
        'limitations':['观察性覆盖分层不能证实向量生成方式是唯一原因；频次、表记、语构造可能共同相关。',
            '收录样本也是经过选择的子集，不能将其结论无条件推广至所有复合动词。',
            '不能对有包含关系的全样本与IV子集当成两个独立样本做Mann–Whitney；这里比较互斥IV/OOV组。',
            'p=0仅表示浮点下溢，报告中应写p<0.001或注明数值下限。']}
    (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    with (out/'word_coverage_and_clusters.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['复合动词','前项动词','后项动词','类别','整体直接收录','三词直接收录','maxcos','cluster_K2'])
        writer.writerows([r['compound'],r['pre'],r['post'],r['category'],int(c),int(t),r['maxcos'],int(label)+1]
                         for r,c,t,label in zip(records,compound_iv,three_iv,labels))
    with (out/'unoptimized_baseline_comparisons.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['指标','收录n','收录中位数','未完全收录n','未完全收录中位数','U','p','Holm_p','秩二列相关'])
        for name,item in baseline.items():
            a,b=item['directly_listed'],item['not_all_listed']
            writer.writerow([BASELINE_LABELS[name],a['n'],a['median'],b['n'],b['median'],item['U'],item['p'],item['p_holm_three_baselines'],item['rank_biserial']])
    lines=['# 4.2 fastText词表覆盖与聚类诊断','',
       f'全部{len(records)}项，整体直接收录{compound_iv.sum()}项；三词均收录{three_iv.sum()}项。有效maxcos共{valid.sum()}项。','',
       '4.2开头使用未最优化的单项cos及固定5:5合成cos；maxcos检验只保留为后续补充。',
       '|未优化指标|三词收录中位数|未完全收录中位数|U|Holm p|秩二列相关|','|---|---:|---:|---:|---:|---:|']
    for name,item in baseline.items():
        a,b=item['directly_listed'],item['not_all_listed'];pv=item['p_holm_three_baselines']
        lines.append(f"|{BASELINE_LABELS[name]}|{a['median']:.6f}|{b['median']:.6f}|{item['U']:.1f}|{format(pv,'.6g') if pv else '<1e-300'}|{item['rank_biserial']:.6f}|")
    lines+=['','## maxcos补充比较（不前置到4.2）','',
       '|口径|收录组n/中位数|未收录组n/中位数|U|p|秩二列相关|','|---|---|---|---:|---:|---:|']
    for key,item in tests.items():
        a,b=item['directly_listed'],item['not_all_listed']
        lines.append(f"|{key}|{a['n']} / {a['median']:.6f}|{b['n']} / {b['median']:.6f}|{item['U']:.1f}|{item['p_display']}|{item['rank_biserial']:.6f}|")
    lines+=['','|口径|χ²(df=1)|p|Cramér V|ARI|AMI|','|---|---:|---:|---:|---:|---:|']
    for key,item in associations.items():
        lines.append(f"|{key}|{item['chi2']:.4f}|{item['p_display']}|{item['cramers_v']:.6f}|{item['ARI']:.6f}|{item['AMI']:.6f}|")
    lines+=['','Mann–Whitney U检验的是两互斥样本的分布/秩差异。中位数与IQR是描述统计；未假定两组分布只存在位置平移。',
       '图4-1的“几乎重合”用2×2列联表、χ²和Cramér V量化；统计显著不等于语义有效。',
       '整体IV1417与三词IV1396不是同一口径；四类共同分析样本为后者中的1379项。',
       '建议4.2使用三词IV主分析，并保留全样本敏感性比较。不同筛选所得p值改变不构成筛选效应的直接因果检验。']
    (out/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps({key:result[key] for key in ['total','compound_iv','three_iv','maxcos_comparisons','cluster_associations']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
