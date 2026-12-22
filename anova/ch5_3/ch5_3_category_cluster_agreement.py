"""5.4 四类语构造与K=4无监督聚类的一致性（ARI/AMI及标签置换检验）。

三词均收录、四类明确的统一样本。比较100维 vec_复合动词 与 m、n、maxcos 三维特征。
m、n 使用原始词向量的最小二乘代表系数。标准化按列跨词项进行。PCA不参与聚类。
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sqlite3

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.stats import kruskal
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix, expected_mutual_information

ROOT=Path(__file__).resolve().parents[2]
CATEGORIES=('VV','Vs','pV','V (一語化)')
METRICS=('cos前复合','cos后复合','cos前后','maxcos')


def holm(values):
    result=np.empty(len(values));running=0.
    for rank,index in enumerate(np.argsort(values)):
        running=max(running,values[index]*(len(values)-rank));result[index]=min(1.,running)
    return result.tolist()


def cluster(x,seed):
    best=None
    for restart in range(10):
        centers,labels=kmeans2(x,4,iter=60,minit='++',seed=seed+400+restart)
        if len(np.unique(labels))!=4:continue
        inertia=float(np.sum((x-centers[labels])**2))
        if best is None or inertia<best[0]:best=inertia,labels.copy(),centers.copy()
    if best is None:raise ValueError('K=4聚类出现空簇。')
    inertia,labels,centers=best
    order=np.lexsort(tuple(centers[:,j] for j in range(centers.shape[1]-1,-1,-1)))
    mapping=np.empty(4,int);mapping[order]=np.arange(4)
    return mapping[labels],inertia


def fixed_margin_scorer(truth,labels):
    """标签置换保持列、行边际不变；缓存AMI的机会期望，避免重复计算。"""
    n=len(truth);table=contingency_matrix(truth,labels)
    a=table.sum(axis=1);b=table.sum(axis=0)
    choose=lambda z:np.sum(z*(z-1)/2)
    total=n*(n-1)/2;sum_a=choose(a);sum_b=choose(b)
    expected_pairs=sum_a*sum_b/total
    ari_den=(sum_a+sum_b)/2-expected_pairs
    probabilities_a=a/n;probabilities_b=b/n
    entropy_a=-np.sum(probabilities_a*np.log(probabilities_a))
    entropy_b=-np.sum(probabilities_b*np.log(probabilities_b))
    emi=float(expected_mutual_information(table,n))
    ami_den=(entropy_a+entropy_b)/2-emi
    products=a[:,None]*b[None,:]

    def score(t):
        ari=(choose(t)-expected_pairs)/ari_den
        valid=t>0
        mi=float(np.sum(t[valid]/n*np.log(t[valid]*n/products[valid])))
        return float(ari),float((mi-emi)/ami_den)
    return score


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'fastcomp.db')
    p.add_argument('--results',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--permutations',type=int,default=9999)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--parameter-scaling',choices=['zscore','raw'],default='zscore')
    args=p.parse_args()
    if args.permutations<1:p.error('--permutations须为正数。')
    out=args.results;out.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(args.source.resolve().as_uri()+'?mode=ro',uri=True);con.row_factory=sqlite3.Row
    rows=[dict(r) for r in con.execute('SELECT * FROM fastcomp WHERE "三词直接收录"=1 AND m IS NOT NULL AND n IS NOT NULL AND maxcos IS NOT NULL ORDER BY "复合动词","前项动词","后项动词"') if r['类别'] in CATEGORIES];con.close()
    truth=np.array([CATEGORIES.index(r['类别']) for r in rows]);n=len(rows)
    vec_复合动词=np.array([json.loads(r['vec复合']) for r in rows],float)
    if vec_复合动词.shape!=(n,100) or not np.isfinite(vec_复合动词).all():raise ValueError('vec_复合动词 的维数或数值异常。')
    vec_复合动词=vec_复合动词/np.linalg.norm(vec_复合动词,axis=1)[:,None]
    parameter_names=('m','n','maxcos')
    parameter_raw=np.array([[r[key] for key in parameter_names] for r in rows],float)
    if not np.isfinite(parameter_raw).all():raise ValueError('系数或maxcos存在无效数值。')
    mean=parameter_raw.mean(axis=0);sd=parameter_raw.std(axis=0)
    if np.any(sd==0):raise ValueError('系数特征存在常数列。')
    parameters=(parameter_raw-mean)/sd if args.parameter_scaling=='zscore' else parameter_raw
    matrices={'whole_vector_100d':vec_复合动词,'mn_maxcos_3d':parameters}
    results={};observed={};scorers={};cluster_labels={}
    for name,x in matrices.items():
        labels,inertia=cluster(x,args.seed);cluster_labels[name]=labels
        table=np.bincount(truth*4+labels,minlength=16).reshape(4,4)
        scorer=fixed_margin_scorer(truth,labels);obs=scorer(table)
        reference=(adjusted_rand_score(truth,labels),adjusted_mutual_info_score(truth,labels,average_method='arithmetic'))
        np.testing.assert_allclose(obs,reference,rtol=1e-10,atol=1e-12)
        observed[name]=np.array(obs);scorers[name]=scorer
        results[name]={'n':n,'dimension':x.shape[1],'K':4,'inertia':inertia,
            'ARI':obs[0],'AMI':obs[1],'sizes':np.bincount(labels,minlength=4).tolist(),
            'contingency':table.tolist(),'rows':list(CATEGORIES),'columns':['C1','C2','C3','C4'],
            'preprocessing':'vec_复合动词 按词项做 L2 单位化' if name=='whole_vector_100d' else f'm、n、maxcos；跨词项列{args.parameter_scaling}；不改写数据库原系数，z分数坐标不是原始系数比例',
            'feature_names':list(parameter_names) if name=='mn_maxcos_3d' else '100维整体向量',
            'parameter_mean':mean.tolist() if name=='mn_maxcos_3d' else None,
            'parameter_sd':sd.tolist() if name=='mn_maxcos_3d' else None}
        for kind,values in [('counts',table),('row_proportions',table/table.sum(axis=1)[:,None]),
                             ('column_proportions',table/table.sum(axis=0)[None,:])]:
            with (out/f'{name}_{kind}_4x4.csv').open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.writer(f);writer.writerow(['語構造','C1','C2','C3','C4'])
                writer.writerows([label,*values[i]] for i,label in enumerate(CATEGORIES))
        profiles=[]
        for j in range(4):
            selected=[r for r,label in zip(rows,labels) if label==j]
            profile={'cluster':f'C{j+1}','n':len(selected)}
            for feature in ('m','n',*METRICS):
                profile[feature+'_median']=float(np.median([r[feature] for r in selected]))
            profile['pre_closer_proportion']=float(np.mean([r['cos前复合']>r['cos后复合'] for r in selected]))
            profiles.append(profile)
        results[name]['cluster_profiles']=profiles
        with (out/f'{name}_cluster_profiles.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(profiles[0]));writer.writeheader();writer.writerows(profiles)
    rng=np.random.default_rng(args.seed)
    nulls={name:np.empty((args.permutations,2)) for name in matrices}
    for iteration in range(args.permutations):
        shuffled=rng.permutation(truth)
        for name,labels in cluster_labels.items():
            table=np.bincount(shuffled*4+labels,minlength=16).reshape(4,4)
            nulls[name][iteration]=scorers[name](table)
    for name,values in nulls.items():
        counts=np.sum(values>=observed[name]-1e-12,axis=0)
        for j,metric in enumerate(('ARI','AMI')):
            results[name][metric+'_permutation_p']=float((counts[j]+1)/(args.permutations+1))
            results[name][metric+'_null_mean']=float(values[:,j].mean())
            results[name][metric+'_null_q95']=float(np.quantile(values[:,j],.95))
        with (out/f'{name}_permutation_null.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow(['ARI','AMI']);writer.writerows(values)
    names=list(results)
    for metric in ('ARI','AMI'):
        adjusted=holm([results[name][metric+'_permutation_p'] for name in names])
        for name,value in zip(names,adjusted):results[name][metric+'_permutation_p_holm']=value
    descriptive={}
    for metric in METRICS:
        groups=[np.array([r[metric] for r in rows if r['类别']==cat]) for cat in CATEGORIES]
        h,pvalue=kruskal(*groups)
        descriptive[metric]={'H':float(h),'df':3,'p':float(pvalue),
             'groups':{cat:{'n':len(g),'median':float(np.median(g)),'q1':float(np.quantile(g,.25)),
                            'q3':float(np.quantile(g,.75))} for cat,g in zip(CATEGORIES,groups)}}
    for name,value in zip(descriptive,holm([r['p'] for r in descriptive.values()])):descriptive[name]['p_holm_four_metrics']=value
    report={'source':str(args.source.resolve()),'source_sha256':hashlib.sha256(args.source.read_bytes()).hexdigest(),
            'sample':'三词均直接收录，四类明确，具有有效cos与maxcos；两组实验完全同样本',
            'n':n,'category_counts':{cat:int(np.sum(truth==j)) for j,cat in enumerate(CATEGORIES)},
            'seed':args.seed,'restarts':10,'iterations':60,'permutations':args.permutations,
            'permutation_method':'固定聚类标签，每次随机打乱先验类别标签，保持两边类别大小；两实验共用每次置换。单侧>=；(b+1)/(B+1)。',
            'multiple_testing':'主指标ARI的两项p值作Holm校正；辅助AMI另为两项一组。四项Kruskal检验另作Holm。',
            'clusters':results,'category_differences':descriptive,
            'feature_groups':'100维 vec_复合动词 与三维 (m, n, maxcos) 两组特征。',
            'limitations':['强制K=4用于同类别数对应比较，并非证明四个自然簇。',
                '显著高于随机不等于高度一致；须同时报告ARI/AMI大小和行/列比例。',
                '两组分数高低只作描述；当前置换检验没有直接检验两种特征的优劣差异。',
                'K-means未使用先验标签进行预处理、选K或挑选重启。C1至C4是各实验任意簇号，跨实验不直接对应。',
                'm、n为原始向量的最小二乘代表系数，其大小包含向量模长信息。三维聚类同时利用系数的尺度与方向和maxcos，解释簇时须结合系数比、词义与单项余弦。',
                '词项共享构成动词，标签置换假设词项可交换；未控制构成动词族相关性。']}
    (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    with (out/'word_assignments.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['复合动词','前项动词','后项动词','类别',*METRICS,'m','n',*names])
        writer.writerows([r['复合动词'],r['前项动词'],r['后项动词'],r['类别'],*[r[k] for k in METRICS],r['m'],r['n'],
                          *[int(cluster_labels[name][i])+1 for name in names]] for i,r in enumerate(rows))
    lines=['# 5.4 先验语构造分类与四簇聚类的一致性','',f'共同样本：{n}项。K=4；置换{args.permutations}次；比较 vec_复合动词 与 (m, n, maxcos) 两组特征。','',
        '|特征空间|ARI|ARI置换p（Holm）|AMI|AMI置换p（Holm）|','|---|---:|---:|---:|---:|']
    for name,r in results.items():lines.append(f"|{name}|{r['ARI']:.6f}|{r['ARI_permutation_p_holm']:.6f}|{r['AMI']:.6f}|{r['AMI_permutation_p_holm']:.6f}|")
    lines+=['','m、n、maxcos默认按总体均值及标准差作跨词项列z分数转换（--parameter-scaling raw保留原尺度）；不进行逐词系数归一化。100维向量单位化。PCA不参与聚类。',
        '先查看ARI/AMI的实际大小，再判断是否高于随机水平；p小不意味着能够复现既有分类。4×4表同时输出计数、行比例和列比例。',
        'm、n采用直接最小二乘代表解。三维聚类同时利用系数的尺度与方向和maxcos；图中的方向角仅用于呈现比例。语言学解释需结合原始向量模长、单项余弦与词义。',
        '表内两组指标的差值尚未作专门推断检验，只能描述当前方案所得一致性高低。']
    for name,r in results.items():
        lines+=['',f'## {name} 的4×4列联表','','|語構造|C1|C2|C3|C4|','|---|---:|---:|---:|---:|']
        lines += ['|'+cat+'|'+'|'.join(map(str,row))+'|' for cat,row in zip(CATEGORIES,r['contingency'])]
    (out/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
