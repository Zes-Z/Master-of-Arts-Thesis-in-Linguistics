"""从现有数据库重绘论文与项目静态 SVG；不修改数据或交互 HTML。

4.2先展示全样本词表覆盖诊断，再并列展示两样本的预设参数均值。
第五章统一采用三词直接收录组；类别比较再限于四类明确词项。SVG中文字转为路径。
只重绘第 5.2 节的图 5-1 至图 5-5 时使用 --chapter5，无须加载 fastText 模型。
"""
import argparse
from contextlib import closing
from pathlib import Path
import importlib.util
import json
import re
import sqlite3

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
COLORS = {'VV':'#357f9e','Vs':'#d88344','pV':'#38a589','V (一語化)':'#9879ad'}
plt.rcParams.update({'font.family':'Hiragino Sans','font.size':11,
                     'axes.unicode_minus':False,'svg.fonttype':'path',
                     'svg.hashsalt':'vv-thesis',
                     'mathtext.fontset':'custom', 'mathtext.fallback':'stix',
                     'mathtext.rm':'STIXGeneral', 'mathtext.it':'STIXGeneral:italic',
                     'mathtext.bf':'STIXGeneral:bold', 'mathtext.bfit':'STIXGeneral:bold:italic',
                     'mathtext.cal':'STIXGeneral:italic', 'mathtext.sf':'Songti SC:bold'})

# 与第 3.3 节保持一致。中文下标单独选用可覆盖简体汉字的字体。
VEC_COMPOUND = r'\mathbfit{vec}_{\mathsf{复合动词}}'
VEC_FIRST = r'\mathbfit{vec}_{\mathsf{前项}}'
VEC_SECOND = r'\mathbfit{vec}_{\mathsf{后项}}'
SEM_COMPOUND = r'\mathbf{VV}_{\mathbf{sem}}'
SEM_FIRST = r'\mathbf{V}_{\mathbf{sem}\mathsf{前项}}'
SEM_SECOND = r'\mathbf{V}_{\mathbf{sem}\mathsf{后项}}'


def module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def save(fig,path, *, tight=True):
    for ax in fig.axes:
        for artist in ax.get_children():
            if hasattr(artist,'set_rasterized'):artist.set_rasterized(False)
    fig.savefig(path,format='svg',bbox_inches='tight' if tight else None,
                facecolor='white',metadata={'Date': None})
    plt.close(fig)
    print(path.name)


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(True,color='#e5eaf0',lw=.7,zorder=0)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#b2bcc8')
    ax.tick_params(labelsize=9,colors='#4b5a6b')


def metric_panel(ax, rows, mode, *, category_color=None, common_limits=None):
    # 5-2A、B 与 5-3、5-4 共用坐标定义及范围。分组时颜色只标示语构造。
    point_style = dict(s=8, alpha=.65, linewidths=0, zorder=2)
    if category_color is not None:
        point_style.update(color=category_color, s=9, alpha=.70)
    else:
        point_style.update(cmap='viridis' if mode in ('cos','mn') else 'viridis_r',
                           vmin=0, vmax=1 if mode in ('cos','mn') else 1.4)
    if mode == 'mn':
        fitted = [r for r in rows if r['m'] is not None and r['n'] is not None
                  and (r['m'] != 0 or r['n'] != 0)]
        angles = np.degrees(np.arctan2([r['n'] for r in fitted], [r['m'] for r in fitted]))
        scores = [r['maxcos'] for r in fitted]
        lower, upper = common_limits or (15 * np.floor((angles.min()-1)/15),
                                        15 * np.ceil((angles.max()+1)/15))
        if category_color is None:
            point_style['c'] = scores
        points = ax.scatter(angles, scores, **point_style)
        ax.axvspan(lower, 0, color='#f1f4f7', zorder=0)
        ax.axvspan(90, upper, color='#f1f4f7', zorder=0)
        for deg in (0, 45, 90):
            ax.axvline(deg, color='#8796a8', linestyle='--' if deg == 45 else '-', lw=.9)
        ax.set(xlabel=r'最適係数 $m, n$ の方向角 $\theta$（度）', ylabel='意味合成度（maxcos）', xlim=(lower, upper),
               ylim=(0, 1), xticks=[x for x in (-30,0,45,90,120) if lower <= x <= upper],
               yticks=np.linspace(0, 1, 6))
        ax.set_box_aspect(1)
        style(ax)
        return points, 'maxcos'
    modes={
      'cos':('cos前复合','cos后复合','maxcos',(-.45,1),
             rf'$\cos\langle {VEC_COMPOUND}, {VEC_FIRST}\rangle$',
             rf'$\cos\langle {VEC_COMPOUND}, {VEC_SECOND}\rangle$'),
      'distance':('dis前复合','dis后复合','mindis',(0,4),
                  f'$S({VEC_COMPOUND}, {VEC_FIRST})$', f'$S({VEC_COMPOUND}, {VEC_SECOND})$'),
      'uv':('u','v','mindis',(-.6,.9),'前項の係数 $u$','後項の係数 $v$')}
    x,y,c,limits,xlabel,ylabel=modes[mode]
    if common_limits is not None:
        limits = common_limits
    rows=[r for r in rows if limits[0]<=r[x]<=limits[1] and limits[0]<=r[y]<=limits[1]]
    if category_color is None:
        point_style['c'] = [r[c] for r in rows]
    points=ax.scatter([r[x] for r in rows],[r[y] for r in rows],**point_style)
    ax.plot(limits,limits,'--',lw=.9,c='#8796a8')
    ax.set(xlim=limits,ylim=limits,xlabel=xlabel,ylabel=ylabel)
    if mode == 'cos' and common_limits is not None:
        ticks = np.arange(round(limits[0]*5), 6) / 5
        ax.set(xticks=ticks, yticks=ticks)
    ax.set_aspect('equal');style(ax)
    return points,c


def cluster_figure(cohort,path,right='category',coverage=None):
    words=cohort['words'];xy=np.array([(w['x'],w['y']) for w in words])
    labels=np.array([w['clusters']['2'] for w in words])
    fig,axes=plt.subplots(1,2,figsize=(8.6,4.45) if right=='category' else (9.2,4.55),layout='constrained')
    for ax in axes:
        style(ax)
        ax.set(xlabel=f"PC1 ({cohort['explained'][0]*100:.2f}%)",
               ylabel=f"PC2 ({cohort['explained'][1]*100:.2f}%)")
        ax.set_xlim(xy[:,0].min()-.05,xy[:,0].max()+.05)
        ax.set_ylim(xy[:,1].min()-.05,xy[:,1].max()+.05)
    # 避免 A 的簇色被误读为 B 中的 VV、Vs 标签。
    palette = ('#4e648c','#c55b6b') if right=='category' else list(COLORS.values())[:2]
    for label,color in enumerate(palette):
        mask=labels==label
        axes[0].scatter(*xy[mask].T,s=7,c=color,alpha=.57,linewidths=0,
                         label=f'C{label+1} (n={mask.sum():,})')
    axes[0].set_title('A  100次元 K-means（K=2）',fontsize=12)
    if right=='category':
        grammar=np.array([w['category'] for w in words])
        for label,color in [*COLORS.items(),('その他','#8796a8')]:
            mask=grammar==label if label!='その他' else ~np.isin(grammar,list(COLORS))
            display = label.replace('V (一語化)', 'V（一語化）')
            axes[1].scatter(*xy[mask].T,s=7,c=color,alpha=.57,linewidths=0,
                             label=f'{display} ({mask.sum():,})')
        axes[1].set_title('B  語構造別の分布',fontsize=12)
    else:
        for flag,label,color in [(False,'未収録','#357f9e'),(True,'収録','#d88344')]:
            mask=np.array(coverage)==flag
            axes[1].scatter(*xy[mask].T,s=7,c=color,alpha=.57,linewidths=0,
                             label=f'{label} (n={mask.sum():,})')
        axes[1].set_title('B  複合動詞全体の語彙表収録',fontsize=12)
    for ax in axes:
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=3,
                  frameon=False,fontsize=9,markerscale=1.9,handletextpad=.35,
                  columnspacing=1.0,handlelength=1)
    save(fig,path)


def cluster_comparison_figure(cohort, path):
    """图5-1C–F。使用交互图中的原始聚类标签、同一组投影坐标和轮廓系数。"""
    words = cohort['words']
    xy = np.array([(word['x'], word['y']) for word in words])
    scores = cohort['clusterDiagnostics']
    palette = ('#4e648c', '#c55b6b', '#26977d', '#d38a31', '#8967b2', '#399bc4')
    fig = plt.figure(figsize=(8.6, 8.35))
    grid = fig.add_gridspec(2, 2, left=.088, right=.99, top=.948, bottom=.228,
                            wspace=.25, hspace=.60)
    xlim = xy[:, 0].min() - .05, xy[:, 0].max() + .05
    ylim = xy[:, 1].min() - .05, xy[:, 1].max() + .05
    for i, panel in enumerate('CDEF'):
        k = i + 3
        ax = fig.add_subplot(grid[i // 2, i % 2])
        style(ax)
        ax.set(xlim=xlim, ylim=ylim,
               xlabel=f"PC1 ({cohort['explained'][0]*100:.2f}%)",
               ylabel=f"PC2 ({cohort['explained'][1]*100:.2f}%)")
        ax.tick_params(axis='both', length=2.8)
        ax.set_title(f'{panel}   K = {k}', fontsize=12, pad=6)
        labels = np.array([word['clusters'][str(k)] for word in words])
        if np.bincount(labels, minlength=k).tolist() != scores[str(k)]['sizes']:
            raise ValueError(f'K={k} 时簇标签与词数不一致，请重新生成 PCA 交互图。')
        for j in range(k):
            mask = labels == j
            ax.scatter(*xy[mask].T, s=7, color=palette[j], linewidths=0, alpha=.65,
                       label=f'C{j+1} ({mask.sum():,})')
        handles, labels_for_key = ax.get_legend_handles_labels()
        # 多行图例从左到右阅读。
        ncols = 2 if k == 4 else 3
        order = [j for col in range(ncols) for j in range(col, k, ncols)]
        ax.legend([handles[j] for j in order], [labels_for_key[j] for j in order],
                  loc='upper center', bbox_to_anchor=(.5, -.237), ncol=ncols, borderpad=0,
                  handlelength=1, columnspacing=1.5, markerscale=2.3, handletextpad=.35,
                  frameon=False, fontsize=9.6, labelspacing=.32)

    # 将本节全部候选簇数列在同一行，方便比较未绘图的 K=7、8。
    ks = list(range(2, 9))
    vals = [scores[str(k)]['sampleSilhouette'] for k in ks]
    axis = fig.add_axes([.025, .015, .95, .088])
    axis.set_axis_off()
    table = axis.table(cellText=[['簇数 K', *map(str, ks)],
                                 ['平均轮廓系数', *[f'{v:.5f}' for v in vals]]],
                       colWidths=[.16, *([.12] * len(ks))],
                       cellLoc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10.7)
    for (row, col), cell in table.get_celld().items():
        cell.set_facecolor('#e7f1fa' if row == 0 else '#f8fafc')
        cell.set_edgecolor('white')
        cell.set_linewidth(.7)
        text = cell.get_text()
        text.set_color('#273d50')
        if col == 0:
            text.set_fontfamily('Hiragino Sans GB')
            text.set_weight(300)
        if row == 1 and col == 1 + int(np.argmax(vals)):
            text.set_weight('bold')
    save(fig, path, tight=False)


def chapter5_figures(known, cohort):
    """按正文顺序生成图5-1（含续图）至图5-5。只使用现有的计算结果。"""
    groups = {cat: [r for r in known if r['类别'] == cat] for cat in COLORS}
    if not all(groups.values()):
        raise ValueError('四类语构造中有空组，无法比较。')
    if sorted((w['compound'], w['category']) for w in cohort['words']) != sorted(
            (r['复合动词'], r['类别']) for r in known):
        raise ValueError('PCA 样本和数据库不一致，请先重新运行 visualization/vec-pca/main.py。')
    if any(r['m'] is None or r['n'] is None or (r['m'] == 0 and r['n'] == 0)
           for r in known):
        raise ValueError('系数方向角未定义，请先检查数据库。')

    cluster_figure(cohort, BASE/'fig5-1.svg')
    cluster_comparison_figure(cohort, BASE/'fig5-1cdef.svg')
    angles = np.degrees(np.arctan2([r['n'] for r in known], [r['m'] for r in known]))
    smallest = min(min(r['cos前复合'], r['cos后复合']) for r in known)
    limits = {'cos': (min(0, np.floor(5 * smallest)/5), 1),
              'mn': (min(-35, np.floor(angles.min()-3)), max(125, np.ceil(angles.max()+3)))}
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.35), layout='constrained')
    titles = ['A  構成動詞との余弦類似度', 'B  係数方向角と意味合成度',
              'C  構成動詞との空間的変位', 'D  距離を最小にする係数']
    for ax, mode, title in zip(axes.flat, ('cos','mn','distance','uv'), titles):
        sc, label = metric_panel(ax, known, mode, common_limits=limits.get(mode))
        ax.set_title(title, fontsize=12)
        if mode in ('mn', 'uv'):
            fig.colorbar(sc, ax=ax, label=label, shrink=.8, pad=.025)
    save(fig, BASE/'fig5-2.svg')

    for number, mode in ((3, 'cos'), (4, 'mn')):
        fig, axes = plt.subplots(2, 2, figsize=(7.35, 7.1), layout='constrained')
        for ax, (cat, sample) in zip(axes.flat, groups.items()):
            metric_panel(ax, sample, mode, category_color=COLORS[cat], common_limits=limits[mode])
            label = cat.replace('V (一語化)', 'V（一語化）')
            ax.set_title(f'{label}  (n = {len(sample):,})', fontsize=12, color='#25374a')
            ax.xaxis.label.set_size(10)
            ax.yaxis.label.set_size(10)
        save(fig, BASE/f'fig5-{number}.svg')

    # 与独立箱线图脚本共用绘图函数，以同一批词项的未舍入分数生成图 5-5。
    box = module('maxcos_boxplot', BASE.parent/'maxcos-boxplot/main.py')
    with matplotlib.rc_context({'font.family':box.japanese_font(), 'svg.hashsalt':'maxcos-boxplot'}):
        box.draw({cat: sorted(r['maxcos'] for r in sample) for cat, sample in groups.items()},
                 BASE/'fig5-5.svg')


def diagrams():
    """按论文图 5-7、5-8 的 360×255 画布绘制，语义符号与正文共用下标。"""
    colors = {'input':('#3978b8','#edf3f9'), 'info':('#d97706','#fcf3e8'),
              'rule':('#8b5cb6','#f5f0f8'), 'whole':('#0d9488','#e9f5f4')}
    line = '#78818e'
    for external in (False, True):
        fig = plt.figure(figsize=(360 / 72, 255 / 72))
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 360), ylim=(255, 0))
        ax.axis('off')

        def box(x, y, w, h, symbol, subtitle, kind, size=18):
            edge, fill = colors[kind]
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=7',
                                        fc=fill, ec=edge, lw=1.2))
            ax.text(x+w/2, y+h/2-9, '$'+symbol+'$', ha='center', va='center',
                    fontsize=size, color='black')
            ax.text(x+w/2, y+h/2+11, subtitle, ha='center', va='center',
                    fontsize=12, color='#263445')

        def arrow(x, y0, y1):
            ax.annotate('', xy=(x, y1), xytext=(x, y0), arrowprops=dict(
                arrowstyle='-|>', color=line, lw=1.5, shrinkA=0, shrinkB=0, mutation_scale=14))

        box(12, 12, 100, 58, SEM_FIRST, '前項動詞', 'input')
        box(130, 12, 100, 58, SEM_SECOND, '後項動詞', 'input')
        if external:
            ax.plot([62, 62, 180, 180], [70, 82, 82, 70], color=line, lw=1.5)
            ax.add_patch(Circle((121, 82), 2.8, color=line))
            arrow(121, 82, 99)
            box(35, 102, 172, 47, f'G({SEM_FIRST}, {SEM_SECOND})', '合成による意味', 'rule', 16)
            box(238, 102, 110, 47, 'L', '語彙的意味情報', 'info')
            ax.plot([121, 121, 168], [149, 173, 173], color=line, lw=1.5)
            orange = colors['info'][0]
            ax.plot([293, 293, 192], [149, 173, 173], color=orange, lw=1.5)
            ax.add_patch(Circle((180, 173), 12, ec=orange, fc='#fff5e6', lw=1.3))
            ax.plot([174, 186], [173, 173], color=orange, lw=1.8)
            ax.plot([180, 180], [167, 179], color=orange, lw=1.8)
            arrow(180, 185, 198)
        else:
            box(248, 12, 100, 58, 'T', '追加情報', 'info')
            ax.plot([62, 62, 180, 180], [70, 94, 94, 70], color=line, lw=1.5)
            ax.plot([298, 298, 180], [70, 94, 94], color=colors['info'][0], lw=1.5)
            ax.add_patch(Circle((180, 94), 2.8, color=line, zorder=3))
            arrow(180, 94, 117)
            box(90, 120, 180, 47, 'G', '合成規則', 'rule')
            arrow(180, 167, 197)
        box(90, 200, 180, 44, SEM_COMPOUND, '複合動詞の全体義', 'whole')
        save(fig, BASE/('composition-external.svg' if external else 'composition-internal.svg'),
             tight=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chapter5',action='store_true',help='只生成第 5.2 节图 5-1 至图 5-5 的 SVG（含图 5-1 续图）')
    args = parser.parse_args()
    with closing(sqlite3.connect((ROOT/'fastcomp.db').as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        rows=[dict(r) for r in db.execute('SELECT * FROM fastcomp WHERE maxcos IS NOT NULL ORDER BY "复合动词","前项动词","后项动词"')]
    known=[r for r in rows if r['三词直接收录']]
    html=(ROOT/'visualization/vec-pca/vector-cluster-pca.html').read_text()
    payload=json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>',html,re.S).group(1))
    chapter5_figures(known, payload['cohorts']['known'])
    if args.chapter5:
        return
    anova=module('anova',ROOT/'anova/ch4_2/ch4_2_mixed_anova.py')
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.5),layout='constrained')
    for ax,coverage,title in zip(axes,['all','known'],['A  全有効語（n=2,692）','B  三語収録・四類型（n=1,379）']):
        rec,matrix,_=anova.read_and_compute(ROOT/'fastcomp.db',coverage);style(ax)
        for cat,color in COLORS.items():
            mask=np.array([r[3]==cat for r in rec]);ax.plot(range(9),matrix[mask].mean(axis=0),'-o',ms=3,color=color,label=f'{cat} (n={mask.sum():,})')
        ax.set_xticks(range(9),[f'{i}:{10-i}' for i in range(1,10)])
        ax.set(xlabel=r'前項・後項の事前設定係数比 $\alpha:\beta$',ylabel='平均余弦類似度',ylim=(.25,.67))
        ax.set_title(title,fontsize=11)
        ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False,fontsize=8)
    save(fig,BASE/'fig4-2.svg')
    # Static counterparts to the five project previews use the interactive default cohort.
    for folder,filename,mode in [('cos-v1v2v','cos-v1v2v.svg','cos'),('maxcos-mn','mn.svg','mn'),('distance-v1v2v','distance-v1v2v.svg','distance'),('mindis-uv','uv.svg','uv')]:
        fig,ax=plt.subplots(figsize=(7,6),layout='constrained')
        sc,label=metric_panel(ax,known,mode);fig.colorbar(sc,ax=ax,label=label,pad=.02)
        ax.set_title(f'三語とも収録（n={len(known):,}）',fontsize=12)
        save(fig,ROOT/'visualization'/folder/filename)
    cluster_figure(payload['cohorts']['known'],ROOT/'visualization/vec-pca/vector-cluster-pca.svg')
    import fasttext
    model=fasttext.load_model(str(ROOT/'source/cc.ja.100.bin'))
    full=payload['cohorts']['all'];coverage=[model.get_word_id(w['compound'])>=0 for w in full['words']]
    assert sum(coverage)==1417
    cluster_figure(full,BASE/'fig4-1.svg','coverage',coverage)
    diagrams()


if __name__=='__main__':main()
