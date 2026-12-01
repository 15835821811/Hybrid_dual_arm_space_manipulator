"""Rebuild manuscript figures and numeric tables from completed, read-only evidence."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
OUT = PAPER / 'figures'
OUT.mkdir(exist_ok=True)
DATA = ROOT / 'artifacts/ffgd/runs/20261130T143100_joint_pair_prior_89cdd0'
BENCH = ROOT / 'artifacts/ffgd/paper_dev_joint_pairs/20261201_base_v2'
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
comparison = read(BENCH / 'comparison.json')
native_path = ROOT / 'artifacts/ffgd/joint_pair_scope/engineering_summary.json'
native = read(native_path)
colors = ['#64748b', '#d97706', '#7c3a95', '#087e8b']
methods = ['bare', 'quintic', 'post', 'guided']
names = ['Bare\ndiffusion', 'Analytic +\noptimization', 'Diffusion +\npost-refinement', 'FFGD']
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9.5,
    'axes.labelsize':10, 'axes.titlesize':11, 'axes.spines.top':False,
    'axes.spines.right':False, 'axes.grid':True, 'grid.alpha':.2,
    'pdf.fonttype':42, 'ps.fonttype':42, 'savefig.bbox':'tight'})

def save(fig, name):
    fig.savefig(OUT / (name+'.pdf'), bbox_inches='tight')
    fig.savefig(OUT / (name+'.png'), dpi=180, bbox_inches='tight')
    plt.close(fig)

def diagram():
    fig,ax=plt.subplots(figsize=(11.0,5.5))
    ax.set_xlim(0,11);ax.set_ylim(0,5.6);ax.axis('off')
    def box(x,y,w,h,title,body,color='#e7f2f3'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08,rounding_size=0.08',
                                  facecolor=color,edgecolor='#47616c',lw=.8))
        ax.text(x+w/2,y+h-.22,title,ha='center',va='center',weight='bold',fontsize=9.5)
        ax.text(x+w/2,y+.36,body,ha='center',va='center',fontsize=8.5,linespacing=1.5)
    def arrow(p,q,color='#395361',style='-|>',rad=0):
        ax.add_patch(FancyArrowPatch(p,q,arrowstyle=style,mutation_scale=12,lw=1.3,
                                    color=color,connectionstyle=f'arc3,rad={rad}'))
    ax.text(.1,5.43,'OFFLINE  |  learn reusable joint-motion families',weight='bold',fontsize=11,color='#274552')
    box(.15,3.95,2.55,1.15,'Random endpoint pairs','Shared state and joint endpoints\nFive distinct motion curves', '#eef1f5')
    box(3.05,3.95,2.55,1.15,'Fit and screen splines','24 cubic control points\nFamily-disjoint TRAIN / VAL', '#eef1f5')
    box(5.95,3.95,2.55,1.15,'Learn motion distribution','Conditional Transformer\n323 free trajectory coordinates', '#eef1f5')
    arrow((2.78,4.5),(2.96,4.5));arrow((5.68,4.5),(5.86,4.5))
    ax.text(.1,3.5,'ONLINE  |  generate and refine',weight='bold',fontsize=11,color='#274552')
    box(.15,1.95,2.4,1.18,'Initial noise + condition','Initial state, duration\nNominal joint endpoint')
    box(2.95,1.95,2.4,1.18,'Denoise and transport','Clean estimate + bounded update\nRetain network noise estimate')
    box(5.75,1.95,2.4,1.18,'Validate trajectory','Both world-frame goals\nGeometry and physical limits')
    box(8.55,1.95,2.2,1.18,'Execute and replay','Native torque tracking\nRecorded-input replay')
    arrow((2.64,2.55),(2.86,2.55));arrow((5.44,2.55),(5.66,2.55));arrow((8.24,2.55),(8.46,2.55))
    arrow((7.2,3.85),(4.3,3.23),color='#64748b')
    box(2.95,.15,5.2,1.15,'Shared momentum-coupled physical model',
        'Joint motion → floating base → both tips, gaps, torques\nExact world goals + scene + actuator limits', '#fcebdd')
    arrow((3.5,1.85),(3.5,1.4),color='#ae581f')
    arrow((4.8,1.4),(4.8,1.85),color='#ae581f')
    ax.text(3.25,1.61,'decode',ha='right',va='center',fontsize=8,color='#8f451c')
    ax.text(5.04,1.61,'full-path gradient',ha='left',va='center',fontsize=8,color='#8f451c')
    save(fig,'fig_framework')

def spline_basis(u,n=24,p=3):
    knots=np.r_[np.zeros(p+1), np.linspace(0,1,n-p+1)[1:-1],np.ones(p+1)]
    basis=((u[:,None]>=knots[:-1])&(u[:,None]<knots[1:])).astype(float)
    for degree in range(1,p+1):
        out=np.zeros((len(u),len(knots)-degree-1))
        for i in range(out.shape[1]):
            left=knots[i+degree]-knots[i]
            right=knots[i+degree+1]-knots[i+1]
            if left:out[:,i]+=(u-knots[i])/left*basis[:,i]
            if right:out[:,i]+=(knots[i+degree+1]-u)/right*basis[:,i+1]
        basis=out
    basis[u==1]=0;basis[u==1,-1]=1
    return basis

families=[]
for f in sorted((DATA/'families').glob('*/family.json')):
    meta=read(f)
    if meta.get('complete') and meta.get('split')=='VAL':
        families.append((f.parent,meta))
spread=np.array([r['position_error_m']*1000 for _,f in families for r in f['selected'] if r['mode']>0])
assert len(spread)==1024 and int((spread>5).sum())==161

def path_dependence():
    fig,axs=plt.subplots(1,2,figsize=(10.8,3.7),layout='constrained')
    family=DATA/'families/001110';u=np.linspace(0,1,201);basis=spline_basis(u)
    paths=[basis@np.load(family/f'mode_{m:02d}.npz')['control'] for m in range(5)]
    palette=['#526472','#087e8b','#d97706','#7c3a95','#b43c42']
    for m,p in enumerate(paths):
        axs[0].plot(u,np.max(np.abs(p-paths[0]),axis=1),lw=1.9,color=palette[m],label=f'Mode {m}')
    axs[0].set(xlabel='Normalized motion time',ylabel='Maximum joint difference from direct mode (rad)',
               title='(a) Five paths with identical joint endpoints',xlim=(0,1),ylim=(-.015,.62))
    axs[0].legend(ncol=3,frameon=False,fontsize=8,loc='upper left')
    x=np.sort(spread);y=np.arange(1,len(x)+1)/len(x)
    axs[1].step(x,y,where='post',color='#087e8b',lw=2)
    axs[1].axvline(5,color='#b43c42',ls='--',lw=1.2,label='5 mm task tolerance')
    axs[1].set(xlabel='Terminal world-position difference (mm)',ylabel='Fraction of alternative paths',
               title='(b) Same-endpoint path dependence in VAL',xlim=(0,17.5),ylim=(0,1.02))
    axs[1].text(8.1,.31,'1,024 alternative paths\nMedian 2.38 mm\n161 paths exceed 5 mm',fontsize=9,
                bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
    axs[1].legend(frameon=False,loc='lower right',fontsize=8)
    save(fig,'fig_pathdependence')

def compare():
    fig,axs=plt.subplots(1,3,figsize=(11.6,3.75),layout='constrained')
    metrics=[('max_position_mm',1,5,'Maximum dual-tip position error (mm)','(a) Terminal position'),
             ('max_rotation_deg',1,1,'Maximum dual-tip orientation error (deg)','(b) Terminal orientation'),
             ('clearance_m',1000,0,'Minimum whole-body clearance (mm)','(c) Whole-body feasibility')]
    for ax,(key,mult,threshold,yl,title) in zip(axs,metrics):
        for j,method in enumerate(methods):
            rows=[r for t in comparison['tasks'] for r in t['stages'][method]['records']]
            v=np.array([r[key]*mult for r in rows]);jitter=np.tile([-.06,.06],6)+np.repeat(np.linspace(-.14,.14,6),2)
            for xi,vi,r in zip(j+jitter,v,rows):
                ax.scatter(xi,vi,s=23,c=colors[j],marker='o' if r['status']=='PLAN_VALID' else 'x',linewidths=1.2,zorder=3)
            ax.plot([j-.24,j+.24],[np.median(v)]*2,color=colors[j],lw=2.4,zorder=4)
        ax.axhline(threshold,color='#b43c42',ls='--',lw=1)
        ax.set_xticks(range(4),names,fontsize=8);ax.set(ylabel=yl,title=title,xlim=(-.5,3.5))
        ax.grid(axis='x',visible=False)
    axs[0].set_ylim(0,29);axs[1].set_ylim(0,1.32);axs[2].set_ylim(-41,13)
    axs[2].annotate('Paired D1 failure',xy=(2-.2,-12.834675),xytext=(.4,-22),fontsize=8,
                    arrowprops=dict(arrowstyle='->',color='#6b4b70'),color='#623f6b')
    save(fig,'fig_comparison')

def execution():
    rec=native['native_records'];xx=np.arange(6)
    fig,axs=plt.subplots(1,3,figsize=(10.8,3.3),layout='constrained')
    specs=[('position_mm',1,5,'Actual terminal position error (mm)','(a) Position',5.5),
           ('rotation_deg',1,1,'Actual terminal orientation error (deg)','(b) Orientation',1.1),
           ('torque_ratio',100,None,'Peak actuator utilization (%)','(c) Torque utilization',2.45)]
    for ax,(key,mult,gate,ylabel,title,top) in zip(axs,specs):
        ax.bar(xx,[r[key]*mult for r in rec],color='#087e8b',width=.64)
        if gate is not None:ax.axhline(gate,ls='--',lw=1,color='#b43c42')
        ax.set_xticks(xx,[f'D{i+1}' for i in xx]);ax.set(ylabel=ylabel,title=title,ylim=(0,top));ax.grid(axis='x',visible=False)
    save(fig,'fig_native')

def tables():
    lines=[r'\begin{table}[tbp]',r'\centering',r'\small',
      r'\caption{Four-method development comparison on six tasks with two candidates each. Pose errors are the maximum across both tips for each candidate and include all candidates. Time is median task-level wall time for two candidates and planning-time validation.}',
      r'\label{tab:comparison}',r'\setlength{\tabcolsep}{5pt}',
      r'\begin{tabular}{lccccc}',r'\toprule',
      r'Method & Valid & Solved & Position (mm) & Rotation (deg) & Time (s)\\',
      r' & candidates & tasks & median / max & median / max & per task\\',r'\midrule']
    labels=['Bare diffusion','Analytic + optimization','Diffusion + post-refinement','FFGD']
    for method,label in zip(methods,labels):
        s=comparison['summary'][method];p=s['all_results']['terminal_position_mm'];a=s['all_results']['terminal_rotation_deg']
        lines.append(f"{label} & {s['candidate_passes']}/12 & {s['tasks_passed']}/6 & {p['median']:.2f} / {p['maximum']:.2f} & {a['median']:.3f} / {a['maximum']:.3f} & {s['unit_wall_seconds']['median']:.2f}\\\\")
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (OUT/'tab_comparison.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    nlines=[r'\begin{table}[tbp]',r'\centering',r'\small',r'\caption{Native torque execution of one selected FFGD plan per development task. Position and orientation report the worse terminal error across the two arms.}',
        r'\label{tab:native}',r'\begin{tabular}{lrrrr}',r'\toprule',
        r'Task & Steps & Position (mm) & Rotation (deg) & Clearance (mm)\\',r'\midrule']
    for i,r in enumerate(native['native_records']):
        nlines.append(f"D{i+1} & {r['executed_steps']:,} & {r['position_mm']:.3f} & {r['rotation_deg']:.3f} & {r['clearance_mm']:.3f}\\\\")
    nlines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (OUT/'tab_native.tex').write_text('\n'.join(nlines)+'\n',encoding='utf-8')

diagram();path_dependence();compare();execution();tables()
provenance=[]
for path in [BENCH/'comparison.json',BENCH/'data_terminal_spread.json',native_path,
             DATA/'dataset_manifest.json',DATA/'families/001110/family.json',Path(__file__)]:
    provenance.append({'path':str(path.relative_to(ROOT)), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
(OUT/'provenance.json').write_text(json.dumps({'sources':provenance,
    'val_path_count':len(spread),'val_paths_above_5mm':int((spread>5).sum()),
    'val_position_median_mm':float(np.median(spread)),'val_position_max_mm':float(spread.max()),
    'development_summary':comparison['summary']},ensure_ascii=False,indent=2),encoding='utf-8')
print('Created four figures, two numeric tables, and provenance.json from completed evidence.')
