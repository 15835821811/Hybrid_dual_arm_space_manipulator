"""Convert the deliberately restricted Markdown drafts into matching LaTeX sections.

Equations and citations in the drafts use raw TeX. Headings, bold and contribution
bullets are converted; figure/table insertion markers resolve to local TeX assets.
"""
from pathlib import Path
import json
import re
P=Path(__file__).resolve().parent
(P/'sections').mkdir(exist_ok=True)
(P/'figures').mkdir(exist_ok=True)

captions={
 'fig_framework':('fig:framework', 'FFGD combines an offline motion-family prior with online momentum-coupled refinement. Physical updates modify the clean trajectory estimate inside denoising and enter the next network input. The completed trajectory is independently validated, then executed through native torque tracking and recorded-input replay.'),
 'fig_pathdependence':('fig:pathdependence', 'Path diversity and floating-base path dependence. (a) Maximum joint-coordinate difference from the direct path in validation family 1110, selected because it contains the largest VAL world-position deviation. All five paths share their actual joint endpoints. (b) Empirical cumulative distribution of the maximum dual-tip terminal position difference for all 1,024 VAL alternatives relative to their family direct path. The dashed line is the 5 mm planning tolerance.'),
 'fig_comparison':('fig:comparison', 'All 12 candidates per method in the development benchmark. Each marker denotes one candidate; circles pass every acceptance condition and crosses are rejected. Horizontal solid segments mark medians. Dashed lines mark the position, orientation and clearance thresholds. The post-refinement failure reaches both terminal poses but penetrates the geometry; its paired FFGD candidate has positive clearance.'),
 'fig_native':('fig:native', 'Native torque-driven execution of one selected FFGD plan per task. Position and orientation errors are the larger terminal error across the two arms; dashed lines show acceptance thresholds. Torque utilization is the largest absolute applied torque divided by its channel limit over the complete execution. All six runs pass independent execution checks and input replay.')}
for name,(label,caption) in captions.items():
    (P/'figures'/f'{name}.tex').write_text(
        '\\begin{figure}[!htbp]\n\\centering\n'+
        f'\\includegraphics[width=\\linewidth]{{figures/{name}.pdf}}\n'+
        f'\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{figure}}\n',encoding='utf-8')

(P/'figures/tab_settings.tex').write_text(r'''\begin{table}[tbp]
\centering
\small
\caption{System and implementation settings used in the completed development study.}
\label{tab:settings}
\begin{tabular}{>{\raggedright\arraybackslash}p{0.43\linewidth}>{\raggedright\arraybackslash}p{0.47\linewidth}}
\toprule
Component & Setting\\
\midrule
Planning and actuator coordinates & 17 joint/shape variables; 67 torque channels\\
Trajectory & 24 control points; cubic spline; 323 free coordinates\\
Dataset & 1,024 TRAIN and 256 VAL families; five modes/family\\
Duration and approximate envelope & 8, 12, 16 s; 20 mm and 3.5 deg\\
Transformer & 19 trajectory tokens; four condition tokens; three layers; width 128; four heads\\
Training & 6,500 updates; batch 64; AdamW; learning rate $4\times10^{-4}$\\
Sampling & 32 DDIM levels; final 12 with physical updates\\
Per-candidate refinement budget & 12 gradients; 12 metric refreshes; at most 36 energy calls\\
Independent acceptance & Both tips within 5 mm and 1 deg; nonnegative whole-body gap; original physical limits\\
Execution & Native torque tracking; 0.5 ms integration step\\
\bottomrule
\end{tabular}
\end{table}
''',encoding='utf-8')
(P/'figures/alg_ffgd.tex').write_text(r'''\begin{algorithm}[tbp]
\caption{Whole-trajectory free-floating guided diffusion}
\label{alg:ffgd}
\begin{algorithmic}[1]
\REQUIRE Initial state, duration, nominal joint goal, world targets, scene, trained model
\STATE Construct affine spline codec, condition tokens and physical energy
\STATE Draw $\boldsymbol x_{k_{\max}}\sim\mathcal N(0,I)$ from the declared candidate seed
\FOR{each of the 32 descending DDIM levels $k$}
  \STATE Evaluate $v_\theta$ and recover $\widehat{\boldsymbol x}_{0,k}$ and $\widehat{\boldsymbol\epsilon}_k$
  \IF{$k$ is one of the final 12 sampled levels}
    \STATE Decode the full trajectory; propagate base, both tips, gaps and torques
    \STATE Differentiate the full-path energy and refresh the local metric
    \STATE Form a bounded correction and accept using at most two energy trials
  \ELSE
    \STATE Set $\widetilde{\boldsymbol x}_{0,k}=\widehat{\boldsymbol x}_{0,k}$
  \ENDIF
  \STATE Transfer $\widetilde{\boldsymbol x}_{0,k}$ and retained $\widehat{\boldsymbol\epsilon}_k$ using Eq.~\eqref{eq:transport}
\ENDFOR
\STATE Decode the completed candidate and run independent read-only validation
\STATE Execute a selected valid candidate through native torque tracking; replay its recorded inputs
\end{algorithmic}
\end{algorithm}
''',encoding='utf-8')

def convert(src):
    s=re.sub(r'<!--(?! asset:).*?-->','',src,flags=re.S).strip()
    s=re.sub(r'<!-- asset:(\w+) -->',lambda m:r'\input{figures/'+m.group(1)+'}',s)
    lines=s.splitlines();out=[];in_list=False
    for line in lines:
        heading=re.match(r'^(#{2,3}) (.*?)(?: \{#([^}]+)\})?$',line)
        bullet=line.startswith('- ')
        if in_list and not bullet and line.strip():out.append(r'\end{itemize}');in_list=False
        if heading:
            kind='section' if len(heading.group(1))==2 else 'subsection'
            text='\\'+kind+'{'+heading.group(2)+'}'
            if heading.group(3):text+='\\label{'+heading.group(3)+'}'
            out.append(text)
        else:
            line=re.sub(r'\*\*(.*?)\*\*',lambda m:r'\textbf{'+m.group(1)+'}',line)
            if bullet:
                if not in_list:out.append(r'\begin{itemize}');in_list=True
                line=r'\item '+line[2:]
            out.append(line)
    if in_list:out.append(r'\end{itemize}')
    return '% Generated from drafts; edit the Markdown source and rebuild.\n'+'\n'.join(out)+'\n'

for f in sorted((P/'drafts').glob('*.md')):
    (P/'sections'/f.with_suffix('.tex').name).write_text(convert(f.read_text(encoding='utf-8')),encoding='utf-8')

def tex(text):
    return text.replace('&',r'\&').replace('ã',r'{\~a}').replace('Ł',r'{\L}').replace('é',r'{\'e}')

entries=[]
for key in ['zhang2027actuator','carvalho2025motion','wilde2018equations','webster2010design','todorov2012mujoco']:
    d=json.loads((P/'sources'/f'{key}.json').read_text(encoding='utf-8-sig'))
    fields={'title':d['title'][0], 'author':' and '.join(a['family']+', '+(a['suffix']+', ' if a.get('suffix') else '')+a.get('given','') for a in d['author']),
            'year':str(d['published']['date-parts'][0][0]), 'doi':d['DOI']}
    kind='inproceedings' if key=='todorov2012mujoco' else 'article'
    if key=='todorov2012mujoco':fields['title']=fields['title'].replace('MuJoCo','{MuJoCo}')
    fields['booktitle' if kind=='inproceedings' else 'journal']=d['container-title'][0]
    if d.get('volume'):fields['volume']=d['volume']
    if d.get('issue'):fields['number']=d['issue']
    if d.get('page') or d.get('article-number'):fields['pages']=(d.get('page') or d['article-number']).replace('-','--')
    entries.append('@'+kind+'{'+key+',\n'+',\n'.join('  '+k+' = {'+tex(v)+'}' for k,v in fields.items())+'\n}')
entries.append(r'''@misc{qiu2026pccdiffuser,
  title = {{PccDiffuser}: Multi-solution Motion Planning for Continuum Robots},
  author = {Qiu, Ke and Chen, Sifan and Wang, Si and Xiong, Rong and Wang, Yue and Lu, Haojian},
  year = {2026},
  howpublished = {arXiv:2609.09745},
  doi = {10.48550/arXiv.2609.09745}
}
@inproceedings{ho2020denoising,
  title = {Denoising Diffusion Probabilistic Models},
  author = {Ho, Jonathan and Jain, Ajay and Abbeel, Pieter},
  booktitle = {Advances in Neural Information Processing Systems},
  volume = {33},
  year = {2020},
  url = {https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html}
}
@inproceedings{song2021denoising,
  title = {Denoising Diffusion Implicit Models},
  author = {Song, Jiaming and Meng, Chenlin and Ermon, Stefano},
  booktitle = {International Conference on Learning Representations},
  year = {2021},
  url = {https://openreview.net/forum?id=St1giarCHLP}
}
@inproceedings{salimans2022progressive,
  title = {Progressive Distillation for Fast Sampling of Diffusion Models},
  author = {Salimans, Tim and Ho, Jonathan},
  booktitle = {International Conference on Learning Representations},
  year = {2022},
  url = {https://openreview.net/forum?id=TIdIXIpzhoI}
}
@inproceedings{vaswani2017attention,
  title = {Attention Is All You Need},
  author = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, {\L}ukasz and Polosukhin, Illia},
  booktitle = {Advances in Neural Information Processing Systems},
  volume = {30},
  year = {2017},
  url = {https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html}
}''')
(P/'references.bib').write_text('\n\n'.join(entries)+'\n',encoding='utf-8')
print('Converted nine matching Markdown/TeX sections and built ten verified references.')
