"""Static manuscript integrity and selected evidence checks; no experiments run."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import subprocess

P=Path(__file__).resolve().parent
ROOT=P.parent
tex_files=[P/'main.tex',*sorted((P/'sections').glob('*.tex')),*sorted((P/'figures').glob('*.tex'))]
texts={f.relative_to(P).as_posix():f.read_text(encoding='utf-8') for f in tex_files}
text='\n'.join(texts.values())
labels=re.findall(r'\\label\{([^}]+)\}',text)
references=re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',text)
citations={k.strip() for block in re.findall(r'\\cite\w*\{([^}]+)\}',text) for k in block.split(',')}
bib=(P/'references.bib').read_text(encoding='utf-8')
entries=set(re.findall(r'@\w+\{([^,]+),',bib))
assert not set(references)-set(labels), 'Undefined cross-reference'
assert not [x for x,n in Counter(labels).items() if n>1], 'Duplicate label'
assert citations==entries, 'Missing or uncited bibliography entries'
inputs=re.findall(r'\\input\{([^}]+)\}',text)
assert all((P/(s+'.tex')).exists() for s in inputs), 'Missing input file'
assert all('sections/'+f.stem in inputs for f in (P/'sections').glob('*.tex')), 'Unreferenced section'
assert not re.search(r'\b(TODO|FIXME|XXX)\b|\[VERIFY\]',text), 'Unresolved drafting marker'
log=(P/'main.log').read_text(encoding='utf-8',errors='replace')
assert 'Output written on main.pdf' in log
assert not re.search(r'Citation .* undefined|Reference .* undefined|There were undefined|^! ',log,re.M)
assert 'operatorname{sat}' in texts['sections/04_method.tex']
assert r'\mathcal U(0.23,0.77)' in texts['sections/04_method.tex']
for md in (P/'drafts').glob('*.md'):
    assert (P/'sections'/md.with_suffix('.tex').name).exists()

c=json.loads((ROOT/'artifacts/ffgd/paper_dev_joint_pairs/20261201_base_v2/comparison.json').read_text(encoding='utf-8'))
n=json.loads((ROOT/'artifacts/ffgd/joint_pair_scope/engineering_summary.json').read_text(encoding='utf-8'))
assert len(c['tasks'])==6
for key,count in [('bare',0),('quintic',12),('post',11),('guided',12)]:
    rows=[r for task in c['tasks'] for r in task['stages'][key]['records']]
    assert len(rows)==12
    assert sum(r['status']=='PLAN_VALID' for r in rows)==count
assert n['native_passes']==6 and n['native_steps_total']==160000
reduction=100*(1-c['summary']['guided']['all_results']['terminal_position_mm']['median']/c['summary']['bare']['all_results']['terminal_position_mm']['median'])
assert round(reduction,1)==72.6
pdf_info=subprocess.check_output(['pdfinfo',str(P/'main.pdf')],text=True,encoding='utf-8',errors='replace')
pages=int(re.search(r'Pages:\s+(\d+)',pdf_info).group(1))
report={'status':'PASS','pdf_pages':pages,'markdown_sections':len(list((P/'drafts').glob('*.md'))),
        'latex_sections':len(list((P/'sections').glob('*.tex'))),'citations':len(citations),
        'cross_references_resolved':len(references),'labels':len(labels),
        'position_error_reduction_percent':reduction,
        'candidate_pass_counts':{k:c['summary'][k]['candidate_passes'] for k in c['summary']},
        'pdf_sha256':hashlib.sha256((P/'main.pdf').read_bytes()).hexdigest(),
        'remaining_log_notes':re.findall(r'(?:Overfull|Underfull)[^\n]*',log)}
(P/'draft_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
