"""Build a self-contained source notebook while preserving fixed course cells."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import pprint
import uuid

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def cell(kind, source):
    result={'cell_type':kind,'id':uuid.uuid4().hex[:8],'metadata':{},'source':source.splitlines(keepends=True)}
    if kind=='code': result.update(execution_count=None,outputs=[])
    return result


def build(plan):
    original=json.loads((HERE/'AILAB_w10.ipynb').read_text(encoding='utf-8'))
    notebook=copy.deepcopy(original)
    version=plan['version']
    context=f'''# VERSION CONTEXT — fixed graph/splits and fixed baseline configurations remain unchanged.
VERSION = {version!r}
VERSION_PLAN = {pprint.pformat(plan,sort_dicts=False,width=100)}
ARTIFACT_ROOT = Path({plan.get('artifact_root', 'results/gcn_w10')!r})
OUTPUT_ROOT = ARTIFACT_ROOT / VERSION
CACHE_ROOT = ARTIFACT_ROOT / "cache"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
CACHE_ROOT.mkdir(parents=True, exist_ok=True)
FIXED_TRAINING_SHA256 = {hashlib.sha256(''.join(original['cells'][18]['source']).encode()).hexdigest()!r}
from matplotlib_inline.backend_inline import set_matplotlib_formats
set_matplotlib_formats("jpeg", pil_kwargs={{"quality": 70}})
plt.rcParams["figure.dpi"] = 80
print("Experiment", VERSION, "|", VERSION_PLAN["hypothesis"])
'''
    source=''.join(original['cells'][16]['source'])
    start=source.index('@torch.no_grad()\ndef custom_impute')
    end=source.index('FEATURE_CACHE =')
    source=source[:start]+(HERE/'imputation.py').read_text(encoding='utf-8')+'\n\n'+source[end:]
    notebook['cells'][16]['source']=source.splitlines(keepends=True)
    search='# EDITABLE VALIDATION SEARCH — three fixed seeds; no Test access.\nOPTIMIZED_CONFIGS = search_candidates(VERSION_PLAN)\n'
    notebook['cells'][23]['source']=search.splitlines(keepends=True)
    notebook['cells'][29]['source']=[f'## 6. Results Report — {version}\n\nExecution pending; report is populated from saved Validation artifacts.\n']
    notebook['metadata']['w10']={'version':version,'hypothesis':plan['hypothesis'],'test_evaluated':False}
    if 'artifact_root' in plan:
        notebook['metadata']['w10']['artifact_root'] = plan['artifact_root']
    if plan.get('archive_checkpoints') is False:
        notebook['metadata']['w10']['archive_checkpoints'] = False
    notebook['metadata'].setdefault('kernelspec',{'display_name':'Python 3 (ipykernel)','language':'python','name':'python3'})
    notebook['metadata'].setdefault('colab',{})['name']=f'AILAB_w10_{version}.ipynb'
    notebook['cells'][0]['source']+=['\n',f'**Experiment {version}:** {plan["hypothesis"]}\n']
    out=[]
    for i,c in enumerate(notebook['cells']):
        out.append(c)
        if i==14: out.append(cell('code',context))
        if i==18: out.append(cell('code',(HERE/'experiment_core.py').read_text(encoding='utf-8')))
        if i==24: out.append(cell('code','export_validation_artifacts()\n'))
        if i==28:
            out.append(cell('code','''# Export already computed final results; no additional prediction or scoring.
final_df.to_csv(OUTPUT_ROOT / "final_test_results.csv", index=False)
final_summary.to_csv(OUTPUT_ROOT / "final_test_summary.csv", index=False)
wide.to_csv(OUTPUT_ROOT / "final_improvement.csv", index=True)
(OUTPUT_ROOT / "final_score.json").write_text(json.dumps({"average_improvement_pp": float(score),
    "mean_test_accuracy": float(mean_acc)}, indent=2), encoding="utf-8")
'''))
    notebook['cells']=out
    for idx in (10,12,14,18,20,21,24,26,28):
        fixed=original['cells'][idx]['source']
        assert any(c['source']==fixed for c in out),f'Fixed source changed: {idx}'
    target=HERE/f'AILAB_w10_{version}.ipynb'
    target.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    (ROOT/'plans').mkdir(exist_ok=True)
    (ROOT/'plans'/f'{version}.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Built',target.name,'cells',len(out),'bytes',target.stat().st_size)
    return target


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('plan');args=parser.parse_args()
    build(json.loads(Path(args.plan).read_text(encoding='utf-8')))
