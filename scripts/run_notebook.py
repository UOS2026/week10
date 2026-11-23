"""Execute requested versions remotely; Test is excluded unless --final is explicit."""
import argparse
import csv
import hashlib
import datetime
import json
import os
from pathlib import Path
import sys
import time
import traceback
import zipfile

import nbformat
from nbclient import NotebookClient


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(map(str, headers)) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def report(notebook, folder, final):
    selected = list(csv.DictReader((folder / 'selected_summary.csv').open()))
    configs = json.loads((folder / 'selected_configs.json').read_text())
    events = list(csv.DictReader((folder / 'fit_events.csv').open()))
    version = notebook.metadata['w10']['version']
    text = f'''## 6. Results Report — {version}

### 0. 실험 범위

이 버전은 고정 Cora LCC, 분할, structural missingness 및 seed 42/43/44에서
관측 특징과 그래프만 사용하는 imputation을 비교했다. GCN 연산·ReLU·64차원과
Zero/Mean Baseline 설정은 원본 그대로이다. 후보별 세 seed의 평균 Validation
Accuracy를 최대화했고, 동률에는 평균 Validation loss를 사용했다.

### 1. 이번 버전의 가설

{notebook.metadata['w10']['hypothesis']}

### 2. Validation으로 선택한 설정

'''
    rows = []
    for row in selected:
        rate = float(row['Missing rate'])
        config = configs[str(rate)]
        rows.append([f'{rate:.1%}', row['Experiment'],
                     f"{float(row['Validation mean (%)']):.3f} ± {float(row['Validation SD (%)']):.3f}",
                     config.get('imputer', 'fp'), config.get('steps', 20), config['num_layers'],
                     config.get('optimizer_variant', config['optimizer']), config['lr'],
                     config['dropout'], config['weight_decay']])
    text += table(['결측률','선택 실험','Validation Accuracy (%)','Imputer','Steps','Layers',
                   'Optimizer','LR','Dropout','WD'],rows)
    text += f"\n\n평균 선택 Validation Accuracy는 **{sum(float(r['Validation mean (%)']) for r in selected)/4:.3f}%**이다. "
    text += ('표준편차는 세 seed 간 표본 SD이며 신뢰구간이 아니다. 같은 Validation을 반복해서 선택했으므로 선택 편향이 남는다.\n\n')
    trials = list(csv.DictReader((folder / 'experiment_summary.csv').open()))
    comparison = []
    for picked in selected:
        rate = float(picked['Missing rate'])
        available = [row for row in trials if float(row['Missing rate']) == rate]
        reference = next((row for row in available if row['Experiment'] == 'previous_selected'), None)
        alternatives = [row for row in available if row is not reference]
        if reference is None or not alternatives:
            continue
        best = max(alternatives, key=lambda row: (float(row['Validation mean (%)']),
                                                 -float(row['Validation loss mean'])))
        previous_score = float(reference['Validation mean (%)'])
        difference = float(picked['Validation mean (%)']) - previous_score
        comparison.append([f'{rate:.1%}', f'{previous_score:.3f}', best['Experiment'],
                           f"{float(best['Validation mean (%)']):.3f}", f'{difference:+.3f}'])
    if comparison:
        text += table(['결측률', '직전 선택 (%)', '최고 신규 후보', '후보 정확도 (%)', '선택 정확도 변화 (%p)'],
                      comparison) + '\n\n'
    text += ('### 3. 구현과 정보 경계\n\n'
             'Feature Propagation은 그래프 확산 후 관측 행을 원래 값으로 복구한다. '
             '정규화 변형은 같은 그래프에서 전파한 관측 질량으로 나누어 희박한 관측의 감쇠를 보정한다. '
             '모든 전처리와 imputation은 숨긴 원본 특징과 label을 읽지 않는다. '
             '분류 loss는 Train label만 사용한다. 고정된 입력·그래프·분할·설정·학습 구현이 '
             '같은 fit만 검증 가능한 cache로 재사용했다. 최종 평가를 위한 36개 checkpoint는 '
             '이 버전의 결과 폴더에 별도로 보관했다.\n\n')
    new = sum(r['cached'] == 'False' for r in events)
    text += f'이번 실행의 fit 호출 {len(events)}개 중 새 학습 {new}개, 검증된 재사용 {len(events)-new}개이다. '
    text += ('전체 후보와 seed별 결과는 `experiment_fold_results.csv`, 선택 설정은 '
             '`selected_configs.json`, 학습 곡선은 `learning_history.csv`에 저장했다.\n\n')
    text += '### 4. 최종 Test\n\n'
    if final:
        gains = list(csv.DictReader((folder / 'final_improvement.csv').open()))
        rows = [[f"{float(r['Missing rate']):.1%}",f"{float(r['Your Imputation']):.3f}",
                 f"{float(r['Best baseline']):.3f}",f"{float(r['Improvement (pp)']):+.3f}"] for r in gains]
        text += table(['결측률','Your Test Accuracy (%)','Best baseline (%)','개선폭 (%p)'],rows)
        score=sum(float(r['Improvement (pp)']) for r in gains)/4
        text+=f'\n\n**평균 Test Accuracy 개선폭: {score:+.3f}%p.** 설정을 고정한 뒤 원본 FINAL TEST EVALUATION 셀을 한 번 실행했다.\n'
    else:
        text += '이 노트북에는 Validation 실행 결과만 포함되어 있다.\n'
    text += ('\n### 5. 해석의 한계\n\n관측 수가 극히 적으면 feature 의미를 복원할 정보가 부족할 수 있다. '
             '분류 정확도의 개선이 실제 숨긴 특징 복원 오차의 개선을 증명하지는 않는다. '
             '후보 간 학습 길이와 규제가 다르므로 점수 차이 전부를 imputation 한 요소의 효과로 해석하지 않는다. '
             '실험은 Test를 보지 않고 다음 버전의 가설을 정하는 데 사용했다.\n\n'
             '### References\n\n'
             '- Rossi et al., [Feature Propagation](https://arxiv.org/abs/2111.12128), 2022.\n'
             '- Kipf and Welling, [GCN](https://arxiv.org/abs/1609.02907), ICLR 2017.\n')
    (folder / 'results_report.md').write_text(text, encoding='utf-8')
    cell = next(c for c in notebook.cells if c.cell_type == 'markdown' and c.source.startswith('## 6. Results Report'))
    cell.source = text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('notebook')
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    source = Path(args.notebook).resolve()
    os.chdir(source.parent)
    notebook = nbformat.read(source, as_version=4)
    version = notebook.metadata['w10']['version']
    artifact_root = notebook.metadata['w10'].get('artifact_root', 'results/gcn_w10')
    if artifact_root != 'results/gcn_w10' and args.final:
        parser.error('Extended experiments are Validation only.')
    folder = Path(artifact_root) / version
    folder.mkdir(parents=True, exist_ok=True)
    state_path = folder / 'runner_status.json'
    started = time.time()
    client = NotebookClient(notebook, timeout=7200, kernel_name='python3',
                            resources={'metadata': {'path': str(source.parent)}},
                            allow_errors=False, record_timing=True)
    def status(phase, **kwargs):
        state_path.write_text(json.dumps({'version':version, 'phase':phase, 'pid':os.getpid(),
                             'elapsed_seconds':round(time.time()-started,2), **kwargs}, indent=2), encoding='utf-8')
    try:
        status('starting', final=args.final)
        with client.setup_kernel():
            for index, cell in enumerate(notebook.cells):
                if cell.cell_type != 'code':
                    continue
                is_test = cell.source.startswith('# FINAL TEST EVALUATION')
                if is_test and not args.final:
                    break
                status('running', cell=index, final=args.final)
                print(f'[{version}] cell {index} started', flush=True)
                client.execute_cell(cell, index)
                nbformat.write(notebook, source)
                print(f'[{version}] cell {index} complete', flush=True)
        report(notebook, folder, args.final)
        nbformat.write(notebook, source)
        # Persist a compact bundle of the 36 required selected checkpoints and results.
        archive = folder.parent / f'{version}_artifacts.zip'
        archive_checkpoints = notebook.metadata['w10'].get('archive_checkpoints', True)
        if not archive_checkpoints:
            checkpoints = sorted(folder.glob('*.pt'))
            assert len(checkpoints) == 36
            manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoints}
            (folder / 'server_checkpoints.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as bundle:
            bundle.write(source, arcname=source.name)
            for path in folder.rglob('*'):
                if (path.is_file() and path.name not in ('runner_status.json', 'progress.json')
                        and (archive_checkpoints or path.suffix != '.pt')):
                    bundle.write(path, arcname=str(path.relative_to(folder.parent)))
        status('complete', final=args.final, archive=str(archive), notebook=str(source))
        print(f'[{version}] COMPLETE in {time.time()-started:.1f}s',flush=True)
    except Exception as exc:
        nbformat.write(notebook,source)
        status('error',error=str(exc),traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
