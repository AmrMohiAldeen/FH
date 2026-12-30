"""Preservation/source inventory and concrete final deliverable checks."""
import hashlib,json,platform,sys,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'professor_report';DATA=ROOT/'Results3/validated_20261014'
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def main():
    saved=json.loads((OUT/'validation.json').read_text());checks=[]
    for r in saved['source_files']:
        if r['path'].replace('\\','/').startswith(('Results/','Results2/')):
            assert digest(ROOT/r['path'])==r['sha256'];checks.append('Preserved original '+r['path'])
    csvs=json.loads((OUT/'versions/2026-10-14_before_experiments/csv_sha256.json').read_text(encoding='utf-8-sig'))
    for name,sha in csvs.items():assert digest(OUT/'tables'/name)==sha.lower();checks.append('Preserved CSV '+name)
    files=[]
    for folder in [ROOT/'compression_analysis',ROOT/'Data Compression/CIPHER_models/cifar10_models',ROOT/'professor_report']:
        for path in folder.glob('*.py'):files.append(dict(path=str(path.relative_to(ROOT)),sha256=digest(path)))
    for path in (ROOT/'Data Compression/CIPHER_models/checkpoint').glob('*.pt'):files.append(dict(path=str(path.relative_to(ROOT)),sha256=digest(path)))
    for name in ['test_batch','data_batch_1']:
        path=ROOT/'Data Compression/Datasets/Datasets/cifar10/cifar-10-batches-py'/name;files.append(dict(path=str(path.relative_to(ROOT)),sha256=digest(path)))
    checks.append('Final runner/model/dataset/checkpoint source inventory recorded')
    units=(DATA/'unit_tests.log').read_text();assert 'Ran 12 tests' in units and 'OK' in units
    pdf_review=json.loads((OUT/'qa/pdf_validation.json').read_text(encoding='utf-8-sig'))
    assert pdf_review['status']=='passed' and pdf_review['reviewed_pages']==60 and pdf_review['visual_review_completed']
    for r in pdf_review['documents']:assert digest(OUT/r['file'])==r['sha256']
    numeric=json.loads((DATA/'verification.json').read_text());assert numeric['status']=='passed' and numeric['source_blocks']==2082232
    replay=json.loads((DATA/'legacy_replay_validation.json').read_text());assert replay['status']=='passed'
    scales=json.loads((DATA/'scale_directory_validation.json').read_text())
    assert scales['status']=='passed' and scales['configurations']==58
    for item in scales['shards']:
        delta_path=DATA/'raw/quantization_metadata'/item['key']/'deltas.bin'
        assert delta_path.stat().st_size==item['delta_bytes'] and digest(delta_path)==item['deltas_sha256']
    with (OUT/'tables/experimental_population.csv').open(newline='') as f:population=list(csv.DictReader(f))
    reciprocal_sum=sum(1/b for b in (16,32,64,128,256,512))
    feasibility=dict(source='preserved original FP32 census, same 100 output captures per model',
        formula='FP32 bytes * (1 + 1/2 + 1/4) * sum(1/B); approximation ignores tensor-tail ceilings',
        complete_nine_model_weight_source_blocks=sum(int(r['weight_bytes']) for r in population)*1.75*reciprocal_sum,
        complete_nine_model_activation_source_blocks=sum(int(r['output_bytes']) for r in population)*1.75*reciprocal_sum,
        cpu_benchmark_64B_two_codec_roundtrips_source_blocks_per_second=2760.0408615529027,
        benchmark_scope='single warm benchmark, no source metrics or Parquet I/O; not a full-sweep ETA',
        decision='Prioritize complete representative weights and selected complete activation tensors. Full activation sweep would require billions of source blocks and is not completed.')
    (DATA/'feasibility.json').write_text(json.dumps(feasibility,indent=2))
    manifests=[json.loads(p.read_text()) for p in (DATA/'raw').glob('*/manifest.json')]
    assert sum(m.get('status')=='complete' for m in manifests)==58
    summary=dict(status='passed',preservation_checks=len(checks),checks=checks,python=sys.version,platform=platform.platform(),
        completed_shards=58,source_blocks=numeric['source_blocks'],numerical_accounting_checks=numeric['checks'],
        exact_source_legacy_replay_checks=replay['checks'],unit_tests=12,source_files=files,
        scale_directory_checks=scales['checks'],represented_sources_reconstructed=scales['represented_sources_verified'],
        scale_sidecars='Actual float64 bytes verified; index bytes recorded separately and excluded from scoped weight-data footprint',
        pdf_pages_visually_reviewed=60,pdf_documents=[dict(file=r['file'],pages=r['pages'],sha256=r['sha256']) for r in pdf_review['documents']],
        incomplete_preserved=[m.get('key') for m in manifests if m.get('status')!='complete'],
        codec_implementation='Explicit new packed-v3; legacy/smoke left unchanged',
        inference='Full FP32 baselines: 3x10000; paired policies: 3x7x1000; training-only activation calibration; repeated selected outputs: 100 inputs')
    (DATA/'reproducibility_inventory.json').write_text(json.dumps(summary,indent=2))
    (OUT/'qa/validated_delivery_checks.json').write_text(json.dumps(summary,indent=2))
    print('Verified preservation',len(checks),'checks; new numerical checks',numeric['checks'])
if __name__=='__main__':main()
