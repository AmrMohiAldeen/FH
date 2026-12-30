"""Read-only inventory and evidence audit. No inference or compression is run."""
from pathlib import Path
import json
import pandas as pd
import duckdb

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
SRC = ROOT / 'Results/bdi_fpc'

def main():
    inventory = []
    for base in ('Results', 'Results2', 'Compression_Study_Professor_Package'):
        for p in (ROOT/base).rglob('*'):
            if p.is_file() and p.suffix in ('.json','.csv','.parquet','.html','.md'):
                inventory.append({'path': str(p.relative_to(ROOT)), 'bytes': p.stat().st_size})
    (OUT/'source_inventory.json').write_text(json.dumps(inventory, indent=2))
    for name in ('block_size_histograms','activation_block_size_histograms','bdi_fpc_difference_histograms','activation_bdi_fpc_difference_histograms'):
        d = pd.read_csv(SRC/f'{name}.csv', keep_default_na=False)
        print(name, d.shape, 'scopes:', d.scope.unique(), flush=True)
        if 'codec' in d:
            d=d[d.codec.isin(['bdi','fpc'])]
            print(d.groupby(['scope','data_category','representation','block_size','codec']).block_count.sum().to_string(), flush=True)
            print('sizes:',d.returned_bytes.min(),d.returned_bytes.max(), flush=True)
    for name in ('model_summary','activation_model_summary','layer_summary','activation_module_summary'):
        d=pd.read_csv(SRC/f'{name}.csv',keep_default_na=False)
        print(name,d.shape, 'models',list(d.model.unique()),flush=True)
        print('padding bytes:',d.padding_bytes.sum(),flush=True)
    con=duckdb.connect()
    for p in (ROOT/'Results2/phase1_smoke_v2/raw').glob('*.parquet'):
        print(p.name,con.execute(f"DESCRIBE SELECT * FROM read_parquet('{p.as_posix()}')").fetchall(),flush=True)
    print('audit complete',flush=True)

if __name__=='__main__': main()
