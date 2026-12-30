"""Standalone scientific figures and a source-linked report for priority 4."""
import argparse
import re
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .weight_width_sweep import DEFAULT_OUTPUT, read_json
from .weight_width_sweep import ROOT, atomic_json
from .util import sha256_file
from . import width_native
from .models import MODEL_SPECS


def create_report(output):
    status=read_json(output/'status.json')
    verification=read_json(output/'verification.json')
    if status['status']!='complete' or verification['status']!='passed':
        raise ValueError('Only complete independently verified experiments may enter this report')
    df=pd.read_csv(output/'tables/physical_sizes.csv')
    scope=pd.read_csv(output/'tables/experiment_scope.csv')
    models=list(dict.fromkeys(scope.model.tolist()))
    model_names=', '.join(MODEL_SPECS[m].display_name for m in models)
    plot_panels=[]
    figures=output/'figures';figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none','savefig.dpi':200})
    policies=[('fp32','dynamic','FP32'),('int16','dynamic','INT16 per tensor'),
              ('int8','dynamic','INT8 per tensor'),('int8','channel','INT8 channel + FP32 1D')]
    for metric,population,label,name in [
        ('ratio','all_including_unpadded_tails','Packed footprint / source bytes','footprint'),
        ('fit_half','complete_blocks','Full blocks fitting within B/2 (%)','half_fit')]:
        for start in range(0,len(models),3):
            group=models[start:start+3]
            file_name=name if len(models)<=3 else f'{name}_{start//3+1:02d}'
            fig,axes=plt.subplots(len(group),4,figsize=(13,3*len(group)),sharex=True,sharey=True,layout='constrained',squeeze=False)
            for row,model in enumerate(group):
                for col,(rep,policy,title) in enumerate(policies):
                    ax=axes[row,col]
                    data=df[(df.model==model)&(df.representation==rep)&(df.policy==policy)&
                            (df.accounting=='packed')&(df.population==population)]
                    for codec,color,style in [('bdi','#174c70','-'),('fpc','#a64a1a','--')]:
                        d=data[data.codec==codec].sort_values('logical_bytes')
                        y=d.encoded_plus_scale_directory_bytes/d.source_bytes if metric=='ratio' else d.fit_half
                        ax.plot(d.logical_bytes,y,style,color=color,marker='o',markersize=3,label=codec.upper())
                    ax.set_xscale('log',base=2);ax.set_xticks([16,32,64,128,256,512],labels=['16','32','64','128','256','512'])
                    ax.grid(axis='y',alpha=.2);ax.set_title(MODEL_SPECS[model].display_name+' · '+title,fontsize=9)
                    if metric=='ratio':ax.axhline(1,color='#555555',linewidth=.7,linestyle=':')
                    else:ax.set_ylim(-2,102)
                    if row==len(group)-1:ax.set_xlabel('Logical block width B (bytes)')
                    if col==0:ax.set_ylabel(label)
            axes[0,0].legend(frameon=False,fontsize=8)
            fig.savefig(figures/(file_name+'.svg'));fig.savefig(figures/(file_name+'.png'));plt.close(fig)
            caption=('Actual packed weight-data bytes, including unpadded tails and saved float64 scales once per tensor/channel, divided by the source bytes of that same representation. The dotted line denotes no saving. External tensor/index directories are excluded.' if metric=='ratio' else
                     'Fraction of complete blocks fitting in half their logical width. Unpadded tails are excluded from this denominator. Wider blocks can change which small tensors contribute full blocks.')
            plot_panels.append((file_name,f"Figure {len(plot_panels)+1}. "+caption))
    best=[]
    packed=df[(df.accounting=='packed')&(df.population=='all_including_unpadded_tails')].copy()
    for (model,rep,policy,codec),g in packed.groupby(['model','representation','policy','codec'],sort=False):
        i=g.saved_with_scales_percent.idxmax();r=g.loc[i]
        best.append(dict(model=model,representation=rep,policy=policy,codec=codec,
                         best_measured_width=int(r.logical_bytes),saved_with_scales_percent=r.saved_with_scales_percent))
    best=pd.DataFrame(best);best.to_csv(output/'tables/best_measured_widths.csv',index=False)
    observations=[]
    for model in models:
        label=MODEL_SPECS[model].display_name
        selected=best[(best.model==model)&(best.representation=='int8')&(best.policy=='dynamic')].set_index('codec')
        observations.append(f"{label}: per-tensor INT8 BDI has its smallest measured packed footprint at {int(selected.loc['bdi','best_measured_width'])} bytes ({selected.loc['bdi','saved_with_scales_percent']:.2f}% saving including scales); FPC at {int(selected.loc['fpc','best_measured_width'])} bytes ({selected.loc['fpc','saved_with_scales_percent']:.2f}%).")
    observation_text=' '.join(observations)+' These comparisons hold the represented tensor bytes fixed across widths.'
    main=df[(df.accounting=='packed')&(df.population=='all_including_unpadded_tails')].copy()
    main=main[['model','representation','policy','logical_bytes','codec','source_bytes','encoded_bytes',
               'scale_directory_bytes','saved_with_scales_percent','p50','p95','p99','p100']]
    main['scale_directory_bytes']=main.scale_directory_bytes.astype('int64')
    def inline_svg(name):
        text=(figures/(name+'.svg')).read_text(encoding='utf-8')
        svg=text[text.index('<svg'):]
        # Matplotlib reuses axis/group IDs across files. Namespace both IDs and
        # fragment references when embedding multiple figures in one document.
        return re.sub(r'(?P<prefix>\bid="|url\(#|(?:xlink:)?href="#)(?P<id>[^"\s)]+)',
                      lambda m:m['prefix']+name+'_'+m['id'],svg)
    panels=''.join('<figure>'+ inline_svg(name)+'<figcaption>'+caption+'</figcaption></figure>' for name,caption in plot_panels)
    checkpoint_note=('The ConvNeXtV2 Nano checkpoint retains the unresolved 8.03% full-test FP32 baseline from the prior accuracy study. Its compression results characterize that saved checkpoint. This extension does not validate new models or quantization policies for accuracy.' if 'convnextv2_nano' in models else 'This extension does not establish additional accuracy claims.')
    notes=f'''# Priority 4: physical weight-width sweeps

Completed {status['configurations']} configurations: {status['new_completed_configurations']} new and {status['reused_prior_configurations']} references to completed prior experiments. Total block observations across widths/policies: {status['source_blocks']:,}.

Models: {model_names}. FP32/INT16/INT8 per-tensor dynamic representations and the existing composite INT8 channel policy, at 16/32/64/128/256/512 bytes. The channel policy preserves 1D weights in FP32. All final-name `weight` parameters are included; biases, buffers and differently named learned parameters are excluded.

{checkpoint_note}

The codec implementation and quantization policies are unchanged. Existing completed configurations were referenced without codec execution. New represented source populations were materialized once, then reused across widths. Every distinct source block was decoded in the packed, framed and fallback formats; byte-identical observation reuse was verified by an inverse map. Bounded chunks commit independently and survive restart.

The separate independent verification checked {verification['block_rows']:,} new block rows and performed {verification['independent_stream_decodes']:,} saved-stream decodes with the Python reference decoders. Source tensors were reconstructed from checkpoints and saved scales. See `verification.json` for exact counts.

## Best measured widths by scoped packed footprint

{observation_text}

```csv
{best.to_csv(index=False).strip()}
```

These are measured widths within this sweep, not architectural recommendations. Packed footprint includes tails and scale bytes; JSON indices, shape directories and a deployment container are external. Half-fit probabilities use complete blocks only. Compression is relative to each representation's raw bytes; integer/FP32 ratios are not an accuracy-controlled model comparison. No new forward accuracy, activation captures, native integer inference, latency or energy experiments were run. Priorities 1–3 remain outstanding.
'''
    (output/'findings.md').write_text(notes,encoding='utf-8')
    links='<a href="tables/physical_sizes.csv">All accounting populations</a> · <a href="tables/experiment_scope.csv">Experiment provenance</a> · <a href="verification.json">Verification</a> · <a href="README.md">Reproduction</a>'
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Physical weight compression across block widths</title><style>
:root{{color-scheme:light}}body{{max-width:1280px;margin:40px auto;padding:0 28px;color:#17232b;background:white;font:17px/1.6 Georgia,serif}}h1{{font-size:34px;line-height:1.2}}h2{{font-size:23px}}.eyebrow,figcaption,table,nav{{font-family:Arial,sans-serif}}.eyebrow{{font-size:12px;letter-spacing:.13em;color:#456;text-transform:uppercase}}figure{{margin:36px 0}}figure svg{{width:100%;height:auto}}figcaption{{font-size:13px;line-height:1.5;color:#456}}table{{border-collapse:collapse;font-size:12px;width:100%;font-variant-numeric:tabular-nums}}th,td{{padding:7px 9px;border-bottom:1px solid #d7dfe3;text-align:right}}th:first-child,td:first-child{{text-align:left}}th{{background:#edf2f5}}.scroll{{overflow:auto}}nav{{font-size:14px}}a{{color:#174c70}}@media print{{body{{margin:0}}figure, tr{{break-inside:avoid}}nav{{display:none}}}}
</style><main><p class="eyebrow">Validated experiment extension · Priority 4 · 19 October 2026</p>
<h1>Physical weight compression across six block widths</h1>
<p>{status['configurations']} complete configurations across {len(models)} models: <strong>{status['new_completed_configurations']} newly measured</strong> and <strong>{status['reused_prior_configurations']} reused from prior experiments</strong>. BDI and FPC are measured independently on actual emitted streams.</p><p>{escape(model_names)}.</p>
<nav>{links}</nav><h2>Scope and interpretation</h2><p>FP32, per-tensor INT16, per-tensor INT8 and the existing composite channel policy were measured at 16, 32, 64, 128, 256 and 512 bytes. The channel policy uses INT8 for multidimensional weights and FP32 for one-dimensional weights. The population selects parameters whose final name is <code>weight</code>.</p>
<p>These experiments extend physical compression coverage. Quantization policies and checkpoints are unchanged; this batch establishes no additional accuracy claim. {escape(checkpoint_note)}</p>
{panels}<h2>Best measured width for each population and codec</h2><p>{escape(observation_text)}</p><p>Selection minimizes packed data plus saved scales within the measured six widths. It does not model allocation, latency or deployment metadata.</p><div class="scroll">{best.to_html(index=False,border=0,float_format=lambda x:f'{x:.3f}')}</div>
<h2>Complete packed-byte accounting</h2><p>Every row includes all selected tensors and their unpadded tails. Quantiles describe block observations, including those tails. Other accounting formats and full-block-only distributions are available in the linked CSV.</p><div class="scroll">{main.to_html(index=False,border=0,float_format=lambda x:f'{x:.3f}')}</div>
<h2>Verification and reuse</h2><p>The saved experiment contains {status['source_blocks']:,} block observations across widths and policies. Independent checks covered {verification['block_rows']:,} new rows and {verification['independent_stream_decodes']:,} saved-stream decodes. Checkpoints and saved scales reconstruct every represented source. Prior completed configurations remain at their original paths with verified hashes.</p>
<p>Every distinct new block is decoded in all three formats by its producing encoder (initial Python or bulk backend); the independent Python decoder samples up to seven positions per partition and codec. Repeated source bytes retain every observation and storage cost. Existing main professor reports remain a snapshot of their earlier dataset.</p></main></html>'''
    (output/'report.html').write_text(html,encoding='utf-8')
    files=['models.py','quantization.py','accuracy_validation.py','layer_metadata.py',
           'codecs.py','validated_codecs.py','validated_experiments.py','width_native.py',
           'c_bridge/validated_widths.cpp','weight_width_sweep.py',
           'verify_weight_width_sweep.py','weight_width_report.py','tests/test_weight_width_sweep.py']
    atomic_json(output/'code_provenance.json',dict(
        files={f:sha256_file(ROOT/'compression_analysis'/f) for f in files},
        native_library_sha256=sha256_file(width_native.build_library()),
        plan_sha256=sha256_file(output/'plan.json'),
        tests_log_sha256=sha256_file(output/'tests.log') if (output/'tests.log').exists() else None,
        note='Current reproducible runner and reference code; saved partition metadata identifies producing codec source hashes where present. Prior experiment files remain referenced and unchanged.'))
    print(output/'report.html')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    create_report(parser.parse_args().output.resolve())
