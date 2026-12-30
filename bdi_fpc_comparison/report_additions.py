"""Append evidence and decision sections using the parent report's helpers."""
extra_paths=[ROOT/'professor_report/tables/validated_matched_codecs.csv',ROOT/'professor_report/tables/validated_codec_modes.csv',ROOT/'Results3/full_accuracy_20261019/accuracy.csv',ROOT/'Results3/full_accuracy_20261019/accuracy_storage.csv',ROOT/'experiments_report_v2/tables/tail_compression/capacity_targets.csv']
sources.extend(extra_paths)
matched_all,modes_all,accuracy_all,accuracy_storage,capacity_all=[read(p) for p in extra_paths]
def scoped(r,width=64):
    return r['role']=='weights' and r['representation']=='int8' and r['policy']=='dynamic' and r['logical_bytes']==str(width)
matched=[r for r in matched_all if scoped(r)]
matched.sort(key=lambda r:list(names).index(r['model']))
for r in matched:
    r['label']=names[r['model']]
    assert abs(sum(float(r[k]) for k in ('bdi_win_percent','fpc_win_percent','tie_percent'))-100)<1e-8
    ref={c:next(x for x in physical if x['key']==r['key'] and x['codec']==c and x['accounting']=='packed' and x['population']=='complete_blocks') for c in ('bdi','fpc')}
    delta=int(r['n'])*(float(r['bdi_win_percent'])/100*float(r['bdi_mean_advantage'])-float(r['fpc_win_percent'])/100*float(r['fpc_mean_advantage']))
    assert abs(delta-(int(ref['fpc']['encoded_bytes'])-int(ref['bdi']['encoded_bytes'])))<1e-5
modes=[r for r in modes_all if scoped(r)]
mode_shares={}
for m in (r['model'] for r in matched):
    mode_shares[m]={}
    for c in ('bdi','fpc'):
        rs=[r for r in modes if r['model']==m and r['codec']==c]
        ref=next(r for r in physical if r['model']==m and r['representation']=='int8' and r['policy']=='dynamic' and r['logical_bytes']=='64' and r['codec']==c and r['accounting']=='packed' and r['population']=='complete_blocks')
        n=sum(int(r['n']) for r in rs)
        assert n==int(ref['n'])
        assert sum(int(r['encoded_bytes']) for r in rs)==int(ref['encoded_bytes'])
        shares={}
        for r in rs:
            key='base_delta' if r['mode'].startswith('base') else r['mode']
            shares[key]=shares.get(key,0)+100*int(r['n'])/n
        mode_shares[m][c]=shares
def footprint(m,c,rep='int8',policy='dynamic',width=None):
    r=[x for x in physical if x['model']==m and x['representation']==rep and x['policy']==policy and x['codec']==c and x['population']=='all_including_unpadded_tails' and x['accounting']=='packed' and (width is None or x['logical_bytes']==str(width))]
    assert r
    return min(r,key=lambda x:float(x['encoded_plus_scale_directory_bytes']) if x['encoded_plus_scale_directory_bytes'] else int(x['encoded_bytes']))
def saving(r):return float(r['saved_with_scales_percent']) if r['saved_with_scales_percent'] else float(r['saved_percent'])
rep_keys=['fp32_dynamic','int16_dynamic','int8_dynamic','int8_channel']
representation=[];accuracy_points=[]
for m,label in names.items():
    d={'model':m,'label':label}
    for c in ('bdi','fpc'):
        d[c]={}
        for k in rep_keys:
            rep,policy=k.split('_');r=footprint(m,c,rep,policy)
            saved=saving(r)
            target=next(x for x in best if x['model']==m and x['codec']==c and x['representation']==rep and x['policy']==policy)
            assert abs(saved-float(target['saved_with_scales_percent']))<1e-9
            d[c][k]={'saving':saved,'width':int(r['logical_bytes'])}
    representation.append(d)
    options=[footprint(m,c) for c in ('bdi','fpc')]
    selected=max(options,key=saving)
    acc=next(x for x in accuracy_all if x['model']==m and x['policy']=='dynamic_w8')
    join=next(x for x in accuracy_storage if x['model']==m and x['forward_policy']=='dynamic_w8' and x['codec']==selected['codec'])
    assert int(acc['n'])==10000 and abs(float(join['accuracy_percent'])-float(acc['accuracy_percent']))<1e-9
    assert abs(float(join['weight_saving_vs_represented_bytes_percent'])-saving(selected))<1e-9
    accuracy_points.append({'model':m,'label':label,'accuracy':float(acc['accuracy_percent']),'saving':saving(selected),'codec':selected['codec']})
decision_data={'matched':matched,'mode_shares':mode_shares,'representation':representation,'rep_keys':rep_keys,'accuracy':accuracy_points}
(OUT/'decision_data.json').write_text(json.dumps(decision_data,indent=2),encoding='utf-8')
subprocess.run([r'C:/Users/Pc/AppData/Local/Programs/Python/Python312/python.exe',str(OUT/'build_decision_figures.py')],env=plot_env,check=True)
def decision_figure(stem):
    path=OUT/'decision_figures'/(stem+'.png')
    with PILImage.open(path) as im:height=495*im.height/im.width
    story.append(Image(str(path),width=495,height=height));story.append(Spacer(1,6))
    md.append('!['+stem+'](decision_figures/'+stem+'.png)')

page('Same blocks: frequency and impact')
para('Additional evidence and decisions | Builds on the layer results (pages 5-11) and capacity CDFs (pages 12-14)','NoteC')
para('The CDFs compare size distributions. We now compare the <b>same source blocks</b>, explain the selected codec modes, change the input representation, check accuracy, translate CDFs into slot requirements, and finish with recommendations. All earlier sections remain intact.')
decision_figure('matched')
para('<b>How to read:</b> the left chart asks how often a codec is smaller on the identical block; the right asks how many bytes it saves over its rival on those winning blocks. A win count gives every block one vote; total storage also depends on the size of each advantage.','NoteC')
table(['64 B model','Blocks','BDI wins','FPC wins','Ties','BDI gain / win','FPC gain / win'],[[r['label'],f"{int(r['n']):,}",f"{float(r['bdi_win_percent']):.2f}%",f"{float(r['fpc_win_percent']):.2f}%",f"{float(r['tie_percent']):.2f}%",f"{float(r['bdi_mean_advantage']):.2f} B" if float(r['bdi_win_percent']) else 'No wins',f"{float(r['fpc_mean_advantage']):.2f} B" if float(r['fpc_win_percent']) else 'No wins'] for r in matched],[109,62,62,62,59,71,70],True)
para('<b>Why BDI can win more blocks while FPC saves more space:</b> in GoogLeNet, BDI wins 41.45% of blocks by 1 byte on average, while FPC wins 38.49% by 23.85 bytes. In Inception, BDI wins 57.31% by about 1 byte, while FPC wins 27.35% by 25.62 bytes. FPC\'s larger advantages outweigh BDI\'s more frequent small wins. This resolves the apparent conflict between block win counts and the storage tables.')
para('Packed complete 64-byte INT8 per-tensor blocks only. Existing matched physical results cover these five models; no paired results are invented for the other four. The signed byte advantages reconcile to model encoded-byte totals. These counts are different from the layer-win counts on page 5. [5]','NoteC')

page('Why the codecs win')
para('Selected block modes explain the matched results | Same five models, representation and 64-byte population','NoteC')
decision_figure('modes')
para('<b>Interpretation:</b> BDI encodes all-zero blocks very compactly, giving frequent small wins. FPC pattern-compresses a larger fraction of GoogLeNet and Inception blocks, including many that BDI leaves RAW. CCT, ConvNeXt and MobileNetV4 instead select RAW for almost all blocks; their small repeated-value populations explain their limited BDI advantage.','BodyC')
head('Inside FPC compressed blocks')
pattern_labels=['Zero words represented by runs','Signed 4-bit values','Signed 8-bit values','Signed 16-bit values','Zero low halfword','Two signed-byte halfwords','Repeated byte','Literal 32-bit word']
pattern_rows=[]
for i,label in enumerate(pattern_labels):
    row=[f'{i:03b}: '+label]
    for m in ('googlenet','inception_v3'):
        rs=[r for r in modes if r['model']==m and r['codec']=='fpc' and r['mode']=='fpc']
        total=sum(sum(int(float(r[f'pattern_{j:03b}_count'])) for j in range(8)) for r in rs)
        assert total==sum(int(r['n'])*16 for r in rs)
        value=sum(int(float(r[f'pattern_{i:03b}_count'])) for r in rs)
        row.append(f'{100*value/total:.2f}%')
    pattern_rows.append(row)
table(['Pattern / represented word kind','GoogLeNet','Inception v3'],pattern_rows,[285,105,105],True,chart='fpc_patterns')
para('<b>Keep the denominators separate:</b> both upper panels count blocks, so their RAW fractions are comparable. This lower table counts original 32-bit words <b>only inside selected FPC compressed blocks</b>. Zero-run counts represent the words covered, not the number of run tokens. Literal words can occur inside an otherwise compressed block. Do not compare a word-pattern percentage with a BDI block-mode percentage. [6]','NoteC')

page('Does representation change the winner?')
para('All nine models | All selected weight bytes, unpadded tails and scales | Each codec optimized over measured widths 16-512 B','NoteC')
decision_figure('representations')
para('<b>Read each cell:</b> the percentage is byte saving relative to that cell\'s represented source weights; the width below it is the codec\'s best measured block width. Positive values mean compression; negative values mean expansion. Both panels share the same color scale. [1,2]')
para('<b>Fair comparisons:</b> compare BDI and FPC for the same model and representation. FP32, INT16 and INT8 have different source sizes. The INT8 channel policy also preserves 1D weights in FP32, so it changes the represented byte population as well as the scales; it is not a pure scaling-only experiment.')
para('<b>Separate quantization from compression:</b> changing FP32 weights to INT8 reduces represented bytes before either codec runs. The percentages here measure only the additional codec-plus-scale effect. A large overall reduction relative to FP32 must not be attributed entirely to BDI or FPC.')
examples=[]
for m in ('googlenet','inception_v3'):
    fp=footprint(m,'fpc','fp32');q=footprint(m,'fpc')
    examples.append([names[m],f"{int(fp['source_bytes'])/1048576:.2f}",f"{int(q['source_bytes'])/1048576:.2f}",f"{float(q['encoded_plus_scale_directory_bytes'])/1048576:.2f}",f"{100*(1-float(q['encoded_plus_scale_directory_bytes'])/int(fp['source_bytes'])):.2f}%"])
table(['FPC / tensor INT8','FP32 source MiB','INT8 source MiB','Stored INT8 MiB','Reduction vs FP32'],examples,[139,89,89,89,89],True)
para('The last column combines representation change and codec saving; it is not the codec-only percentage shown in the heatmap. All values remain scoped to selected weight tensors, not the complete executable model. Accuracy is checked next.','NoteC')

page('Accuracy and checkpoint context')
para('Full CIFAR-10 test set | 10,000 images per cell | All 11 recorded policies, 99 evaluations','NoteC')
acc_rows=[]
for m,label in names.items():
    a={r['policy']:r for r in accuracy_all if r['model']==m}
    assert all(int(a[k]['n'])==10000 for k in ('fp32','dynamic_w16','dynamic_w8','channel_w8'))
    acc_rows.append([label,f"{float(a['fp32']['accuracy_percent']):.2f}",f"{float(a['dynamic_w16']['accuracy_percent']):.2f}",f"{float(a['dynamic_w8']['accuracy_percent']):.2f}",f"{float(a['dynamic_w8']['accuracy_drop_pp']):+.2f}",f"{float(a['channel_w8']['accuracy_percent']):.2f}",f"{float(a['channel_w8']['accuracy_drop_pp']):+.2f}"])
table(['Model','FP32 %','W16 tensor %','W8 tensor %','W8 drop pp','W8 channel %','Channel drop pp'],acc_rows,[119,54,65,65,64,65,63],True,chart='accuracy_matrix')
para('<b>Read the matrix:</b> rows are models; columns are forward policies. Every cell prints top-1 test accuracy (%). Darker blue means higher absolute accuracy, using the same 0-100% scale for every model. Small changes are easier to compare in the change matrix on the next page.')
head('Policy key')
para('<b>FP32</b> is the unquantized baseline. <b>W16 / W8</b> quantize selected weights per tensor to 16 / 8 bits. <b>WA16 / WA8</b> also quantize supported module-output activations. <b>C-W8 / C-WA8</b> use per-channel scaling for multidimensional weights and preserve all 1D weights in FP32.')
para('<b>T-keep1D</b> uses per-tensor scaling while preserving all 1D weights. <b>C-all</b> uses per-channel scaling for multidimensional weights while also quantizing 1D weights. W and WA distinguish weight-only from weight-plus-activation forwards. These ablations separate the effect of scaling from the treatment of 1D weights; they are not normalization-only experiments.')
para('The full matrix includes policies without corresponding physical compression populations. In particular, storage measurements are unavailable for the four keep1D / C-all ablations; no codec footprint is inferred for them. The accuracy/storage plot on the next page remains matched to the original tensor W8 policy. [7]','NoteC')
page('Accuracy changes and storage')
para("Same measurements, a different scale | Changes relative to each model's own FP32 baseline",'NoteC')
readability_figure('accuracy_changes')
para('<b>Drop = FP32 accuracy minus policy accuracy</b>, in percentage points (pp). Red means a measured accuracy loss; blue means a measured gain; pale cells mean little change. The fixed scale is -0.50 to +0.50 pp, and exact values are printed. A negative drop is not proof of improved generalization. BDI and FPC reconstruct the same represented bytes and do not have separate accuracy values. [7]','NoteC')
decision_figure('accuracy')
para('<b>What is supported:</b> GoogLeNet, Inception, ResNet18 and VGG16 BN have FP32 baselines above 92% and small measured weight-only INT8 changes. CCT, ConvNeXt, DenseNet121 and both MobileNets have baseline accuracy near the 10-class chance level; their compression describes those saved checkpoints but does not establish a useful accuracy/storage tradeoff.')
para('The plot uses each model\'s best packed INT8 tensor codec/width footprint including tails and scales, joined to the matching weight-only accuracy policy. Quantized forwards use floating-point operators after rounding, clamping and dequantization. Channel W8 preserves all 1D weights. The data also contain weight-and-activation policies, which are not substituted for this weight-only comparison. [7]','NoteC')

page('From CDFs to slot requirements')
para('All nine models | INT8 per-tensor dynamic | Complete 64-byte blocks | Packed physical streams','NoteC')
para('Pages 12-14 show how coverage changes with capacity. Here each target is inverted: <b>what is the minimum integer slot capacity covering at least 90%, 95%, 99% or 100% of blocks?</b> Actual coverage can exceed the target because many blocks have the same size. [8]')
cap_rows=[]
for m,label in names.items():
    for c in ('bdi','fpc'):
        rs=[r for r in capacity_all if scoped(r) and r['model']==m and r['codec']==c and r['accounting']=='packed' and r['population']=='complete_blocks']
        ref=next(r for r in physical if r['model']==m and r['representation']=='int8' and r['policy']=='dynamic' and r['logical_bytes']=='64' and r['codec']==c and r['accounting']=='packed' and r['population']=='complete_blocks')
        values=[]
        for t in (90,95,99,100):
            q=next(r for r in rs if float(r['target_percent'])==t)
            assert int(q['n'])==int(ref['n']) and float(q['actual_coverage_percent'])>=t
            values.append(q['capacity_bytes_per_slot'])
        cap_rows.append([label,c.upper(),*values,f"{float(ref['fit_half']):.2f}%",f"{100-float(ref['fit_half']):.2f}%"])
assert all(row[i]=='65' for row in cap_rows for i in (2,3,4,5))
head('All high-coverage targets require 65 bytes')
para('<b>For every model and both codecs:</b> C90 = C95 = C99 = C100 = <b>65 bytes</b> for complete 64-byte packed blocks. One repeated result replaces 72 identical table cells. The more useful distinction is coverage in a smaller 32-byte slot, shown below.')
readability_figure('half_slot')
para('<b>Read the bars:</b> longer is better; printed labels give exact coverage. Overflow is 100% minus the printed fit percentage. For example, GoogLeNet FPC fits 62.16%, so 37.84% overflows. [8]','NoteC')
md.append('| Model | Codec | C90 B | C95 B | C99 B | C100 B | Fits C=32 | Overflows C=32 |\n|---|---|---|---|---|---|---|---|\n'+'\n'.join('| '+' | '.join(row)+' |' for row in cap_rows))
para('<b>Key result:</b> every row needs a 65-byte slot for these high coverage targets. Even a model with strong average saving can have enough RAW-sized blocks to prevent a smaller 90%-coverage slot. Half-size slots therefore require explicit overflow handling, particularly for BDI.')
para('<b>Worked example:</b> at B = 256 and C = 128, GoogLeNet overflows on 66.29% of BDI blocks versus 38.00% of FPC blocks (page 12). This is a block-frequency question. A design must also charge the bytes stored for overflow blocks, slots, indices and alignment. The existing capacity-target data offer hypothetical full-stream and excess-only overflow totals, excluding directory/allocator costs; they are storage models, not implemented hardware measurements.','NoteC')
para('Do not interpret 65-byte high-coverage slots as a recommendation to compress every model into fixed slots: 65 is larger than the original 64 bytes. The model-specific variable-stream storage decisions follow after accounting for tails and metadata. [8]','NoteC')

page('Physical bytes and the raw baseline')
para('Supporting accounting comparison | INT8 per-tensor dynamic | Best packed codec/width by stored bytes','NoteC')
para('The accounting table decomposes the most compact measured codec option for each model. <b>Total stored = encoded complete blocks + encoded unpadded tails + scales.</b> Raw + scales stores the same represented source bytes and scale directory without per-block codec streams. External directories, allocator alignment, biases, buffers and runtime state are excluded from both. [1]')
storage_rows=[];storage_choice={}
for m,label in names.items():
    r=max([footprint(m,c) for c in ('bdi','fpc')],key=saving);storage_choice[m]=r
    w=r['logical_bytes'];c=r['codec']
    parts=[x for x in physical if x['key']==r['key'] and x['codec']==c and x['accounting']=='packed' and x['population'] in ('complete_blocks','unpadded_tails')]
    complete=sum(int(x['encoded_bytes']) for x in parts if x['population']=='complete_blocks');tail=sum(int(x['encoded_bytes']) for x in parts if x['population']=='unpadded_tails');scale=float(r['scale_directory_bytes'] or 0)
    total=float(r['encoded_plus_scale_directory_bytes']);raw=int(r['source_bytes'])+scale
    assert complete+tail+scale==total
    storage_rows.append([label,c.upper()+'/'+w,f'{complete/1048576:.3f}',f'{tail/1024:.2f}',f'{scale/1024:.2f}',f'{total/1048576:.3f}',f'{raw/1048576:.3f}', 'Raw' if raw<total else 'Codec'])
table(['Model','Codec/B','Full MiB','Tail KiB','Scale KiB','Total MiB','Raw + scales MiB','Smaller'],storage_rows,[113,58,55,50,50,57,63,49],True)
para('MiB = 1,048,576 bytes; KiB = 1,024 bytes. Winners use exact totals, so a displayed tie after rounding can still have a smaller option. The earlier saving percentages use represented source bytes as denominator and include scales in the encoded total. This table additionally compares codec storage directly with raw + the same required scales.')
head('Physical format can change a small gain')
fmt_rows=[]
for m in ('googlenet','inception_v3','resnet18','vgg16_bn'):
    for c in ('bdi','fpc'):
        r={fmt:next(x for x in physical if x['model']==m and x['representation']=='int8' and x['policy']=='dynamic' and x['logical_bytes']=='64' and x['codec']==c and x['population']=='all_including_unpadded_tails' and x['accounting']==fmt) for fmt in ('packed','framed','fallback')}
        fmt_rows.append([names[m],c.upper(),*[f"{float(r[fmt]['saved_with_scales_percent']):.2f}%" for fmt in ('packed','framed','fallback')]])
table(['64 B whole tensor','Codec','Packed saving','Framed saving','Fallback saving'],fmt_rows,[160,60,92,92,91],True,chart='format_costs')
para('Framing has a source-length/header cost; fallback has its own flag. Neither is free. A fallback flag does not guarantee total bytes at or below raw source size. The all-tensor totals include short tensors and unpadded tails; complete-block worst cases are B+1 packed/fallback and B+7 framed. [1,8]','NoteC')

page('Choose for the objective')
para('Recommendations refer to the recorded INT8 per-tensor weight populations; changing representation requires revisiting page 17.','NoteC')
recommend=[]
for m,label in names.items():
    s=storage_choice[m];raw=int(s['source_bytes'])+float(s['scale_directory_bytes'] or 0);stored=float(s['encoded_plus_scale_directory_bytes'])
    options=[r for r in physical if r['model']==m and r['representation']=='int8' and r['policy']=='dynamic' and r['population']=='complete_blocks' and r['accounting']=='packed' and int(r['logical_bytes']) in (64,128,256,512)]
    capacity_best=max(options,key=lambda r:(float(r['fit_half']),-int(r['logical_bytes']),r['codec']=='bdi'))
    accuracy=next(r for r in accuracy_all if r['model']==m and r['policy']=='fp32')
    recommend.append([label,f"{s['codec'].upper()} / {s['logical_bytes']} B\n{saving(s):.2f}% saving",'Raw' if raw<stored else 'Codec',f"{capacity_best['codec'].upper()} / {capacity_best['logical_bytes']} B\n{float(capacity_best['fit_half']):.2f}% fit",'Near chance' if float(accuracy['accuracy_percent'])<20 else 'Above 92% baseline'])
table(['Model','Smallest codec stream','Raw or codec?','Best half-slot fit','Accuracy context'],recommend,[109,112,65,113,96],True)
para('<b>Total storage column:</b> each codec is optimized over measured widths 16-512 B, including all selected tensor bytes, tails and scales. The raw decision compares exact bytes against raw + the same scales, rather than blindly selecting the better codec. Very small gains can be outweighed by excluded deployment costs.')
para('<b>Half-slot column:</b> maximizes complete-block coverage at C = B/2 over the report\'s four widths 64/128/256/512 B. This is the best measured half-size-slot fraction, not the smallest whole-model stream. Width changes can change the complete-block population. Tied coverage is resolved by smaller B, then BDI; such tie-breaking is not evidence of an intrinsic codec advantage.')
head('Putting the evidence together')
para('<b>GoogLeNet and Inception:</b> FPC is the stronger general storage choice here. BDI still wins many zero blocks and extremely small capacities. Its win count should not override FPC\'s larger average byte advantages or superior half-slot coverage. Their strong baselines and small W8 accuracy changes support discussing useful storage/accuracy tradeoffs for these checkpoints.')
para('<b>ResNet18 and VGG16 BN:</b> FPC wins storage, although the gains are much smaller. Use the format-cost matrix and raw baseline accounting before deciding whether extra framing or indexing is worthwhile. Detailed physical layer and matched-block summaries are unavailable in the existing report inputs for these models.')
para('<b>The other five models:</b> treat codec comparisons as descriptions of saved checkpoint bytes. Their near-chance accuracy and small codec gains do not support a useful deployment recommendation. Improving or validating those baselines is a separate experiment, not a conclusion that either codec fixes.')
head('Additional sources and validation')
para('[5] professor_report/tables/validated_matched_codecs.csv. [6] validated_codec_modes.csv in the same folder. [7] Results3/full_accuracy_20261019/{accuracy.csv, accuracy_storage.csv}. [8] experiments_report_v2/tables/tail_compression/capacity_targets.csv. The added figures and their derived inputs are in decision_figures/ and decision_data.json. All earlier findings and CDFs remain present; numeric matrices and coverage bars replace selected tables. Exact replaced tables remain in the Markdown companion, and chart values are in readability_figures/chart_data.json. No new inference, training or codec experiments were run.','NoteC')
new_checks={'matched_populations_reconciled':len(matched),'mode_populations_reconciled':len(mode_shares)*2,'representation_cells_checked':len(representation)*8,'accuracy_storage_joins_checked':len(accuracy_points),'capacity_target_rows_checked':len(cap_rows)*4,'storage_decompositions_checked':len(storage_rows),'additional_figures':4}
