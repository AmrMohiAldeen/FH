"""Render tail figures/new report pages and check PDF text for visual review.

Uses the bundled PDF runtime, independently of the analysis Python environment.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
from PIL import Image, ImageDraw
from pypdf import PdfReader

OUT=Path(__file__).resolve().parent
QA=OUT/'qa'
POPPLER=Path(r'C:/Users/Pc/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe')

def contacts(images,prefix,tall=False):
    height=1710 if tall else 960
    for start in range(0,len(images),6):
        canvas=Image.new('RGB',(1800,height),'#dce2e7');draw=ImageDraw.Draw(canvas)
        for i,path in enumerate(images[start:start+6]):
            image=Image.open(path).convert('RGB');image.thumbnail((580,820 if tall else 430))
            x=(i%3)*600+(600-image.width)//2;y=(i//3)*(height//2)+28
            canvas.paste(image,(x,y));draw.text((x,y-20),path.stem,fill='#172c3d')
        canvas.save(QA/f'{prefix}-{start//6+1:02}.png')

def render_figures():
    folder=QA/'tail_figure_pages';folder.mkdir(exist_ok=True)
    path=OUT/'tail_compression_figures.pdf';reader=PdfReader(path)
    index=json.loads((QA/'tail_figure_index.json').read_text())
    assert len(reader.pages)==len(index)==39
    for page in reader.pages:
        text=page.extract_text() or ''
        assert len(text)>80 and '\ufffd' not in text
    subprocess.run([str(POPPLER),'-r','95','-png',str(path),str(folder/'figure')],check=True)
    images=sorted(folder.glob('figure-*.png'));assert len(images)==39
    contacts(images,'tail-figures-contact')
    return dict(pages=len(reader.pages),rendered=len(images))

def render_report():
    source=(OUT/'experiments_report_v2.html').read_text(encoding='utf-8')
    sections=re.findall(r'<section class="page[^>]*id="page-(\d+)"[^>]*>(.*?)</section>',source,re.S)
    pages=[int(number) for number,body in sections if '<div class="eyebrow">23C /' in body]
    assert pages and pages==list(range(min(pages),max(pages)+1))
    reader=PdfReader(OUT/'experiments_report_v2.pdf');manifest=json.loads((OUT/'report_manifest.json').read_text())
    assert len(reader.pages)==manifest['pages']
    graph_pages={f['page'] for f in json.loads((OUT/'figure_index.json').read_text())}
    for number,page in enumerate(reader.pages,1):
        text=page.extract_text() or ''
        assert len(text)>150 and 'EXPERIMENTS REPORT V2' in text and '\ufffd' not in text
        if number in graph_pages:assert 'Analysis.' in text
    folder=QA/'tail_report_pages';folder.mkdir(exist_ok=True)
    pdf=OUT/'experiments_report_v2.pdf'
    subprocess.run([str(POPPLER),'-f',str(min(pages)),'-l',str(max(pages)),'-r','95','-png',str(pdf),str(folder/'report')],check=True)
    for number in (1,6):
        subprocess.run([str(POPPLER),'-f',str(number),'-l',str(number),'-r','95','-png',str(pdf),str(folder/'report')],check=True)
    images=sorted(folder.glob('report-*.png'),key=lambda p:int(p.stem.split('-')[-1]))
    assert len(images)==len(pages)+2
    contacts(images,'tail-report-contact',tall=True)
    return dict(report_pages=len(reader.pages),text_pages_checked=len(reader.pages),graph_analysis_blocks=len(graph_pages),new_section_pages=pages,rendered=len(images))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--part',choices=['figures','report','all'],default='all');args=parser.parse_args()
    target=QA/'tail_pdf_validation.json'
    result=json.loads(target.read_text()) if target.exists() else {}
    if args.part in ('figures','all'):result['figures']=render_figures()
    if args.part in ('report','all'):result['report']=render_report()
    result['status']='rendered_for_visual_review'
    target.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
