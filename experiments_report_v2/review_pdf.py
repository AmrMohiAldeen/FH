"""Render every page and record numeric/layout checks for final review."""
import json, subprocess
from pathlib import Path
from PIL import Image, ImageDraw
from pypdf import PdfReader
import pdfplumber

OUT=Path(__file__).resolve().parent
QA=OUT/'qa'
PAGES=QA/'pages'
PAGES.mkdir(exist_ok=True)
POPPLER=Path(r'C:/Users/Pc/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe')
pdf=OUT/'experiments_report_v2.pdf'
# Poppler changes numeric padding when the PDF passes 99 pages. Remove only
# this script's previous page renders so two- and three-digit files cannot mix.
for previous in PAGES.glob('page-*.png'):
    assert previous.resolve().parent == PAGES.resolve()
    previous.unlink()
subprocess.run([str(POPPLER),'-r','95','-png',str(pdf),str(PAGES/'page')],check=True)
manifest=json.loads((OUT/'report_manifest.json').read_text())
reader=PdfReader(pdf)
assert len(reader.pages)==manifest['pages']
index=json.loads((OUT/'figure_index.json').read_text())
graph_pages={f['page'] for f in index}
stats=[]
with pdfplumber.open(pdf) as doc:
    for i,page in enumerate(doc.pages,1):
        text=page.extract_text() or ''
        assert len(text)>150,(i,'blank continuation')
        assert 'EXPERIMENTS REPORT V2' in text,(i,'header')
        assert '\ufffd' not in text,(i,'replacement glyph')
        if i in graph_pages:assert 'Analysis.' in text,(i,'missing graph analysis')
        assert any(c['text'].strip() for c in page.chars)
        stats.append(dict(page=i,text_characters=len(text),figures=int(i in graph_pages),
                          bottom_text=max(c['bottom'] for c in page.chars),
                          minimum_font_size=min(c['size'] for c in page.chars if c['text'].strip())))
images=sorted(PAGES.glob('page-*.png'))
assert len(images)==manifest['pages']
for start in range(0,len(images),6):
    canvas=Image.new('RGB',(1800,1710),'#dce2e7');draw=ImageDraw.Draw(canvas)
    for j,path in enumerate(images[start:start+6]):
        im=Image.open(path).convert('RGB');im.thumbnail((580,820))
        x=(j%3)*600+(600-im.width)//2;y=(j//3)*855+28
        canvas.paste(im,(x,y));draw.text((x, y-20),f'Page {start+j+1}',fill='#142c3d')
    canvas.save(QA/f'contact-{start//6+1:02}.png')
(QA/'pdf_validation.json').write_text(json.dumps(dict(status='rendered_for_visual_review',pages=len(reader.pages),
    graph_pages=len(graph_pages),analysis_blocks_checked=len(graph_pages),page_statistics=stats),indent=2))
print('Rendered and checked',len(reader.pages),'pages;',len(graph_pages),'graph analyses')
