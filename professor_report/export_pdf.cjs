/* Deterministic A4 PDF export: custom page numbers, no browser path/time header. */
const fs=require('fs'),path=require('path');
const {pathToFileURL}=require('url');
const {chromium}=require('playwright');

(async()=>{
 const root=__dirname;
 const browser=await chromium.launch({headless:true,executablePath:process.env.REPORT_CHROMIUM || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'});
 const records=[];
 for(const stem of ['report_professor','report_professor_supplement']){
  const page=await browser.newPage({viewport:{width:703,height:1010}});
  await page.goto(pathToFileURL(path.join(root,stem+'.html')).href);
  await page.evaluate(()=>document.fonts.ready);
  await page.emulateMedia({media:'print'});
  const layout=await page.evaluate(()=>[...document.querySelectorAll('.report-page')].map((x,i)=>({section:i+1,height_px:x.getBoundingClientRect().height,title:x.querySelector('h2,h1')?.innerText})));
  await page.pdf({path:path.join(root,stem+'.pdf'),format:'A4',preferCSSPageSize:true,printBackground:true,displayHeaderFooter:true,headerTemplate:'<div></div>',footerTemplate:'<div style="width:100%;text-align:center;font-family:Arial,sans-serif;font-size:9px;color:#555;"><span class="pageNumber"></span> / <span class="totalPages"></span></div>',margin:{top:'12mm',right:'12mm',bottom:'18mm',left:'12mm'}});
  records.push({file:stem+'.pdf',sections:layout,over_height_sections:layout.filter(x=>x.height_px>1010)});
  await page.close();console.log('Exported',stem+'.pdf');
 }
 fs.writeFileSync(path.join(root,'qa/pdf_export_layout.json'),JSON.stringify(records,null,2));
 await browser.close();
})().catch(e=>{console.error(e);process.exit(1)});
