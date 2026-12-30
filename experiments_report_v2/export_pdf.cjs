const fs = require('fs');
const path = require('path');
const {pathToFileURL} = require('url');
const {chromium} = require('playwright');

(async () => {
  const browser = await chromium.launch({headless:true, executablePath:process.env.REPORT_CHROMIUM || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'});
  const page = await browser.newPage({viewport:{width:1000,height:1200},deviceScaleFactor:1});
  await page.goto(pathToFileURL(path.join(__dirname,'experiments_report_v2.html')).href);
  await page.evaluate(() => document.fonts.ready);
  await page.emulateMedia({media:'print'});
  const layout = await page.evaluate(() => [...document.querySelectorAll('.page')].map((section,i) => {
    const bounds = section.getBoundingClientRect();
    const footer = section.querySelector('.folio').getBoundingClientRect();
    const elements = [...section.children].filter(x=>!x.classList.contains('folio'));
    const bottom = Math.max(...elements.map(x=>x.getBoundingClientRect().bottom));
    return {page:i+1,title:section.querySelector('h1').innerText,height:bounds.height,contentBottom:bottom-bounds.top,footerTop:footer.top-bounds.top,overflow:bottom>footer.top-8};
  }));
  fs.writeFileSync(path.join(__dirname,'qa/layout.json'),JSON.stringify({pages:layout.length,overflow:layout.filter(x=>x.overflow),layout},null,2));
  if (layout.some(x=>x.overflow)) throw new Error('Content overlaps folio: '+layout.filter(x=>x.overflow).map(x=>x.page).join(','));
  await page.pdf({path:path.join(__dirname,'experiments_report_v2.pdf'),format:'A4',preferCSSPageSize:true,printBackground:true,displayHeaderFooter:false,margin:{top:0,right:0,bottom:0,left:0}});
  console.log('Exported PDF:',layout.length,'pages');
  await browser.close();
})().catch(e=>{console.error(e);process.exit(1)});
