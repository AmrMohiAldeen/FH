/* Read-only browser rendering checks. Run with Node and the Playwright package. */
const fs=require('fs');
const path=require('path');
const {pathToFileURL}=require('url');
const {chromium}=require('playwright');

(async()=>{
 const out=__dirname, qa=path.join(out,'qa'); fs.mkdirSync(qa,{recursive:true});
 const browser=await chromium.launch({headless:true,executablePath:process.env.REPORT_CHROMIUM || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'});
 const page=await browser.newPage({viewport:{width:1280,height:1000},deviceScaleFactor:1});
 const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto(pathToFileURL(path.join(out,'report_professor.html')).href);
 await page.locator('figure img').last().waitFor();await page.evaluate(()=>document.fonts.ready);
 const desktop=await page.evaluate(()=>({figures:document.querySelectorAll('figure').length,images:[...document.querySelectorAll('figure img')].map(x=>({loaded:x.complete&&x.naturalWidth>0,alt:x.alt})),width:innerWidth,scrollWidth:document.documentElement.scrollWidth,ids:[...document.querySelectorAll('figure')].map(x=>x.id),title:document.title}));
 if(desktop.figures!==13 || desktop.images.some(x=>!x.loaded)||desktop.scrollWidth>desktop.width || new Set(desktop.ids).size!==desktop.ids.length)throw Error('Desktop image/layout check failed');
 const integrity=await page.evaluate(()=>({sections:[...document.querySelectorAll('.report-page')].every(x=>x.parentElement.tagName==='MAIN'),cdfCaption:document.querySelector('#fig-2a figcaption').innerText.includes('Vertical guides mark B/4'),conditionalCaption:document.querySelector('#fig-7 figcaption').innerText.includes('restricted to s<B'),physicalCaption:document.querySelector('#fig-V1 figcaption').innerText.includes('actual packed canonical streams')}));
 if(Object.values(integrity).some(x=>!x))throw Error('Caption/DOM integrity check failed: '+JSON.stringify(integrity));
 await page.screenshot({path:path.join(qa,'desktop_overview.png')});
 for(const id of ['fig-V1','fig-2a','fig-3','fig-3b','fig-V4','fig-V5'])await page.locator('#'+id).screenshot({path:path.join(qa,id+'.png')});
 const links=await page.locator('a[href]').evaluateAll(xs=>xs.map(x=>x.getAttribute('href')));
 const missing=links.filter(x=>!x.startsWith('#')&&!x.includes('://')&&!fs.existsSync(path.resolve(out,x)));
 if(missing.length)throw Error('Missing artifact links: '+missing.join(', '));
 await page.setViewportSize({width:390,height:844});
 await page.evaluate(()=>scrollTo(0,0));
 const mobile=await page.evaluate(()=>({width:innerWidth,scrollWidth:document.documentElement.scrollWidth}));
 if(mobile.scrollWidth>mobile.width)throw Error('Mobile page has horizontal overflow');
 await page.screenshot({path:path.join(qa,'mobile_overview.png')});
 await page.setViewportSize({width:794,height:1123});await page.emulateMedia({media:'print'});
 const print=await page.evaluate(()=>({width:innerWidth,scrollWidth:document.documentElement.scrollWidth,navHidden:getComputedStyle(document.querySelector('nav')).display==='none'}));
 if(print.scrollWidth>print.width || !print.navHidden)throw Error('Print CSS check failed');
 await page.locator('#fig-V4').screenshot({path:path.join(qa,'print_spatial_figure.png')});
 if(errors.length)throw Error(errors.join('\n'));
 fs.writeFileSync(path.join(qa,'layout_validation.json'),JSON.stringify({status:'passed',desktop,mobile,print,missing_links:missing,browser_errors:errors},null,2));
 await page.emulateMedia({media:'screen'});await page.goto(pathToFileURL(path.join(out,'report_professor_supplement.html')).href);
 const supplement=await page.evaluate(()=>({figures:document.querySelectorAll('figure').length,imagesLoaded:[...document.querySelectorAll('figure img')].every(x=>x.complete&&x.naturalWidth>0)}));
 if(!supplement.imagesLoaded)throw Error('Supplement has an unloaded image');
 fs.writeFileSync(path.join(qa,'supplement_layout_validation.json'),JSON.stringify({status:'passed',supplement},null,2));
 await browser.close();console.log('All revised main and supplementary figures load; desktop, mobile, print CSS and artifact links pass.');
})().catch(e=>{console.error(e);process.exit(1)});
