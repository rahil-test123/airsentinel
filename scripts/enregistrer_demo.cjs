// Enregistrement du vrai tableau de bord local, avec légendes de démonstration.
// Utilisation : npm i playwright ; node scripts/enregistrer_demo.cjs (Streamlit lancé sur le port 8501).
// CHROME_PATH : navigateur à utiliser (Edge ou Chrome) ; PLAYWRIGHT_MODULE : chemin du module si non installé localement.
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const fs=require('node:fs/promises');
const path=require('node:path');
const root=path.resolve(__dirname,'..').replace(/\\/g,'/');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME_PATH||(process.platform==='win32'?'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe':undefined),headless:true});
 const context=await browser.newContext({viewport:{width:1536,height:1050},recordVideo:{dir:root+'/.audit/finalisation_20261202/video_brute',size:{width:1280,height:876}}});
 const page=await context.newPage();
 const errors=[];page.on('pageerror',e=>errors.push(e.message));
 const start=Date.now();
 async function until(second){if(process.env.DEMO_ACCELEREE)return;const ms=second*1000-(Date.now()-start);if(ms>0)await page.waitForTimeout(ms);}
 async function caption(text){await page.evaluate(t=>{let e=document.getElementById('legende-demo');if(!e){e=document.createElement('div');e.id='legende-demo';Object.assign(e.style,{position:'fixed',bottom:'0',left:'300px',right:'0',zIndex:999999,background:'#17374A',color:'white',padding:'14px 22px',font:'17px Arial',boxShadow:'0 -2px 10px #0002'});document.body.append(e);}e.textContent=t;},text);}
 async function tab(name){await page.getByRole('tab',{name,exact:true}).click();await page.locator('[data-testid="stMain"]').evaluate(e=>e.scrollTop=0);}
 async function scenario(name){await page.goto('http://127.0.0.1:8501/?scenario='+encodeURIComponent(name));await page.getByRole('button',{name:'Lancer l’analyse',exact:true}).waitFor({timeout:60000});console.log('Scénario sélectionné',name);}
 async function run(expected){await page.getByRole('button',{name:'Exécuter le cycle',exact:true}).click();await page.waitForTimeout(1800);await page.getByText(expected,{exact:false}).first().waitFor({timeout:90000});console.log('Cycle vérifié',expected);}
 try{
  await page.goto('http://127.0.0.1:8501');
  await page.getByRole('button',{name:'Lancer l’analyse',exact:true}).waitFor({timeout:60000});
  await page.waitForFunction(()=>Array.from(document.querySelectorAll('.js-plotly-plot')).some(p=>p._fullLayout?.map?._subplot?.map?.loaded()||p._fullLayout?.xaxis),{},{timeout:30000}).catch(()=>{});
  await caption('AirSentinel · Démonstration sur données historiques de Pékin · cinq capteurs simulés');
  console.log('Accueil chargé');
  await page.screenshot({path:root+'/.audit/interface_20261202/accueil.png',fullPage:true});
  await until(12);await page.getByRole('button',{name:'Lancer l’analyse',exact:true}).click();
  await page.getByText('Moteur du conseil :',{exact:false}).waitFor({timeout:120000});
  await caption('Le cycle contrôle les données, produit les prévisions puis vérifie le conseil');
  await until(35);await tab('Prévisions');
  await caption('Prévisions à +24 h et +48 h · intervalles affichés · sorties horaires, sans trajectoire inventée');
  await page.screenshot({path:root+'/.audit/interface_20261202/previsions.png',fullPage:true});
  await until(55);await scenario('Erreur du Recommandeur (10/04/2016)');await run('version 2');await tab('Décisions');
  await caption('Une erreur est injectée volontairement : le Critique rejette et le Recommandeur réécrit');
  await until(80);await tab('Parcours des agents');
  await caption('Le graphe montre le parcours réel et les renvois du Critique');
  await until(95);await tab('Calibration et contrôle');
  await caption('E1 : simulation indépendante des modèles · correction des capteurs et détection des pannes');
  await until(115);await tab('Évaluation');
  await caption('E2 : météo prévue · E3 : MCC face à « toujours dépassement » · E4 : stations, brut, calibré');
  await until(135);await scenario('Risque très élevé (28/01/2017)');await run('2017-01-28');
  const pending=page.getByRole('button',{name:'Valider et publier',exact:true});
  if(await pending.isVisible()){
    await caption('Risque très élevé : le graphe LangGraph est en pause, sauvegardé dans SQLite, jusqu’à la décision');
    await page.screenshot({path:root+'/.audit/finalisation_20261202/validation_humaine.png',fullPage:true});
    await until(160);await pending.click();
    await page.getByText('Conseil publié',{exact:false}).first().waitFor({timeout:30000});
    await caption('Validation explicite de démonstration : le conseil peut maintenant être publié');
  }else{
    await caption('Le niveau réel du scénario reste affiché ; seuls les risques très élevés exigent une approbation');
  }
  await until(178);await caption('AirSentinel · Rejeu reproductible, décisions tracées, limites annoncées');
  await until(182);
  const exceptionCount=await page.locator('[data-testid="stException"]').count();
  if(exceptionCount||errors.length)throw Error(JSON.stringify({exceptionCount,errors}));
  const video=page.video();await context.close();const path=await video.path();
  await fs.writeFile(root+'/.audit/finalisation_20261202/video_source.json',JSON.stringify({path,seconds:(Date.now()-start)/1000,errors},null,2));
  console.log('Enregistrement terminé',path);
 }catch(e){await page.screenshot({path:root+'/.audit/finalisation_20261202/erreur_video.png',fullPage:true});console.error(e.stack);process.exitCode=1;}
 finally{await browser.close();}
})();
