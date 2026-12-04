import fs from 'node:fs/promises';
const navy='#17374A',teal='#087F8C',muted='#5D7381';
function text(s,content,left,top,width,height,size=27,color=navy,bold=false){
  const sh=s.shapes.add({geometry:'textbox',position:{left,top,width,height},text:content});
  sh.text.style={fontFamily:'Arial',fontSize:size,color,bold};return sh;
}
function base(p,title,index){
  const s=p.slides.add({width:1280,height:720});s.background.fill='#FFFFFF';
  text(s,title,68,45,1140,95,40,navy,true);
  text(s,'AirSentinel · Projet 31',70,675,950,24,16,muted);
  text(s,String(index),1160,675,60,24,16,muted);return s;
}
function chart(s,categories,series,left=70,top=200,width=1120,height=400){
  return s.charts.add('bar',{position:{left,top,width,height},categories,
    series:series.map((a,i)=>({name:a.name,values:a.values,fill:['#AAB4BE','#28536B','#087F8C','#B0753C'][i]})),
    barOptions:{direction:'column',grouping:'clustered',gapWidth:100},
    hasLegend:series.length>1,legend:{position:'bottom',textStyle:{fontSize:19,typeface:'Arial'}},
    xAxis:{textStyle:{fontSize:19,typeface:'Arial'}},yAxis:{textStyle:{fontSize:18,typeface:'Arial'},numberFormatCode:'0.0'},
    dataLabels:{showValue:true,position:'outEnd',textStyle:{fontSize:18,typeface:'Arial'},numberFormatCode:'0.0'},chartFill:'#FFFFFF'});
}

export async function addBatch({presentation,input}){
  const root=input.root,d=input.data;
  for(const n of input.slides){
    let s;
    if(n===2){
      s=base(presentation,'Un système qui contrôle avant de publier',n);
      text(s,'Prévoir le PM2.5 à +24 h et +48 h',72,185,1080,65,36,teal,true);
      text(s,'Une donnée douteuse peut être exclue.\nUn conseil incohérent peut être réécrit.\nUn risque très élevé attend une décision humaine.',72,292,1070,210,32);
      text(s,'Douze stations officielles · cinq capteurs simulés · Pékin, 2013–2017',72,570,1100,58,24,muted);
    }
    if(n===3){
      s=base(presentation,'Six rôles, des décisions traçables',n);
      const labels=['Collecteur','Calibrateur','Prévisionniste','Recommandeur','Critique'];
      labels.forEach((label,i)=>{const sh=s.shapes.add({geometry:'rect',position:{left:70+i*235,top:260,width:210,height:90},fill:i<2?'#E6EEF1':'#DFF0EE',line:{fill:'#ADC4CC',width:1}});text(s,label,80+i*235,285,190,55,i===3?20:23,navy,true);if(i<4)text(s,'→',284+i*235,282,36,55,28,teal)});
      text(s,'Le Superviseur LangGraph choisit le prochain traitement',72,160,1120,60,30,teal,true);
      text(s,'Rejet du conseil → retour au Recommandeur\nDonnées inutilisables → repli officiel\nRisque très élevé → validation humaine',72,415,1120,170,28);
    }
    if(n===4){
      s=base(presentation,'Nettoyer sans utiliser les heures futures',n);
      text(s,'À l’heure t, seules les heures ≤ t sont disponibles',72,165,1120,70,33,teal,true);
      text(s,'Pics isolés : médiane des six heures précédentes\nCapteur bloqué : durée déjà écoulée\nTrous : autres stations à t, puis dernière valeur connue\nAucune interpolation ni propagation depuis le futur',72,275,1120,250,29);
      text(s,'Vérification : préfixe tronqué et futur perturbé → passé identique',72,575,1120,55,24,muted);
    }
    if(n===5){
      s=base(presentation,'E1 · La correction réduit l’erreur des capteurs',n);
      text(s,'MAE de test en µg/m³ · cinq capteurs simulés, hors pannes',72,150,1120,45,23,muted);
      chart(s,['Brut','Régression','Régr. + humidité','Polynomiale','XGBoost','EPA (transfert)'],[{name:'MAE',values:Object.values(d.e1.test_hors_pannes).map(v=>v.MAE)}],70,210,1120,350);
      text(s,'Simulation v3 indépendante des modèles · capteur jamais vu : MAE '+d.e1.transfert_capteur_jamais_vu.polynomiale_humidite.moyenne_MAE.toFixed(1)+' · EPA exploratoire',72,600,1120,48,21,muted);
    }
    if(n===6){
      s=base(presentation,'Une évaluation qui respecte l’ordre du temps',n);
      text(s,'Cinq saisons pour choisir → ré-entraînement → test unique',72,170,1120,65,35,teal,true);
      text(s,'Hiver 14-15 · printemps · été · automne 2015 · hiver 15-16     →     test mars 2016–fév. 2017',72,280,1120,75,24);
      text(s,'Aucune cible ne traverse une frontière\nMême ensemble d’origines pour les candidats\nChoix du modèle sur la moyenne des cinq saisons',72,390,1120,170,31);
      text(s,'Variables : historique PM2.5, pollution régionale, autres polluants, météo observée et météo prévue',72,596,1120,50,22,muted);
    }
    if(n===7){
      s=base(presentation,'E2 · Résultat vérifiable et expérience avec météo simulée',n);
      text(s,'MAE de concentration horaire sur le test (µg/m³)',72,150,1120,45,23,muted);
      chart(s,['+24 h','+48 h'],Object.entries(d.e2.modeles).map(([name,hs])=>({name,values:[hs['24'].test.MAE,hs['48'].test.MAE]})),70,205,1120,360);
      text(s,'Sans météo prévue : MAE '+d.e2.modeles.XGBoost['24'].test.MAE.toFixed(2).replace('.',',')+' / '+d.e2.modeles.XGBoost['48'].test.MAE.toFixed(2).replace('.',',')+' · météo simulée (observations futures bruitées) : '+d.e2.modeles.XGBoost_meteo['24'].test.MAE.toFixed(2).replace('.',',')+' / '+d.e2.modeles.XGBoost_meteo['48'].test.MAE.toFixed(2).replace('.',','),72,600,1120,50,21,muted);
    }
    if(n===8){
      s=base(presentation,'Expliquer la prévision et montrer son incertitude',n);
      text(s,'XGBoost + météo simulée, +24 h · moyenne |SHAP| (µg/m³) · contributions non causales',72,150,1120,60,23,muted);
      const shap=(await fs.readFile(root+'/resultats/SHAP_meteo_importance_24.csv','utf8')).trim().split(/\r?\n/).slice(1,9).map(r=>r.split(','));
      const ch=chart(s,shap.map(r=>r[0]),[{name:'Moyenne |SHAP|',values:shap.map(r=>Number(r[1]))}],100,220,1080,355);
      ch.barOptions={direction:'bar'};
      text(s,'Intervalles 90 % par niveau prévu · couverture test : '+(100*d.e2.intervalles['24'].couverture_test).toFixed(1).replace('.',',')+' % et '+(100*d.e2.intervalles['48'].couverture_test).toFixed(1).replace('.',',')+' %',72,610,1120,45,24,teal);
    }
    if(n===9){
      s=base(presentation,'E3 · Mesurer la détection avec le MCC, pas le F1 seul',n);
      text(s,'Moyenne des 24 heures terminant à la cible · dépassement de 15 µg/m³',72,145,1120,65,23,muted);
      const ordre=['Persistence','XGBoost','Prophet','XGBoost_meteo','Toujours_depassement'];
      const ch=chart(s,['Persistance','XGBoost','Prophet','XGBoost + météo','Toujours dépassement'],['24','48'].map(h=>({name:'+'+h+' h',values:ordre.map(k=>d.e3.horizons[h][k].test.MCC)})),70,230,1120,325);
      ch.dataLabels={numberFormatCode:'0.00'};ch.yAxis={numberFormatCode:'0.00'};
      text(s,'88,5 % de dépassements : la règle « toujours dépassement » a un F1 de 0,94 mais un MCC de 0',72,605,1120,48,24,teal,true);
    }
    if(n===10){
      s=base(presentation,'E4 · Les capteurs calibrés valent presque une station',n);
      text(s,'MAE (µg/m³) · 43 371 origines communes sur cinq stations voisines',72,150,1120,55,23,muted);
      chart(s,['Horaire +24','Horaire +48','Moyenne24 +24','Moyenne24 +48'],['reference','brut','calibre'].map(name=>({name:{reference:'Stations',brut:'Brut',calibre:'Calibré'}[name],values:[d.e4.resultats[name]['24'].horaire.MAE,d.e4.resultats[name]['48'].horaire.MAE,d.e4.resultats[name]['24'].journalier_15.MAE,d.e4.resultats[name]['48'].journalier_15.MAE]})),70,225,1120,340);
      text(s,'Mêmes origines pour les trois sources · transfert expérimental sur cinq stations voisines',72,600,1120,55,23,muted);
    }
    if(n===11){
      s=base(presentation,'E5 · Les boucles interceptent les erreurs injectées',n);
      const e=d.e5.resultats;
      chart(s,['Sans boucles','Avec boucles'],[{name:'Conseils faux publiés',values:[e.sans_boucles.conseils_faux_publies,e.avec_boucles.conseils_faux_publies]}],70,200,650,355);
      text(s,'1 460 cycles par configuration\n'+e.avec_boucles.erreurs_conseil_injectees+' erreurs de conseil injectées\nCinq capteurs simulés',780,245,430,180,27);
      text(s,'MAE capteurs : '+e.sans_boucles.erreur_capteurs_MAE.toFixed(2)+' → '+e.avec_boucles.erreur_capteurs_MAE.toFixed(2)+' µg/m³',780,480,430,65,27,teal,true);
      text(s,'Conseils déterministes pour isoler les boucles · approbations humaines simulées dans E5',72,600,1120,55,21,muted);
    }
    if(n===12){
      s=base(presentation,'Pause native LangGraph, conservée après redémarrage',n);
      text(s,'Critique valide → risque très élevé → conseil en attente',72,175,1120,70,32,teal,true);
      text(s,'Le brouillon et le journal sont enregistrés\nLe programme peut être fermé puis relancé\nLa publication attend une décision explicite',72,290,1120,180,31);
      text(s,'interrupt() + SqliteSaver : le graphe reprend au même nœud avec Command(resume)\nDeux décisions simultanées sur un même cycle sont refusées',72,550,1120,90,24,muted);
    }
    if(n===13){
      s=base(presentation,'Une interface pour examiner la décision',n);
      s.images.add({path:root+'/.audit/interface_20261202/accueil.png',position:{left:290,top:165,width:659,height:450}});
      text(s,'Carte, prévisions, journal, validation humaine et exports UTC',72,622,1120,45,24,teal);
    }
    if(n===14){
      s=base(presentation,'Ce que la démonstration établit — et ses limites',n);
      text(s,'Un protocole reproductible et des décisions vérifiables',72,165,1120,65,33,teal,true);
      text(s,'Données historiques ; cinq capteurs simulés\nMétéo prévue simulée pour le rejeu historique\nCollecte météo testée ; clé OpenAQ à configurer\nDonnées actuelles : modèles historiques désactivés',72,280,1120,235,30);
      text(s,'Suite : réseau réel documenté, validation récente et adaptation au territoire',72,585,1120,65,25,muted);
    }
    if(n===15){
      s=base(presentation,'Références et éléments de preuve',n);
      text(s,'UCI Beijing Multi-Site Air Quality · DOI 10.24432/C5RK5G\nBarkjohn et al., 2021 · Atmospheric Measurement Techniques\nOMS, 2021 · Lignes directrices qualité de l’air\nDocumentation OpenAQ v3 et Open-Meteo',72,180,1120,210,27);
      text(s,'Résultats E1–E5, tests et provenance livrés avec le code\nRahil : prévision, explicabilité, conseils et interface\nZineb : données, calibration et orchestration initiale',72,455,1120,145,25,teal);
    }
  }
  return {added:input.slides};
}
