# AirSentinel — préparation de soutenance

Présentation modifiable : https://chatgpt.com/space/page_bc8aced5b7908191aaef1298ca0c35f2

## Répartition proposée, 12 à 15 minutes

Zineb présente le problème, les données et la calibration (diapositives 1–5).
Rahil présente les partitions, les modèles, SHAP, E3 et E4 (6–10).
Zineb explique l’ablation E5 et la mémoire (11–12).
Rahil réalise la démonstration et présente les limites (13–14).
Les deux répondent aux questions ; les références sont en dernière diapositive.

## Questions à préparer ensemble

- Pourquoi Pékin ? Historique long et multistation disponible. Ne pas prétendre
  que le modèle est validé pour Casablanca.
- Les capteurs sont-ils réels ? Les douze stations le sont ; les cinq capteurs
  bas coût et leurs pannes sont simulés.
- Est-ce du temps réel ? Le mode principal est un rejeu sans accès au futur.
  La collecte actuelle est séparée ; OpenAQ exige encore une clé et une vérification.
- Pourquoi Prophet ? Sélection sur validation, avant le test. Un meilleur score
  de test d’un autre candidat ne justifie pas de changer après coup.
- Pourquoi deux seuils ? Le contrat horaire conserve 75 ; la fiche à 15 est
  évaluée avec une cible moyenne sur 24 h et des modèles dédiés.
- Le F1 de 0,94 est-il excellent ? Pas seul : environ 88,5 % des cibles dépassent
  15 et une règle toujours positive obtient déjà environ 0,939.
- La calibration améliore-t-elle tout ? Elle réduit les MAE E4, mais le F1 horaire
  à +24 h baisse légèrement. Présenter cette limite.
- Qu’apportent les agents ? Des décisions et des corrections mesurées dans E5,
  avec erreurs injectées, pas une preuve universelle de fiabilité du LLM.
- Où est la mémoire ? SQLite conserve cycles, décisions et états des capteurs.
  Une analyse en attente reste en attente après redémarrage.
- L’humain a-t-il réellement approuvé E5 ? Non, les réponses y sont simulées.
  La validation explicite et la reprise sont testées séparément.
- Pourquoi le nettoyage a-t-il été corrigé ? Les fenêtres centrées et le
  remplissage arrière consultaient le futur. Les audits montrent maintenant
  qu’une modification future ne change pas le passé.

## Avant la remise

Relire le rapport ensemble, choisir un profil SQLite indépendant pour la démo,
vérifier Ollama, ouvrir la vidéo de secours et répéter sans modifier les modèles.
Faire confirmer les adaptations de la fiche : données UCI, réseau simulé et ville.
