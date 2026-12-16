# Aides financières de l'ADEME : où va l'argent de la transition écologique ?

Projet d'analyse de données ouvertes : 41 345 aides accordées par l'ADEME entre janvier 2021 et décembre 2026.

**Source** : [Les aides financières de l'ADEME](https://www.data.gouv.fr/datasets/les-aides-financieres-de-lademe-1), data.gouv.fr, Licence Ouverte 2.0.

## Questions
1. Quels thèmes, quels types de projets et quels bénéficiaires concentrent les aides ?
2. À quel point quelques gros dossiers dominent-ils le total ?
3. Peut-on estimer le montant d'une aide d'après son intitulé ?

## Principaux résultats
- Montant total : 12,35 Md€ ; montant médian d'une aide : 26 k€ ; montant moyen : 299 k€.
- Forte concentration : 1 % des aides pèsent 52 % du montant, 10 % en pèsent 86 %. 359 aides font la moitié du total.
- 77 % des aides font moins de 100 k€ mais ne représentent que 6 % du montant.
- Thèmes les plus financés : chaleur renouvelable et géothermie (3,2 Md€), mobilité (3,0 Md€), industrie et décarbonation (2,6 Md€).
- Le modèle d'estimation (régression Ridge sur le texte de l'intitulé et quelques variables) se trompe en moyenne d'un facteur 2,3, contre 3,9 pour un modèle qui répondrait toujours la médiane. Score R² : 0,60 (échelle logarithmique), mesuré sur des décisions jamais vues à l'entraînement.

## Méthode
1. **Nettoyage** : dates, montants, texte. Une ligne = une aide versée à un bénéficiaire (une décision peut avoir plusieurs lignes).
2. **Variables ajoutées** (absentes du fichier), par règles de mots-clés : thème, nature du projet (étude, investissement, recherche, accompagnement), type de bénéficiaire, département (quand l'intitulé le mentionne, soit 47 % des aides).
3. **Concentration** : courbe cumulée des montants.
4. **Regroupement par texte** : TF-IDF puis K-means (20 groupes). Fonctionne pour les dispositifs standardisés, pas pour la moitié des aides au libellé libre.
5. **Modèle d'estimation** : régression Ridge sur TF-IDF + variables ajoutées. Découpage entraînement/test **par décision** pour éviter qu'une même décision soit des deux côtés.

## Limites
- Thèmes et types sont des approximations (règles de mots-clés) ; environ 9 % des aides restent en « Autres ».
- Les montants sont ceux des conventions, pas les sommes versées.
- Pas de région ni de commune dans le fichier.
- Quelques dossiers très importants (cimenteries, sidérurgie, leasing social via l'ASP) pèsent beaucoup sur les totaux ; le dashboard permet d'exclure l'ASP.

## Reproduire
```bash
pip install pandas scikit-learn scipy
# placer le CSV téléchargé sous le nom ademe.csv dans le même dossier
python analyse_ademe.py
```
Le script écrit `out/rows.json`, `out/resume.json` et `out/ademe_enrichi.csv`. Le dashboard (`index.html`) lit `rows.json` et `resume.json`.

## Outils
Python (pandas, scikit-learn), HTML et JavaScript pour le dashboard. Réalisé avec l'aide d'un assistant IA pour le code ; la formulation des questions, les choix d'analyse et l'interprétation sont à moi.
