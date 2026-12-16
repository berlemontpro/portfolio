# Portfolio 

Site portfolio : ingénieur informatique, docteure en IA, financement de l'innovation.

## Contenu
- `index.html` : page d'accueil (parcours, compétences, formation, contact).
- `ademe/` : projet data « Où va l'argent des aides à la transition écologique ? »
  - `dashboard-ademe.html` : tableau de bord interactif (lit `rows.json` et `resume.json`).
  - `analyse_ademe.py` : script d'analyse (nettoyage, thèmes, concentration, modèle d'estimation).
  - `README.md` : méthode, résultats et limites du projet.
- `.nojekyll` : demande à GitHub Pages de servir les fichiers tels quels.

## Publier
Dans les réglages du dépôt : Settings, Pages, Deploy from a branch, branche `main`, dossier `/ (root)`.

Données : [Les aides financières de l'ADEME](https://www.data.gouv.fr/datasets/les-aides-financieres-de-lademe-1), data.gouv.fr, Licence Ouverte 2.0.
