# -*- coding: utf-8 -*-
"""
Analyse des aides financières de l'ADEME (open data, depuis 2021)
=================================================================
Question : où vont les aides de l'ADEME à la transition écologique, pour quels
types de projets et quels bénéficiaires, et que peut-on dire de leur répartition ?

Source : data.gouv.fr, « Les aides financières de l'ADEME » (Licence Ouverte 2.0)
Chaque ligne = une aide versée à UN bénéficiaire. Une même décision peut donc
apparaître sur plusieurs lignes (plusieurs bénéficiaires).

Le script se lit de haut en bas, étape par étape (les « # %% » séparent les cellules,
comme dans un notebook Jupyter / VS Code / Colab).
"""

# %% 0. Imports
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit

SRC = Path("ademe.csv")
OUT = Path("out")
OUT.mkdir(exist_ok=True)


# %% 1. Chargement et nettoyage
df = pd.read_csv(SRC, low_memory=False)
print("Lignes brutes :", len(df))

df["date"] = pd.to_datetime(df["dateConvention"], errors="coerce")
df["annee"] = df["date"].dt.year
df["montant"] = pd.to_numeric(df["montant"], errors="coerce")
df = df.dropna(subset=["date", "montant"]).copy()
df["objet"] = df["objet"].fillna("").astype(str)
df["dispositif"] = df["dispositifAide"].fillna("Non renseigné")
df["beneficiaire"] = df["nomBeneficiaire"].fillna("Inconnu").str.strip()

# Un texte « sans accents, en minuscules » pour pouvoir chercher des mots-clés facilement
def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()

df["texte"] = (df["objet"] + " " + df["dispositifAide"].fillna("")).map(norm)


# %% 2. Classer chaque aide par thème (règles à mots-clés, dans l'ordre de priorité)
THEMES = [
    ("Tourisme durable", r"tourisme durable|hebergeur|restaurateur|velotourisme"),
    ("Mobilité & transport", r"velo|avelo|vehicule|mobilite|recharge|covoiturage|transport|ferroviaire|navire|bus |zfe|electrique.*voiture|voiture"),
    ("Industrie & décarbonation", r"industrie|industriel|decarbon|captur|cimenter|four |siderurg|pacte industrie|chaleur fatale|process"),
    ("Chaleur renouvelable & géothermie", r"chaleur|chaufferie|biomasse|bois energie|bois-energie|geotherm|aerotherm|solaire thermique|reseau de froid|chaudiere"),
    ("Biogaz, hydrogène & électricité renouvelable", r"methanis|biogaz|biomethane|hydrogene|hydrolien|energies marines|eolien flottant|flotteur|photovolt|\bfv\b|eolien|stockage|batterie|electricite|solaire"),
    ("Économie circulaire & déchets", r"dechet|recycl|reemploi|reparation|biodechet|economie circulaire|ecoconception|emballage|recyclerie|plastique|tri |collecte|compost"),
    ("Bâtiment, urbanisme & friches", r"batiment|renovation|logement|copropriete|isolation|rehabilitation|friche|urbanisme|renovat|construction"),
    ("Agriculture, alimentation & forêt", r"agricol|agricult|alimentaire|alimentation|forest|foret|boisement|sylvicol|paysan|elevage|\bferme\b(?! pilote)|\bpat\b|cantine"),
    ("Recherche & innovation", r"\bapr\b|\baap\b|appel a projets|recherche|demonstrateur|these|\bga n|horizon|programme|innovation|r&d|pia\b|france 2030|etude|expertise|prospectiv"),
    ("Transition des PME & accompagnement", r"tremplin|pme|accompagnement|sensibilisation|comportement|relais|animation|actions ponctuelles|transition ecologique|formation|audit"),
]

def theme_of(txt: str) -> str:
    for name, pattern in THEMES:
        if re.search(pattern, txt):
            return name
    return "Autres"

df["theme"] = df["texte"].map(theme_of)
print((df["theme"].value_counts(normalize=True) * 100).round(1))


# %% 3. Nature du projet : étude, investissement, accompagnement, recherche
def stage_of(txt: str) -> str:
    if re.search(r"etude|diagnostic|audit|faisabilite|prefiguration|scenario|prospectiv", txt):
        return "Étude / diagnostic"
    if re.search(r"\bapr\b|\baap\b|appel a projets|recherche|demonstrateur|these|\bga n|horizon|r&d|pia\b|france 2030", txt):
        return "Recherche / appel à projets"
    if re.search(r"accompagnement|sensibilisation|animation|formation|relais|comportement|poste|ingenierie|communication", txt):
        return "Accompagnement / animation"
    return "Investissement / déploiement"

df["type_projet"] = df["texte"].map(stage_of)


# %% 4. Type de bénéficiaire (d'après le nom)
def benef_type(name: str) -> str:
    n = norm(name).upper()
    if re.match(r"^(COMMUNE|COMMUNAUTE|CC |CA |METROPOLE|DEPARTEMENT|REGION|SYNDICAT|MAIRIE|CONSEIL|PETR|PNR|PARC NATUREL|VILLE|EPCI|SIVOM|SMICTOM|SMITOM|SIVU|CTU|COLLECTIVITE|AGGLO|PAYS )", n):
        return "Collectivité"
    if re.match(r"^(ASSOCIATION|ASSO |FEDERATION|FONDATION|UNION|COMITE)", n) or " ASSOCIATION" in n[:30]:
        return "Association"
    if re.match(r"^(UNIVERSITE|CNRS|CEA|INRAE|INRIA|IFPEN|CHAMBRE|CCI|CMA|ECOLE|INSTITUT|CENTRE|CSTB|BRGM|CIRAD|ADEME|AGENCE|OFFICE|GRAND PORT|PORT |HOPITAL|CENTRE HOSPITALIER|LYCEE|COLLEGE)", n):
        return "Établissement public / recherche / consulaire"
    if re.match(r"^(GAEC|EARL|EXPLOITATION|SCEA|FERME|COOPERATIVE)", n):
        return "Exploitation agricole"
    return "Entreprise / autre"

df["type_benef"] = df["beneficiaire"].map(benef_type)


# %% 5. Département (quand l'objet le mentionne, ex. « … à Nantes (44) »)
dept = df["objet"].str.extract(r"\((\d{2,3}|2[AB])\)")[0]
df["departement"] = dept
print("Aides avec un département repérable :", round(df["departement"].notna().mean() * 100, 1), "%")


# %% 6. Intermédiaires : l'ASP redistribue de grosses enveloppes (ex. leasing social)
df["intermediaire"] = df["beneficiaire"].str.contains("SERVICES ET DE PAIEMENT", case=False, na=False)


# %% 7. Chiffres clés
totaux = {
    "nb_lignes": int(len(df)),
    "nb_decisions": int(df["referenceDecision"].nunique()),
    "nb_beneficiaires": int(df["beneficiaire"].nunique()),
    "montant_total": float(df["montant"].sum()),
    "montant_median": float(df["montant"].median()),
    "montant_moyen": float(df["montant"].mean()),
    "date_min": str(df["date"].min().date()),
    "date_max": str(df["date"].max().date()),
}
print(json.dumps(totaux, indent=2, ensure_ascii=False))

par_annee = df.groupby("annee")["montant"].agg(nb="count", total="sum").reset_index()
par_theme = df.groupby("theme")["montant"].agg(nb="count", total="sum", median="median").reset_index().sort_values("total", ascending=False)
par_type = df.groupby("type_projet")["montant"].agg(nb="count", total="sum", median="median").reset_index()
par_benef = df.groupby("type_benef")["montant"].agg(nb="count", total="sum", median="median").reset_index()
print(par_theme.round(0))


# %% 8. Concentration : quelques gros dossiers pèsent-ils beaucoup ?
tri = df.sort_values("montant", ascending=False)["montant"].to_numpy()
cum = tri.cumsum() / tri.sum()
conc = {
    "part_top1pct": float(tri[: max(1, int(len(tri) * 0.01))].sum() / tri.sum()),
    "part_top10pct": float(tri[: int(len(tri) * 0.10)].sum() / tri.sum()),
    "nb_aides_pour_50pct": int((cum < 0.5).sum() + 1),
    "part_aides_sous_100k": float((df["montant"] < 100_000).mean()),
    "part_montant_sous_100k": float(df.loc[df["montant"] < 100_000, "montant"].sum() / df["montant"].sum()),
}
print(conc)

top_benef = (
    df.groupby("beneficiaire")["montant"].agg(total="sum", nb="count").reset_index()
    .sort_values("total", ascending=False).head(15)
)


# %% 9. Modèle 1 : regrouper les aides par proximité de texte (apprentissage non supervisé)
# TF-IDF = on transforme chaque intitulé en vecteur de mots « importants » ; KMeans regroupe les vecteurs proches.
STOP = list({
    "de", "la", "le", "les", "des", "du", "et", "en", "au", "aux", "un", "une", "pour", "sur", "dans", "par",
    "a", "d", "l", "sas", "sarl", "projet", "etude", "aide", "commune", "mise", "place", "realisation",
})
propre = df["objet"].map(norm).str.replace(r"\(\d{2,3}\)|\d+", " ", regex=True)
tfidf = TfidfVectorizer(stop_words=STOP, min_df=10, max_df=0.4, ngram_range=(1, 2), max_features=8000)
X = tfidf.fit_transform(propre)

K = 20  # 8 groupes laissaient 2/3 des aides dans un seul « fourre-tout » : on affine
km = KMeans(n_clusters=K, n_init=10, random_state=0)
df["cluster"] = km.fit_predict(X)
termes = np.array(tfidf.get_feature_names_out())
clusters = []
for k in range(K):
    centre = km.cluster_centers_[k]
    top = termes[centre.argsort()[::-1][:8]].tolist()
    sub = df[df["cluster"] == k]
    clusters.append({
        "cluster": k,
        "mots_cles": top,
        "nb": int(len(sub)),
        "total": float(sub["montant"].sum()),
        "theme_dominant": sub["theme"].value_counts().index[0],
        "part_theme_dominant": float(sub["theme"].value_counts(normalize=True).iloc[0]),
    })
for c in clusters:
    print(c["cluster"], c["nb"], c["theme_dominant"], round(c["part_theme_dominant"], 2), c["mots_cles"][:6])


# %% 10. Modèle 2 : peut-on prédire le montant d'une aide à partir de son intitulé ?
# On prédit log(montant) (les montants sont très étalés) avec une régression Ridge,
# et on compare à un modèle naïf (toujours prédire la médiane).
y = np.log10(df["montant"].clip(lower=1))
extra = pd.get_dummies(df[["theme", "type_projet", "type_benef", "dispositif"]].astype(str), sparse=False)
# on ne garde que les dispositifs fréquents pour éviter le bruit
freq = df["dispositif"].value_counts()
freq = freq[freq >= 50].index
extra = extra[[c for c in extra.columns if not c.startswith("dispositif_") or c.split("dispositif_", 1)[1] in set(freq)]]
from scipy.sparse import hstack, csr_matrix
Xfull = hstack([X, csr_matrix(extra.to_numpy(dtype=float)), csr_matrix(pd.get_dummies(df["annee"]).to_numpy(dtype=float))]).tocsr()
# Attention : une même décision (referenceDecision) peut avoir plusieurs lignes au même intitulé.
# On découpe donc par DÉCISION (pas par ligne), sinon le modèle « reconnaît » des cas déjà vus et le score est trop beau.
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
tr_idx, te_idx = next(gss.split(Xfull, y, groups=df["referenceDecision"]))
Xtr, Xte = Xfull[tr_idx], Xfull[te_idx]
ytr, yte = y.iloc[tr_idx], y.iloc[te_idx]
ridge = Ridge(alpha=3.0).fit(Xtr, ytr)
pred = ridge.predict(Xte)
r2 = float(r2_score(yte, pred))
mae_log = float(np.mean(np.abs(yte - pred)))
base_mae = float(np.mean(np.abs(yte - np.median(ytr))))
print("R² =", round(r2, 3), "| erreur moyenne (ordre de grandeur, log10) =", round(mae_log, 2), "| modèle naïf :", round(base_mae, 2))

noms = np.array(list(tfidf.get_feature_names_out()) + list(extra.columns) + [f"annee_{a}" for a in sorted(df["annee"].unique())])
coef = ridge.coef_
idx = coef.argsort()
mots_haut = [(noms[i], float(coef[i])) for i in idx[::-1][:12] if i < X.shape[1]]
mots_bas = [(noms[i], float(coef[i])) for i in idx[:12] if i < X.shape[1]]
modele = {"r2": r2, "mae_log10": mae_log, "mae_log10_naif": base_mae, "mots_montant_eleve": mots_haut, "mots_montant_faible": mots_bas}


# %% 11. Export pour le dashboard (jeu compact, ligne par ligne) et pour le rapport
themes_liste = sorted(df["theme"].unique())
types_liste = sorted(df["type_projet"].unique())
benef_liste = sorted(df["type_benef"].unique())
dept_liste = sorted(df["departement"].dropna().unique())

compact = pd.DataFrame({
    "y": df["annee"].astype(int) - 2021,
    "t": df["theme"].map({v: i for i, v in enumerate(themes_liste)}),
    "p": df["type_projet"].map({v: i for i, v in enumerate(types_liste)}),
    "b": df["type_benef"].map({v: i for i, v in enumerate(benef_liste)}),
    "d": df["departement"].map({v: i for i, v in enumerate(dept_liste)}).fillna(-1).astype(int),
    "m": df["montant"].round(0).astype(int),
    "i": df["intermediaire"].astype(int),
    "eu": (df["notificationUE"] == "OUI").astype(int),
})
payload = {
    "themes": themes_liste, "types": types_liste, "benefs": benef_liste, "depts": dept_liste,
    "rows": compact.values.tolist(),
}
(OUT / "rows.json").write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

# 40 plus gros dossiers (hors intermédiaire) pour le tableau du dashboard
gros = (df[~df["intermediaire"]].sort_values("montant", ascending=False).head(40)
        [["annee", "beneficiaire", "theme", "objet", "montant"]])
gros["objet"] = gros["objet"].str.slice(0, 140)

resume = {
    "totaux": totaux, "concentration": conc, "modele": modele, "clusters": clusters,
    "par_annee": par_annee.to_dict("records"), "par_theme": par_theme.to_dict("records"),
    "par_type": par_type.to_dict("records"), "par_benef": par_benef.to_dict("records"),
    "top_benef": top_benef.to_dict("records"), "gros_dossiers": gros.to_dict("records"),
}
(OUT / "resume.json").write_text(json.dumps(resume, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
df.drop(columns=["texte"]).to_csv(OUT / "ademe_enrichi.csv", index=False)
print("Export terminé.")
