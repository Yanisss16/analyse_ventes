# DataClean & Forecast

Application Streamlit (100 % en français) : nettoyage automatique d'un fichier de ventes brut (CSV/XLSX),
tableau de bord financier et prévision du chiffre d'affaires à 3 mois.

## Lancer
```
pip install -r requirements.txt
python -m streamlit run app_data.py
```
(En local, un venv `.venv` créé avec `uv` existe : `.venv\Scripts\python.exe -m streamlit run app_data.py`.)

## Architecture — tout est dans `app_data.py`, en sections numérotées
1. **Générateur de test** — `generer_fichier_test()` : ~250 lignes sur les 12 derniers mois complets, avec
   anomalies volontaires (doublons, dates hétérogènes/invalides, montants « 1 250,50 € », casse/espaces des
   catégories, NaN, quantités ≤ 0). Graine fixe → fichier reproductible.
2. **Pipeline de nettoyage** — `nettoyer()` (wrapper) → `_nettoyer_cache()` (`st.cache_data`, renvoie un dict
   car une dataclass du script n'est pas sérialisable par pickle) :
   `lire_fichier` → `harmoniser_colonnes` (alias + erreur explicite `ErreurFichier`) → doublons exacts →
   `convertir_date` / `convertir_nombre` / `_harmoniser_libelles` → exclusion des lignes incomplètes/aberrantes →
   colonnes calculées `Chiffre_Affaires`, `Cout_Total`, `Marge_Brute`.
   Chaque correction est journalisée dans `RapportQualite.journal` (n° de ligne du fichier d'origine).
   `exporter_excel()` produit `ventes_propres.xlsx` (onglets données + journal).
3. **Prévisions** — `prevoir()` : `LinearRegression` sur le CA mensuel + intervalle de prédiction à 95 %
   (Student) = scénarios prudent/optimiste. Minimum 4 mois d'historique.
4. **Graphiques** Plotly — `_mise_en_page()` applique `separators=", "` (format français).
5. **Interface** — `barre_laterale()`, `section_rapport()`, `section_kpis()`, `onglet_evolution()`,
   `onglet_previsions()`, `main()`.

## Conventions
- Colonnes attendues : `Date, Produit, Categorie, Quantite, Prix_Unitaire, Cout_Unitaire`.
- Formatage des nombres uniquement via `fr_nombre` / `fr_euros` / `fr_pct` (espace insécable, virgule décimale).
- Compatible pandas 3 (valeurs manquantes texte = NaN, pas `None`) et Streamlit ≥ 1.50 (`width="stretch"`).
