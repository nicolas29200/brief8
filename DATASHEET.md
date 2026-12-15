# DATASHEET FOR DATASET — Pipeline Médical Médaillon & RAG Hybride (Brief 8)

> 📌 **Document vivant (à compléter du Jour 1 jusqu'au rendu final)**  
> Conformément aux attendus **C2 (Niveau 2)** et **C3 (Niveau 3 — niveau jury)** ainsi qu'au **Règlement Européen sur l'IA (EU AI Act)**, ce document trace l'ensemble du cycle de vie de vos données : de l'audit initial Bronze jusqu'à la couche Gold PostgreSQL + `pgvector`.

---

## 1. Identification & Contexte Métier (Jour 1 — Cadrage C1)
- **Auteur(s)** : Nicolas Quéré
- **Date de création / Dernière mise à jour** : 14/12/2026
- **Finalité métier** : Préparation multi-sources (3 laboratoires européens + 3 protocoles médicaux SOP) pour un futur modèle ML de pré-triage (`alerte_clinique`) et un assistant RAG Hybride d'aide au pré-diagnostic.
- **Classification réglementaire** :
  - **RGPD** : Données de santé = données sensibles (**Article 9 RGPD**).
  - **EU AI Act** : Système d'aide au pré-diagnostic médical = **IA à Haut Risque** (supervision humaine obligatoire, non-substitution au médecin).

---

## 2. Inventaire & Audit de la Couche BRONZE (Jour 1)
> *À remplir dès l'ouverture des 3 CSV bruts et du fichier texte des protocoles.*

| Source Bronze | Format | Nb lignes / taille | Problèmes identifiés (unités, NULL, outliers, doublons, PII) |
| :--- | :--- | :--- | :--- |
| `data/bronze/files/analyses_france.csv` | CSV | 243 lignes et 12 colonnes, 17Ko | Doublons exacts : 3 ; Valeurs manquantes parmi colonnes genre, glycemie,tension_systolique et hemoglobine ; différence d'échelle avec la taille en cm et poids en kg ; des valeurs de tension systolique en cmhg ; des valeurs négatives impossibles dans certaines cols; présence de nom et prénom et nationalité et fichier_source|
| `data/bronze/files/analyses_allemagne.csv` | CSV | 243 lignes et 12 colonnes, 18Ko  | Doublons exacts : 3 ; Valeurs manquantes parmi colonnes genre, glycemie,tension_systolique et hemoglobine ; différence d'échelle avec la taille en mm et poids en g ; des valeurs négatives impossibles dans certaines cols; présence de nom et prénom et nationalité et fichier_source|
| `data/bronze/files/analyses_royaume_uni.csv` | CSV | 243 lignes et 12 colonnes, 18Ko  | Doublons exacts : 3 ; Valeurs manquantes parmi colonnes genre, glycemie,tension_systolique et hemoglobine ; différence d'échelle avec la taille en m et poids en kg ; des valeurs négatives impossibles dans certaines cols ; présence de nom et prénom et nationalité et fichier_source|
| `data/bronze/protocoles_medicaux_bruts.txt` | TXT → 3 MD | 11 Ko | RAS |

- **Distribution initiale de la variable cible `alerte_clinique`** : 21.9 % en classe  1 largement minoritaire d'où le besoin de Smote
- **Prompt utilisé pour convertir le `.txt` en 3 SOPs Markdown Bronze** : Prompt dispo dans PROMPTS_CONVERSION_SOP.md, utilisation de Claude

---

## 3. Journal des Transformations SILVER (Nettoyage, Imputation, RGPD & Fairness)
> *À remplir au fil du notebook `01_bronze_to_silver.ipynb`.*

### 3.1 Règles Qualité appliquées (d'après `SOP-MED-03`)
- **Doublons exacts supprimés** : 9
- **Conversions d'unités effectuées** :
  - Taille (`mm` / `m` → `cm`) : 423
  - Poids (`g` → `kg`) : 236
  - Tension (`cmHg` → `mmHg`) : 26
  - Glycémie (`mg/dL` éventuels → `g/L`) : 3 valeurs converties / 19 invalidées
- **Valeurs physiologiquement impossibles invalidées en `NaN`** : *(âge : 39, taille : 23, poids 18, glycémie : 19, tension : 15, hémoglobine : 13)*
- **Détection multivariée (`IsolationForest`)** : On a applique un isolationforest sur des valeurs viometriques dans le but de flaguer les anomalies, on en a detecté 22 et rajouté une col anomalie_multivariee avec la valeur 1 quand c'est une ano. Cela permet de garder également les cas extrèmes
- **Stratégie d'imputation (`KNNImputer` / `IterativeImputer` + `genre`)** : Le genre a eté récupéré via les autres visites du patient et si toujours null alors 'Inconnu' . (49 récupéré et 3 à 'Inconnu'). 
- Pour le reste on a utilisé KnnImputer pour récupérer le plus proche voisin et donc correspondre mieux à l'ensemble des données
### 3.2 Conformité RGPD, Éthique & Audit de Biais (`C2 Niv 2`)
- **Pseudonymisation** : Création de patient hash (concaténation `nom + prenom + nationalite' + un sel secret via ` à  laquelle on applique hashlib.sha256(...).hexdigest()[:16]`) puis supression des colonnes nom et prenom immédiatement
- **Traitement éthique de `nationalite`** : Elle est **exclue** des features ML et de la Vue IA, et cantonnée à `dim_laboratoires` (audit qualité technique) pour éviter un biais sur la nationalité ce qui est par ailleurs décrit dans l'article 2 du doc 2
- **Résultats de l'audit Fairness (`Fairlearn`)** :
  - Taux d'alerte clinique par `genre` (`F` vs `H`), **Disparate Impact Ratio (DIR)**: le taux des femmes est 0.19, celui des hommes 0.24 ce qui donne un dir à 0.79 et donc < à 0.80 ce qui révèle un tauf F anormalement bas
  - Impact de **SMOTE** sur le Recall de la classe minoritaire (`alerte_clinique = 1`) :
  Avec Smote on passe d'un recall de 0.42 à 0.68, donc on détecte bien mieux qu'avant au sein de la classe minoritaire.
  Un faux négatif est particulièrement dangereux en médecine, cela met la vie du patient en danger

### 3.3 Découpage des SOPs en Silver
- Nombre total de chunks générés dans `data/silver/sops_chunks.json` (par SOP), paramètres `chunk_size` / `chunk_overlap`, et métadonnées conservées (`sop_id`, `article`, `categorie`, `version`).
6 chunks par fichiers 
chunk_size = 800 et chunk_overlap=120
on a  conservé (`sop_id`, `article`, `categorie`, `version`).
---

## 4. Architecture & Justification de la Couche GOLD (Rendu Final — `C3 Niv 3`)
> *À remplir au fil du notebook `02_silver_to_gold_bdd.ipynb`.*

- **Justification du choix de stockage (`PostgreSQL + pgvector` + index HNSW)** : *(Pourquoi une base unifiée ACID + vecteurs plutôt que des fichiers plats ou une base vectorielle séparée ?)*
  - **Base unifiée ACID** : Synchronisation garantie entre données cliniques (`fact_analyses`) et métadonnées SOP (`statut`, `article_titre`). 
  - **vs base vectorielle séparée** : Pas de besoin de synchro entre deux bases différentes 
  - **Index HNSW** : Accélération de la recherche par vecteurs siomilaires

- **Schéma en Étoile retenu** :
  - `dim_patients` : 240 patients
  - `dim_laboratoires` : 3 labos
  - `fact_analyses` :  720 analyses
  - `med_sop_documents` & `med_sop_chunks` : *(18 chunks SOP / nb vecteurs 384 dim)*
- **Rôle de la Vue SQL `vw_ia_bilan_patient`** : *(Expliquer comment la vue masque les jointures du Schéma en Étoile et garantit par construction l'absence de `nom`, `prenom` et `nationalite` côté IA/RAG).*
- La vue permet de masquer toute col sensibles par construction, on enleve egalement les cles de jointures et on peut y faire apparaitre des cols de la table de fait et dimensions, et le but de la vue est de la mettre a disposition d'un RAG.
- **Limites connues & Recommandations avant mise en production** : 
-  - **Données synthétiques** : Le pipeline a été validé sur un faible échantillon de données uniquement. 
  - **Supervision médicale obligatoire** : Le système est classé IA Haut Risque (EU AI Act). Chaque alerte clinique doit être **validée par un médecin humain**. Ne jamais utiliser pour prescrire ou diagnostiquer seul.
  - **Suivi du drift** : Implémenter en Module 6 un monitoring continu de la distribution des biomarqueurs, du déséquilibre des classes, et de la performance Recall/F1. Réentraîner si dérive > 5%.
  - **Sécurité du hash** : Le sel SHA-256 utilisé pour pseudonymiser `patient_hash` doit être **chiffré et stocké hors base de données** (ex. vault Kubernetes ou variable d'environnement). Jamais en plaintext dans le code ou `docker-compose.yml`.
  - **CNIL & DPO** : Faire valider le traitement de données de santé (Art. 9 RGPD) avant production. Documenter les mesures de minimisation appliquées.