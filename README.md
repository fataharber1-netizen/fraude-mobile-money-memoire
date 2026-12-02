# fraude-mobile-money-memoire
# Détection de la fraude au Mobile Money par apprentissage automatique

Code associé au mémoire de Master 2 Data Science de **Fata Djiteye**
(Université Internationale d'Excellence, UIE, 2026) :
*« Détection de la fraude au Mobile Money par apprentissage automatique :
étude comparative sur données déséquilibrées dans le contexte ouest-africain »*.

## Contenu du dépôt

| Fichier  | Rôle |
|----------|------|
| `sim.py` | Simule 298 193 transactions Mobile Money sur 90 jours (20 000 clients, 600 agents, 250 comptes « mules ») avec trois typologies de fraude : prise de contrôle de compte, ingénierie sociale, fraude via agent. Calcule les variables comportementales (vélocité, nouveau bénéficiaire, changement d'appareil, ancienneté du destinataire). Produit `transactions_simulees.csv`. |
| `exp.py` | Découpage chronologique (apprentissage / validation / test), entraînement et comparaison de cinq modèles (régression logistique, forêt aléatoire, gradient boosting, forêt aléatoire avec sous-échantillonnage, Isolation Forest), étude d'ablation, importance par permutation, évaluation financière. Produit `results.json`, `results.csv` et les figures. |

## Important : données simulées

Les données sont **entièrement simulées**. Aucune donnée réelle d'opérateur
ou de client n'est utilisée. Les résultats ne préjugent pas des performances
sur des transactions réelles. Le jeu de données n'est pas fourni : il est
régénéré par `sim.py` (graine aléatoire fixée, résultats reproductibles).

## Installation

Python 3.10 ou plus récent, puis :

```
pip install numpy pandas scikit-learn matplotlib
```

## Utilisation

```
mkdir fig          # dossier des figures
python sim.py      # génère transactions_simulees.csv
python exp.py      # entraîne, évalue, écrit results.* et fig/*.png
```

L'exécution complète prend quelques minutes.

## Résultats principaux (jeu de test, 30 derniers jours)

| Modèle | PR-AUC |
|--------|--------|
| Gradient boosting | 0,802 |
| Forêt aléatoire | 0,799 |
| Forêt aléatoire + sous-échantillonnage | 0,795 |
| Régression logistique | 0,723 |
| Isolation Forest (non supervisé) | 0,534 |

Sans les variables comportementales, la PR-AUC du gradient boosting tombe à 0,353.

## Référence

F. Djiteye, « Code source du simulateur de transactions Mobile Money et des
expérimentations de détection de fraude », Université Internationale
d'Excellence, 2026.
