# Bornes de l’excès de perte logarithmique par intervalle en prédiction séquentielle

[English](README.md) · **Français** · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

Kim Duc Tran · Kim Phuc Tran

[Résultats](https://kimphuctran.github.io/interval-log-loss/?lang=fr) · [Simulateur](https://kimphuctran.github.io/interval-log-loss/?lang=fr#sandbox) · [Colab](https://colab.research.google.com/github/kimphuctran/interval-log-loss/blob/master/Interval_Bounds_Colab.ipynb) · [Reproduction](REPRODUCTION.md)

Un modèle peut réduire sa perte moyenne tout en attribuant une probabilité très faible à un court passage. Le filtre limite l’excès de perte cumulé sur chaque intervalle contigu et prévoit un second budget pour les jetons contenant des chiffres.

[![Qwen2.5 · GSM8K](assets/preview.png)](https://kimphuctran.github.io/interval-log-loss/?lang=fr)

## Examiner une prédiction enregistrée

À l’étape 23, le mélange bayésien cumule 5,099 nats d’excès depuis l’étape 17. Le maximum du filtre conjoint sur les intervalles se terminant à cette étape vaut 0,389 nat. Ce passage présente le plus fort excès global du mélange parmi les 120 de son groupe. Changez de corpus ou de modèle pour étudier la fréquence des dépassements. Les 45 synthèses sont exportables en CSV.

Les neuf combinaisons de Pythia-70M, SmolLM2-135M et Qwen2.5-0.5B avec WikiText-2, les questions de GSM8K et les débuts de récits de LAMBADA comprennent chacune 120 passages de 32 cibles. Un passage compte au plus une fois par colonne.

| Méthode | Dépassements globaux sur 1 080 | Chiffres sur 502 |
| --- | ---: | ---: |
| Relecture | 485 | 156 |
| Mélange bayésien | 81 | 67 |
| Réglage de température | 495 | 63 |
| Ajustement radial | 0 | 0 |
| Filtre conjoint | 0 | 0 |

Le filtre conjoint abaisse la perte moyenne du modèle initial dans sept cas sur neuf. Cinq intervalles bootstrap appariés restent strictement négatifs après correction de Bonferroni. Dans les [essais complémentaires](compare/README.md), la projection KL obtient une perte moyenne plus faible sur chaque modèle mais inverse certains changements proposés. Le filtre en conserve le sens. Un faible écart dans le premier lot Qwen reste à expliquer.

## Modifier les budgets

[![7 → 7 → 2](assets/simulator.png)](https://kimphuctran.github.io/interval-log-loss/?lang=fr#sandbox)

Sélectionnez 7 deux fois puis 2. La perte sur 7 consomme les deux budgets et le gain sur 2 en restitue une partie. Les cinq probabilités sont illustratives. Pour le jeton observé y, l’excès est `ln(p(y) / q(y))`, avec p la référence et q la prévision. Chaque groupe suit l’excès maximal positif ou nul des intervalles se terminant ici. Le solde fixe un plancher avant l’observation suivante. La masse libérée est répartie au prorata des hausses proposées.

La borne porte sur la perte à historique commun. Elle ne garantit ni les faits, ni les calculs, ni la qualité du texte généré. Une troncature ultérieure peut violer les planchers.

## Exécution locale

Ouvrez [la page locale](docs/index.html) hors ligne. Pour vérifier les résultats et reconstruire les données, utilisez Python 3.12 à la racine du dépôt.

```bash
python -m pip install numpy pandas scipy matplotlib
python verify_all.py
python build_metrics.py
```

[NumPy](src/interval.py) · [Exemple](REPRODUCTION.md#try-the-filter) · [Mesures](recorded/) · [Bootstrap](recorded/summary/bootstrap.csv) · [Température](thermal/README.md) · [Dernier mot](lastword/README.md) · [Historiques longs](longrun/README.md)

Kim Duc Tran est premier auteur et Kim Phuc Tran est l’auteur correspondant. [Citation](CITATION.cff)
