# Grenzen aan extra logverlies per interval bij reeksvoorspelling

[English](README.md) · [Français](README.fr.md) · **Nederlands** · [Tiếng Việt](README.vi.md)

Kim Duc Tran · Kim Phuc Tran

[Resultaten](https://kimphuctran.github.io/interval-log-loss/?lang=nl) · [Simulator](https://kimphuctran.github.io/interval-log-loss/?lang=nl#sandbox) · [Colab](https://colab.research.google.com/github/kimphuctran/interval-log-loss/blob/master/Interval_Bounds_Colab.ipynb) · [Reproductie](REPRODUCTION.md)

Een model met een lager gemiddeld verlies kan toch aan één korte passage een zeer kleine kans toekennen. Het filter begrenst het extra verlies over elk aaneengesloten interval. Een tweede budget geldt voor tokens die cijfers bevatten.

[![Qwen2.5 · GSM8K](assets/preview.png)](https://kimphuctran.github.io/interval-log-loss/?lang=nl)

## Een vastgelegde voorspelling bekijken

Bij stap 23 heeft het Bayesiaanse mengmodel sinds stap 17 een extra verlies van 5,099 nat opgebouwd. Voor het gezamenlijke filter is het maximum over intervallen die daar eindigen 0,389 nat. Dit voorbeeld heeft de grootste globale overschrijding van het mengmodel binnen een groep van 120 passages. Kies andere modellen of corpora voor de frequenties. Alle 45 samenvattingen zijn als CSV beschikbaar.

Elke combinatie van Pythia-70M, SmolLM2-135M en Qwen2.5-0.5B met WikiText-2, GSM8K-vragen en verhaalfragmenten uit LAMBADA omvat 120 passages met 32 beoordeelde doelen. Een passage telt maximaal één keer per kolom.

| Methode | Globale overschrijdingen op 1.080 passages | Cijfers op 502 |
| --- | ---: | ---: |
| Herhaling | 485 | 156 |
| Bayesiaans mengmodel | 81 | 67 |
| Temperatuurschaling | 495 | 63 |
| Radiale schaling | 0 | 0 |
| Gezamenlijk filter | 0 | 0 |

Het gezamenlijke filter verlaagt het gemiddelde verlies van het oorspronkelijke model in zeven van de negen vergelijkingen. Vijf gepaarde bootstrapintervallen blijven na de Bonferroni-correctie volledig onder nul. In [aanvullende proeven](compare/README.md) heeft de KL-projectie bij elk model een lager gemiddeld verlies maar keert ze sommige voorgestelde wijzigingen om. Het filter behoudt de richting. Een klein verschil in de eerste Qwen-batch is nog onverklaard.

## Budgetten wijzigen

[![7 → 7 → 2](assets/simulator.png)](https://kimphuctran.github.io/interval-log-loss/?lang=nl#sandbox)

Kies twee keer 7 en daarna 2. Verlies op 7 verbruikt beide budgetten. Winst op 2 maakt een deel vrij. De vijf kansen dienen ter illustratie. Voor token y is het extra verlies `ln(p(y) / q(y))`, met p als referentie en q als voorspelling. Elke groep volgt het grootste niet-negatieve extra verlies over intervallen die hier eindigen. De resterende ruimte bepaalt de ondergrenzen voor de volgende stap. Vrijgekomen kansmassa wordt evenredig verdeeld over de voorgestelde verhogingen.

De grens geldt voor logverlies bij dezelfde voorgeschiedenis. Feitelijke juistheid, rekenvaardigheid en tekstkwaliteit vallen erbuiten. Latere afkapping kan de ondergrenzen schenden.

## Lokaal uitvoeren

Open [de lokale pagina](docs/index.html) offline. Gebruik Python 3.12 in de hoofdmap om de resultaten te controleren en de gegevens opnieuw te genereren.

```bash
python -m pip install numpy pandas scipy matplotlib
python verify_all.py
python build_metrics.py
```

[NumPy](src/interval.py) · [Voorbeeld](REPRODUCTION.md#try-the-filter) · [Metingen](recorded/) · [Bootstrap](recorded/summary/bootstrap.csv) · [Temperatuur](thermal/README.md) · [Laatste woord](lastword/README.md) · [Lange reeksen](longrun/README.md)

Kim Duc Tran is eerste auteur en Kim Phuc Tran is corresponderend auteur. [Citeren](CITATION.cff)
