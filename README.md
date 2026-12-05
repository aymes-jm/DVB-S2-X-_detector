# Détecteur DVB-S2 / DVB-S2X

Détecteur d'en-tête PL (SOF + PLS) pour flux IQ DVB-S2 et DVB-S2X, avec
simulateur de trames et banc de test.

Le détecteur lit uniquement l'en-tête de 90 symboles : il identifie la norme
(DVB-S2 ou DVB-S2X), le MODCOD (via le code PLS) et la présence de pilotes.
Il ne démodule pas la charge utile.

## Conformité

Les tables et primitives suivent les normes :

- **ETSI EN 302 307-1** : SOF (`0x18D2E82`), séquence de scrambling PLS,
  matrices de Reed-Muller `RM(32,6)`, tables MODCOD DVB-S2.
- **ETSI EN 302 307-2** : code PLS `(64,8)` DVB-S2X, matrice
  `RM(32,7)` (avec `0x90AC2DDD`), Table 17a des MODCOD S2X, saut de phase
  π/2 du PLS lorsque `b0 = 1`.

Le PLS est décodé en souple (corrélation avec les mots de code, sans
décisions dures). La modulation π/2-BPSK suit la règle officielle, y compris
le saut de phase π/2 des MODCOD S2X (`b0 = 1`).

## Fichiers

| Fichier | Rôle |
|---|---|
| `dvb_tables.py` | Tables officielles, encodage PLS, longueurs de trame, helpers π/2-BPSK |
| `simulator.py` | Générateur de symboles IQ synchronisés (trames, pilotes, bruit) |
| `detector.py` | Détection SOF + PLS, gestion de l'ambiguïté de phase |
| `test_bench.py` | Banc de test : 3 cas par classe, matrice de confusion 84×84 |

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dépendances : `numpy`, `scipy`.

## Utilisation rapide

```python
from simulator import DVB_Simulator
from detector import DVB_Detector

# Flux DVB-S2X, QPSK 11/20, avec pilotes, 3 trames, SNR 8 dB
sim = DVB_Simulator(snr_db=8.0, seed=1)
iq = sim.generate_stream(
    n_frames=3,
    standard="S2X",
    modcod=136,          # valeur PLS officielle, pilotes exclus
    pilots=1,
    frame_type="NORMAL",
)

det = DVB_Detector(pfa=1e-6)
standard, modcod, pilots, debug = det.detect(iq_complex=iq)

print(standard)   # "DVB-S2X"
print(modcod)     # "QPSK 11/20"
print(pilots)     # True
print(debug["best"])
```

### Signature de `detect()`

```python
standard, modcod, pilots, debug = detector.detect(
    iq_float32_bytes=None,   # bytes float32 entrelacé I,Q,I,Q,... (little-endian)
    iq_complex=None,         # ou tableau numpy complexe
)
```

| Retour | Type | Description |
|---|---|---|
| `standard` | `str` | `"DVB-S2"`, `"DVB-S2X"` ou `"AUTRE"` |
| `modcod` | `str \| None` | Nom canonique du MODCOD, `None` si non détecté |
| `pilots` | `bool \| None` | `True`/`False` selon la présence de pilotes, `None` si aucun en-tête valide |
| `debug` | `dict` | Candidats SOF, métriques PLS, longueur de trame, rotation de phase, etc. |

Les symboles sont supposés à l'instant de décision (1 échantillon/symbole).

## Hypothèses de détection

- **Départ arbitraire** : le flux peut commencer n'importe où, pas
  nécessairement sur un SOF. Le détecteur balaie tout le flux et examine les
  pics de corrélation SOF.
- **Ambiguïté de phase `k·π/2`** : la phase absolue est estimée sur le pic
  SOF, quantifiée sur les quatre hypothèses `0, π/2, π, 3π/2`, puis utilisée
  pour dé-rotationner le PLS. C'est indispensable car les codes PLS sont
  invariants par complémentation : une rotation de π transforme un mot de
  code valide en un autre. Seul le SOF lève cette ambiguïté.
- **Saut de phase S2X** : pour les MODCOD S2X (`b0 = 1`), le PLS est tourné
  de π/2 par rapport au SOF, conformément à la norme.
- **Décision** : le PLS est validé par une métrique de corrélation souple
  normalisée. Si le pic SOF est sous le seuil de fausse alarme, une métrique
  PLS plus élevée est exigée.

## Banc de test

```bash
python3 test_bench.py                     # affichage détaillé
python3 test_bench.py resultats.csv       # + export CSV
```

Le banc couvre :

- **une classe par codeur** : 28 MODCOD DVB-S2 + 55 valeurs PLS DVB-S2X
  (normales ou courtes) + la classe `AUTRE`, soit 84 classes ;
- **3 tests par classe**, soit 252 cas au total ;
- des SNR de test réglables via la variable globale `TEST_SNR_DB` en tête de
  `test_bench.py` ;
- des rotations globales `k·π/2` et des départs hors SOF ;
- une matrice de confusion complète 84×84 (lignes = vérité, colonnes =
  détecté), affichée dans le terminal et exportable en CSV ;
- les confusions hors diagonale, le bilan par classe, les métriques par
  norme et la validité du flag pilotes.

La classe `AUTRE` regroupe le bruit, le QPSK aléatoire et un flux corrompu
(PLS bruité, SOF bruité, en-tête tronqué).

Résultat attendu : `Accuracy globale 1.000`, `84/84` classes parfaitement
identifiées et `Flag pilotes : 100 %`.

Le CSV contient la matrice complète, sa légende, le bilan par norme et le
détail de chaque cas.

## Limites

- Le simulateur fournit directement des symboles synchronisés à
  1 échantillon/symbole, déjà filtrés en émission et en réception (Tx/Rx) :
  il ne modélise ni sur-échantillonnage ni filtrage SRRC.
- La charge utile est générée comme une constellation PSK du bon ordre : seul
  l'en-tête porte l'information analysée.
- Les trames VL-SNR DVB-S2X (PLS 129/131) ne sont pas couvertes.
