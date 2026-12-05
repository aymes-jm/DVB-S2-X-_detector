"""
Banc de test du détecteur DVB-S2 / DVB-S2X.
Exigence : 5 tests par codeur (MODCOD) pour chaque norme,
plus 5 tests par sous-famille de non-DVB-S2.
"""

import sys
import time

import numpy as np

from simulator import DVB_Simulator
from detector import DVB_Detector
from dvb_tables import (
    S2_MODCOD_TABLE, S2X_MODCOD_TABLE,
)


# ============================================================
# Paramètres du banc de test
# ============================================================

N_TESTS_PER_MODCOD = 5

# Profils de test : (snr_db, pilots, frame_type, rotation_steps, start_offset)
# 5 profils → conditions variées sans exploser le temps.
# `rotation_steps` applique une phase globale k*π/2 au signal généré :
# il couvre ainsi l'ambiguïté de phase incidente sur les 4 hypothèses.
# `start_offset` préfixe le flux par des symboles arbitraires : le fichier
# ne démarre donc pas nécessairement sur un SOF.
TEST_PROFILES = [
    (10.0, 0, 'NORMAL', 0,   0),   # très bon SNR, sans pilotes
    ( 6.0, 1, 'NORMAL', 1,  37),   # SNR nominal DVB, avec pilotes
    ( 3.0, 0, 'SHORT',  2, 101),   # SNR modéré, trame courte
    ( 0.0, 1, 'SHORT',  3,  13),   # SNR dégradé, trame courte + pilotes
    (-2.0, 0, 'NORMAL', 0,  57),   # SNR très dégradé (limite DVB-S2X)
]
assert len(TEST_PROFILES) == N_TESTS_PER_MODCOD

# Sous-familles AUTRE et leurs 5 profils
AUTRE_KINDS = ['noise', 'random_qpsk', 'broken']
# 5 tests AUTRE, avec 3 corruptions réellement non-DVB :
#   - pls_garbage      : PLS de *toutes* les trames remplacé par du bruit
#   - truncated_header : flux tronqué avant la fin de l'en-tête
#   - sof_garbage      : SOF de *toutes* les trames remplacé par du bruit
AUTRE_BROKEN_MODES = ['pls_garbage', 'truncated_header',
                      'sof_garbage', 'pls_garbage', 'truncated_header']


# ============================================================
# Jeu de test
# ============================================================

def build_test_cases(seed=42):
    """
    Retourne la liste des cas de test.
    Chaque cas = { 'label', 'kind', 'params', 'profile_idx' }.
    """
    rng = np.random.default_rng(seed)
    cases = []

    # --- DVB-S2 : 5 tests par MODCOD défini ---
    for modcod in sorted(S2_MODCOD_TABLE.keys()):
        for p_idx in range(N_TESTS_PER_MODCOD):
            snr, pilots, ftype, rot, off = TEST_PROFILES[p_idx]
            cases.append({
                'label': 'DVB-S2',
                'kind': 's2',
                'profile_idx': p_idx,
                'params': {
                    'standard': 'S2',
                    'modcod': modcod,
                    'pilots': pilots,
                    'frame_type': ftype,
                    'snr_db': snr,
                    'rotation_steps': rot,
                    'start_offset': off,
                },
            })

    # --- DVB-S2X : 5 tests par MODCOD défini ---
    for modcod in sorted(S2X_MODCOD_TABLE.keys()):
        for p_idx in range(N_TESTS_PER_MODCOD):
            snr, pilots, ftype, rot, off = TEST_PROFILES[p_idx]
            cases.append({
                'label': 'DVB-S2X',
                'kind': 's2x',
                'profile_idx': p_idx,
                'params': {
                    'standard': 'S2X',
                    'modcod': modcod,
                    'pilots': pilots,
                    'frame_type': ftype,
                    'snr_db': snr,
                    'rotation_steps': rot,
                    'start_offset': off,
                },
            })

    # --- AUTRE : 5 tests par sous-famille ---
    for kind in AUTRE_KINDS:
        for p_idx in range(N_TESTS_PER_MODCOD):
            snr, _, _, rot, off = TEST_PROFILES[p_idx]
            if kind == 'noise':
                params = {'snr_db': snr, 'rotation_steps': rot, 'start_offset': off}
            elif kind == 'random_qpsk':
                params = {'snr_db': snr, 'rotation_steps': rot, 'start_offset': off}
            else:  # broken
                # On combine un MODCOD valide, un mode de corruption,
                # et un SNR variable
                params = {
                    'standard': 'S2',
                    'modcod': [3, 6, 12, 17, 23][p_idx],
                    'pilots': p_idx % 2,
                    'snr_db': snr,
                    'rotation_steps': rot,
                    'start_offset': off,
                    'mode': AUTRE_BROKEN_MODES[p_idx],
                }
            cases.append({
                'label': 'AUTRE',
                'kind': kind,
                'profile_idx': p_idx,
                'params': params,
            })

    return cases


# ============================================================
# Génération des signaux
# ============================================================

def generate_signal(case, seed):
    kind = case['kind']
    params = case['params']
    rng = np.random.default_rng(seed)
    rotation = np.exp(
        1j * params.get('rotation_steps', 0) * np.pi / 2.0
    )
    offset = int(params.get('start_offset', 0))

    def prefix():
        """Symboles arbitraires avant le premier SOF (départ hors trame)."""
        if offset <= 0:
            return np.empty(0, dtype=complex)
        bits = rng.integers(0, 2, 2 * offset)
        sym = (1 - 2 * bits[0::2]) + 1j * (1 - 2 * bits[1::2])
        return sym / np.sqrt(2)

    if kind == 'noise':
        n = 2000
        return rotation * np.sqrt(0.5) * (
            rng.standard_normal(n) + 1j * rng.standard_normal(n)
        )

    if kind == 'random_qpsk':
        n = 2000
        bits = rng.integers(0, 2, 2 * n)
        sym = (1 - 2 * bits[0::2]) + 1j * (1 - 2 * bits[1::2])
        return rotation * sym / np.sqrt(2)

    if kind in ('s2', 's2x'):
        standard = params['standard']
        frame_type = params['frame_type']
        # Pour DVB-S2X, le type de FECFRAME est imposé par la Table 17a.
        if standard == 'S2X':
            frame_type = S2X_MODCOD_TABLE[params['modcod']][2]
        sim = DVB_Simulator(
            sps=1, snr_db=params['snr_db'], seed=seed
        )
        stream = sim.generate_stream(
            n_frames=3,
            standard=standard,
            modcod=params['modcod'],
            pilots=params['pilots'],
            frame_type=frame_type,
        )
        return np.concatenate([prefix(), rotation * stream])

    if kind == 'broken':
        sim = DVB_Simulator(
            sps=1, snr_db=params['snr_db'], seed=seed
        )
        # On génère chaque trame séparément pour pouvoir corrompre
        # l'en-tête de *toutes* les trames, et pas seulement la première.
        frames = [
            sim.generate_frame(
                standard=params['standard'],
                modcod=params['modcod'],
                pilots=params['pilots'],
                frame_type='NORMAL',
            )
            for _ in range(3)
        ]
        mode = params['mode']
        if mode == 'truncated_header':
            return np.concatenate(
                [prefix(), rotation * frames[0][:50]]
            )

        if mode == 'pls_garbage':
            for frame in frames:
                frame[26:90] = (
                    rng.standard_normal(64)
                    + 1j * rng.standard_normal(64)
                ) / np.sqrt(2)
        elif mode == 'sof_garbage':
            for frame in frames:
                frame[0:26] = (
                    rng.standard_normal(26)
                    + 1j * rng.standard_normal(26)
                ) / np.sqrt(2)
        else:
            raise ValueError(f"mode de corruption inconnu : {mode}")
        return np.concatenate([prefix(), rotation * np.concatenate(frames)])

    raise ValueError(f"kind inconnu : {kind}")


# ============================================================
# Matrice de confusion et métriques
# ============================================================

def compute_confusion(results):
    classes = ['DVB-S2', 'DVB-S2X', 'AUTRE']
    cm = {c: {c2: 0 for c2 in classes} for c in classes}
    for r in results:
        cm[r['true']][r['pred']] += 1
    return classes, cm


def compute_metrics(classes, cm):
    metrics = {}
    total = sum(cm[c][c2] for c in classes for c2 in classes)
    correct = sum(cm[c][c] for c in classes)
    for c in classes:
        tp = cm[c][c]
        fp = sum(cm[c2][c] for c2 in classes if c2 != c)
        fn = sum(cm[c][c2] for c2 in classes if c2 != c)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        metrics[c] = {
            'precision': precision, 'recall': recall,
            'f1': f1, 'support': tp + fn,
        }
    metrics['accuracy'] = correct / total if total > 0 else 0.0
    return metrics


# ============================================================
# Affichage
# ============================================================

def print_confusion_matrix(classes, cm):
    print("\n=== Matrice de confusion (lignes = vérité, colonnes = détecté) ===")
    header = f"{'':15}" + "".join(f"{c:>12}" for c in classes) + f"{'Total':>10}"
    print(header)
    print("-" * len(header))
    for c in classes:
        row = f"{c:15}" + "".join(f"{cm[c][c2]:>12}" for c2 in classes)
        row += f"{sum(cm[c][c2] for c2 in classes):>10}"
        print(row)
    print("-" * len(header))
    footer = f"{'Total':15}"
    for c2 in classes:
        footer += f"{sum(cm[c][c2] for c in classes):>12}"
    footer += f"{sum(sum(cm[c][c2] for c2 in classes) for c in classes):>10}"
    print(footer)


def print_metrics(classes, metrics):
    print("\n=== Métriques par classe ===")
    header = f"{'Classe':15}{'Précision':>12}{'Rappel':>12}{'F1':>12}{'Support':>10}"
    print(header)
    print("-" * len(header))
    for c in classes:
        m = metrics[c]
        print(f"{c:15}{m['precision']:>12.3f}{m['recall']:>12.3f}"
              f"{m['f1']:>12.3f}{m['support']:>10}")
    print("-" * len(header))
    print(f"{'Accuracy globale':15}{metrics['accuracy']:>12.3f}")


def print_modcod_breakdown(results):
    """Pour chaque MODCOD attendu, combien de fois le MODCOD exact est identifié."""
    from collections import defaultdict
    stats = defaultdict(lambda: {'ok': 0, 'std_ok_modcod_ko': 0, 'total': 0})
    for r in results:
        if r['true'] == 'AUTRE':
            continue
        key = (r['true'], r['params']['modcod'])
        stats[key]['total'] += 1
        if r['pred'] == r['true']:
            if r['modcod'] == r['expected_modcod_name']:
                stats[key]['ok'] += 1
            else:
                stats[key]['std_ok_modcod_ko'] += 1

    print("\n=== Identification du MODCOD (par codeur, sur cas DVB corrects) ===")
    header = f"{'Norme':10}{'MODCOD':>8}{'Attendu':30}{'OK':>5}{'Std/MOD KO':>12}{'Total':>8}"
    print(header)
    print("-" * len(header))
    for (std, modcod), s in sorted(stats.items()):
        table = S2_MODCOD_TABLE if std == 'DVB-S2' else S2X_MODCOD_TABLE
        name = table.get(modcod, ("?",))[0]
        print(f"{std:10}{modcod:>8}{name[:30]:30}"
              f"{s['ok']:>5}{s['std_ok_modcod_ko']:>12}{s['total']:>8}")


def print_pilots_summary(results):
    """Vérifie le flag pilotes retourné par le détecteur."""
    total = 0
    ok = 0
    for r in results:
        if r['true'] == 'AUTRE' or r['pred'] == 'AUTRE':
            continue
        total += 1
        if r['pilots_flag'] == bool(r['params']['pilots']):
            ok += 1
    if total:
        print(f"\n=== Flag pilotes ===\n"
              f"Corrects : {ok}/{total} ({100.0 * ok / total:.1f} %)")


# ============================================================
# Programme principal
# ============================================================

def run_tests(save_csv=None, verbose=True):
    cases = build_test_cases(seed=42)
    detector = DVB_Detector(pfa=1e-6)

    results = []
    t0 = time.time()

    for idx, case in enumerate(cases):
        iq = generate_signal(case, seed=10000 + idx)

        expected_modcod_name = None
        if case['kind'] == 's2':
            expected_modcod_name = S2_MODCOD_TABLE.get(
                case['params']['modcod'], (None,))[0]
        elif case['kind'] == 's2x':
            expected_modcod_name = S2X_MODCOD_TABLE.get(
                case['params']['modcod'], (None,))[0]

        pred, modcod_info, pilots_flag, debug = detector.detect(
            iq_complex=iq
        )

        results.append({
            'idx': idx,
            'true': case['label'],
            'pred': pred,
            'modcod': modcod_info,
            'pilots_flag': pilots_flag,
            'expected_modcod_name': expected_modcod_name,
            'params': case['params'],
            'kind': case['kind'],
        })

        if verbose:
            status = "OK " if pred == case['label'] else "KO "
            print(f"[{idx:03d}] {status} attendu={case['label']:8s} "
                  f"détecté={pred:8s} modcod={modcod_info} "
                  f"(kind={case['kind']}, "
                  f"modcod_val={case['params'].get('modcod')}, "
                  f"snr={case['params'].get('snr_db')}, "
                  f"pilots={case['params'].get('pilots')}, "
                  f"ftype={case['params'].get('frame_type', '-')})")

    elapsed = time.time() - t0

    classes, cm = compute_confusion(results)
    metrics = compute_metrics(classes, cm)

    print_confusion_matrix(classes, cm)
    print_metrics(classes, metrics)
    print_modcod_breakdown(results)
    print_pilots_summary(results)
    print(f"\nDurée totale : {elapsed:.2f} s pour {len(cases)} cas "
          f"({1000 * elapsed / len(cases):.1f} ms/cas)")

    if save_csv:
        save_results_csv(save_csv, classes, cm, metrics, results)
        print(f"\nRésultats exportés : {save_csv}")

    return results, classes, cm, metrics


def save_results_csv(path, classes, cm, metrics, results):
    with open(path, 'w', encoding='utf-8') as f:
        f.write("# Matrice de confusion\n")
        f.write("verite\\detecte," + ",".join(classes) + "\n")
        for c in classes:
            f.write(c + "," + ",".join(str(cm[c][c2]) for c2 in classes) + "\n")
        f.write("\n# Métriques\n")
        f.write("classe,precision,rappel,f1,support\n")
        for c in classes:
            m = metrics[c]
            f.write(f"{c},{m['precision']:.4f},{m['recall']:.4f},"
                    f"{m['f1']:.4f},{m['support']}\n")
        f.write(f"accuracy,,,,{metrics['accuracy']:.4f}\n")
        f.write("\n# Détails par cas\n")
        f.write("idx,verite,detecte,modcod,modcod_attendu,"
                "pilotes,pilotes_attendus,kind,"
                "snr_db,frame_type,modcod_val\n")
        for r in results:
            p = r['params']
            f.write(f"{r['idx']},{r['true']},{r['pred']},"
                    f"{r['modcod']},{r['expected_modcod_name']},"
                    f"{r['pilots_flag']},{bool(p.get('pilots', False))},"
                    f"{r['kind']},{p.get('snr_db','')},"
                    f"{p.get('frame_type','')},{p.get('modcod','')}\n")


if __name__ == "__main__":
    csv_out = sys.argv[1] if len(sys.argv) > 1 else None
    run_tests(save_csv=csv_out, verbose=True)
