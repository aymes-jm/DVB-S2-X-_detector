"""
Simulateur de flux DVB-S2 / DVB-S2X.

Produit un flux IQ complexe (ou float32 entrelacé) à un échantillon par
symbole (sps=1), ou sur-échantillonné et filtré SRRC si sps > 1.
Le détecteur, lui, travaille à l'instant de décision (sps = 1).
"""

import numpy as np
from scipy import signal

from dvb_tables import (
    FEC_LEN_NORMAL, FEC_LEN_SHORT, SLOT_LEN, PILOT_BLOCK,
    S2_MODCOD_TABLE, S2X_MODCOD_TABLE,
    frame_length, modulate_plheader,
)

PILOT_SYMBOL = (1.0 + 1.0j) / np.sqrt(2.0)


class DVB_Simulator:
    def __init__(self, sps=1, rolloff=0.35, snr_db=5.0, seed=None):
        """
        sps      : échantillons par symbole (1 = symbole déjà à l'instant
                   de décision, cas utilisé par le détecteur)
        rolloff  : facteur de rolloff SRRC (utilisé seulement si sps > 1)
        snr_db   : SNR par symbole
        """
        if sps < 1:
            raise ValueError("sps doit être >= 1")
        self.sps = int(sps)
        self.rolloff = float(rolloff)
        self.snr_db = float(snr_db)
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------
    # Paramètres de trame
    # ------------------------------------------------------------
    def _fec_type(self, standard, modcod, frame_type):
        if standard.upper() in ("S2X", "DVB-S2X"):
            return S2X_MODCOD_TABLE[modcod][2]
        return "SHORT" if str(frame_type).upper().startswith("SHORT") else "NORMAL"

    def _bits_per_symbol(self, standard, modcod):
        table = (
            S2_MODCOD_TABLE if standard.upper() in ("S2", "DVB-S2")
            else S2X_MODCOD_TABLE
        )
        if modcod not in table:
            raise ValueError(f"MODCOD inconnu : {standard} {modcod}")
        return table[modcod][1]

    # ------------------------------------------------------------
    # Payload
    # ------------------------------------------------------------
    def _random_symbols(self, n_symbols, bits_per_symbol):
        """
        Symboles de payload à puissance unitaire.

        Le payload n'est pas analysé par le détecteur (seul l'en-tête
        porte l'information). On utilise une constellation PSK du bon
        ordre pour respecter le nombre de bits par symbole et la puissance.
        """
        order = 1 << int(bits_per_symbol)
        idx = self.rng.integers(0, order, size=n_symbols)
        return np.exp(1j * 2.0 * np.pi * idx / order)

    def _build_payload(self, n_slots, bits_per_symbol, pilots):
        """Construit les slots de données et insère les blocs de pilotes."""
        parts = []
        for slot in range(n_slots):
            parts.append(self._random_symbols(SLOT_LEN, bits_per_symbol))
            # Pilote après chaque groupe de 16 slots, sauf s'il coïncide
            # avec le SOF suivant (fin de trame).
            if pilots and (slot + 1) % 16 == 0 and (slot + 1) < n_slots:
                parts.append(np.full(PILOT_BLOCK, PILOT_SYMBOL, dtype=complex))
        return np.concatenate(parts)

    # ------------------------------------------------------------
    # Génération d'une trame
    # ------------------------------------------------------------
    def generate_frame(self, standard='S2', modcod=0, pilots=0,
                       frame_type='NORMAL'):
        """
        Génère une PLFRAME complète (en-tête + payload + pilotes),
        bruitée, à un échantillon par symbole.
        """
        standard = standard.upper()
        fec_type = self._fec_type(standard, modcod, frame_type)
        fec_bits = (
            FEC_LEN_SHORT if fec_type.startswith("SHORT") else FEC_LEN_NORMAL
        )
        bps = self._bits_per_symbol(standard, modcod)

        n_slots = int(np.ceil(fec_bits / (SLOT_LEN * float(bps))))
        short = 1 if fec_type.startswith("SHORT") else 0

        header, _ = modulate_plheader(
            standard, modcod, short=short, pilots=pilots
        )
        payload = self._build_payload(n_slots, bps, pilots)
        frame = np.concatenate([header, payload])

        expected = frame_length(standard, modcod, pilots, fec_type)
        assert len(frame) == expected, (
            f"longueur de trame incohérente : {len(frame)} != {expected}"
        )
        return self._add_noise(frame)

    # ------------------------------------------------------------
    # Bruit et filtrage
    # ------------------------------------------------------------
    def _add_noise(self, symbols):
        sig_power = float(np.mean(np.abs(symbols) ** 2))
        noise_power = sig_power / (10.0 ** (self.snr_db / 10.0))
        noise = np.sqrt(noise_power / 2.0) * (
            self.rng.standard_normal(len(symbols))
            + 1j * self.rng.standard_normal(len(symbols))
        )
        return symbols + noise

    def _srrc_filter(self):
        """Filtre SRRC normalisé en énergie."""
        n_taps = 10 * self.sps + 1
        t = np.arange(-(n_taps // 2), n_taps // 2 + 1) / float(self.sps)
        beta = self.rolloff
        h = np.zeros_like(t)
        for i, ti in enumerate(t):
            if abs(ti) < 1e-9:
                h[i] = 1.0 - beta + 4.0 * beta / np.pi
            elif beta > 0 and abs(abs(ti) - 1.0 / (4.0 * beta)) < 1e-9:
                h[i] = (beta / np.sqrt(2.0)) * (
                    (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
                    + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
                )
            else:
                num = (
                    np.sin(np.pi * ti * (1.0 - beta))
                    + 4.0 * beta * ti * np.cos(np.pi * ti * (1.0 + beta))
                )
                den = np.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
                h[i] = num / den
        h /= np.sqrt(np.sum(h ** 2))
        return h

    def _pulse_shape(self, symbols):
        if self.sps <= 1:
            return symbols
        upsampled = np.zeros(len(symbols) * self.sps, dtype=complex)
        upsampled[::self.sps] = symbols
        return signal.convolve(upsampled, self._srrc_filter(), mode="same")

    # ------------------------------------------------------------
    # Flux
    # ------------------------------------------------------------
    def generate_stream(self, n_frames=3, standard='S2', modcod=0,
                        pilots=0, frame_type='NORMAL'):
        """Génère un flux de n_frames trames consécutives."""
        frames = [
            self.generate_frame(standard, modcod, pilots, frame_type)
            for _ in range(n_frames)
        ]
        return self._pulse_shape(np.concatenate(frames))

    def to_binary(self, symbols):
        """Convertit en float32 entrelacé little-endian (I,Q,I,Q,...)."""
        interleaved = np.empty(2 * len(symbols), dtype="<f4")
        interleaved[0::2] = np.real(symbols)
        interleaved[1::2] = np.imag(symbols)
        return interleaved.tobytes()
