# Quantum_Amplitude_Estimation V2 
# QAE - Quantum Amplitude Estimation



# =====================================================================
# Quantum_Amplitude_Estimation_V2.py
# =====================================================================
#
# QUANTUM AMPLITUDE ESTIMATION V2
#
# Quantum Predictive Core
# 156 Unitary Quantum Memories
# Controlled Grover Evolution
# Quantum Phase Estimation
# Inverse Quantum Fourier Transform
# Cyclic Quantum Distribution
# Exact Transfer Matrix Normalization
# Exact Cyclic MAP
#
# NO CLASSICAL ML
# NO REGRESSION
# NO EM
# NO ADAM
# NO RANDOM SAMPLING
#
# LOTO 7/39
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro 16 GB RAM
#
# =====================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import random
import math
import itertools
import hashlib
import re

from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import QFT
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import Operator


random.seed(39)
np.random.seed(39)


# =====================================================================
# CSV FAJLOVI
# =====================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



# =====================================================================
# KONFIGURACIJA
# =====================================================================

N = 39
K = 7

MAX_RUN = 4

MEMORY_QUBITS = 2
PHASE_QUBITS = 6

N_CONTEXTS = 4

BASE = K / N

EPS = 1.0e-12

DETAILS = False
RUN_INTERNAL_CHECKS = True

LINE = "=" * 66

INDICES = np.arange(
    N,
    dtype=np.int64
)

CONFIGURATIONS = (
    (0.0015, 0.0070),
    (0.0030, 0.0120),
    (0.0050, 0.0190),
    (0.0080, 0.0270),
    (0.0120, 0.0390),
)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def resolve_files():

    if all(p.is_file() for p in FILES):
        return FILES

    if all(p.is_file() for p in ALTERNATIVE_FILES):
        return ALTERNATIVE_FILES

    raise FileNotFoundError(
        "Nije pronadjena kompletna grupa CSV fajlova."
    )


def load_csv(path):

    rows = []

    with path.open("r", encoding="utf-8-sig") as f:

        for line_number, line in enumerate(f, 1):

            line = line.strip().replace('"', "")

            if not line:
                continue

            parts = [
                x for x in re.split(r"[,;\s|]+", line)
                if x
            ]

            if len(parts) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: ocekujem 7 brojeva."
                )

            row = tuple(sorted(map(int, parts)))

            if len(set(row)) != K or min(row) < 1 or max(row) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: neispravna kombinacija."
                )

            rows.append(row)

    require(
        len(rows) >= 150,
        "Nedovoljno istorijskih kola."
    )

    draws = np.asarray(rows, dtype=np.int64)

    encoded = np.zeros(
        (len(draws), N),
        dtype=np.uint8
    )

    encoded[np.arange(len(draws))[:, None], draws - 1] = 1

    return encoded


def maximum_run(combination):

    longest = 0
    current = 0
    previous = -2

    for value in sorted(combination):

        current = current + 1 if value == previous + 1 else 1

        previous = value

        longest = max(longest, current)

    return longest


# =====================================================================
# KVANTNA MEMORIJA
# =====================================================================
#
# Za svaki broj postoji cetiri memorijska konteksta.
#
# Prvi bit:
#
#     prisustvo tog broja u prethodnom kolu.
#
# Drugi bit:
#
#     prisustvo levog suseda u kandidatu narednog kola.
#
# Za broj 1 levi sused je broj 39.
#
# Pri ucenju koristimo samo vec poznate prelaze.
#
# Pri predikciji oba moguca odgovora suseda
# ostaju aktivna do globalnog dekodiranja.
#
# =====================================================================

class QuantumMemory:

    def __init__(self, config):

        self.strength, self.phase = config

        self.operators = self.build_operators()

        circuit = QuantumCircuit(2)

        circuit.h(0)

        circuit.ry(
            2.0 * math.asin(math.sqrt(BASE)),
            1
        )

        circuit.cz(0, 1)

        self.initial = np.asarray(
            Statevector.from_instruction(circuit).data,
            dtype=np.complex128
        )

        self.memory = np.broadcast_to(
            self.initial,
            (N, N_CONTEXTS, 4)
        ).copy()

        self.transitions = 0

    def transition_circuit(self, context, observed):

        previous = context >> 1

        neighbor = context & 1

        signal = float(observed) - BASE

        temporal_change = float(observed - previous)

        orientation = 1.0 if neighbor else -1.0

        g = self.strength

        phase = self.phase

        circuit = QuantumCircuit(2)

        # Uvodjenje temporalne faze.

        circuit.rz(
            phase * (previous - BASE),
            0
        )

        # Kvantni upis posmatranog ishoda.

        circuit.ry(
            2.0 * g * signal,
            1
        )

        circuit.rx(
            0.71 * g * signal,
            0
        )

        # Korelacija memorijskog i izlaznog kubita.

        circuit.rxx(
            0.83 * g * signal * orientation,
            0,
            1
        )

        circuit.rzz(
            phase * temporal_change * orientation,
            0,
            1
        )

        # Nekomutirajuca zavrsna rotacija.

        circuit.ry(
            0.43 * g * signal * orientation,
            0
        )

        circuit.rz(
            0.37 * phase * signal,
            1
        )

        return circuit

    def build_operators(self):

        operators = np.empty(
            (4, 2, 4, 4),
            dtype=np.complex128
        )

        for context in range(4):

            for observed in range(2):

                circuit = self.transition_circuit(
                    context,
                    observed
                )

                operators[context, observed] = (
                    Operator(circuit).data
                )

        identity = (
            operators.conj().swapaxes(-1, -2)
            @ operators
        )

        require(
            np.allclose(
                identity,
                np.eye(4),
                atol=1.0e-10,
                rtol=0.0
            ),
            "Memorijski operator nije unitaran."
        )

        return operators

    def normalize(self):

        norms = np.sum(
            np.abs(self.memory) ** 2,
            axis=-1
        )

        require(
            np.all(np.isfinite(norms)),
            "Neispravne amplitude memorije."
        )

        require(
            np.max(np.abs(norms - 1.0)) < 1.0e-8,
            "Kvantna memorija ne cuva normu."
        )

        self.memory /= np.sqrt(norms)[..., None]

    def update(self, previous, observed):

        neighbor = np.roll(
            observed,
            1
        )

        contexts = (
            2 * previous.astype(np.int64)
            + neighbor.astype(np.int64)
        )

        current = self.memory[
            INDICES,
            contexts
        ]

        operator = self.operators[
            contexts,
            observed
        ]

        updated = np.einsum(
            "bij,bj->bi",
            operator,
            current
        )

        self.memory[
            INDICES,
            contexts
        ] = updated

        self.transitions += 1

        if self.transitions % 256 == 0:

            self.normalize()

    def fit(self, encoded, stop):

        for position in range(stop):

            self.update(
                encoded[position],
                encoded[position + 1]
            )

        self.normalize()

        require(
            self.transitions == stop,
            "Nisu obradjeni svi istorijski prelazi."
        )

        return self


# =====================================================================
# QUANTUM AMPLITUDE ESTIMATION
# =====================================================================
#
# Dva memorijska kubita.
# Sest faznih kubita.
#
# Ukupno osam kubita u QAE simulaciji.
#
# Uspesan dogadjaj:
#
#     drugi memorijski kubit je u stanju |1>.
#
# Groverov operator:
#
#     Q = (2|psi><psi| - I) S_good
#
# Procena dolazi iz raspodele faznog registra
# nakon inverzne QFT.
#
# =====================================================================

class QuantumAmplitudeEstimation:

    def __init__(self, phase_qubits):

        self.m = phase_qubits

        self.M = 1 << self.m

        self.grid = np.sin(
            np.pi * np.arange(self.M) / self.M
        ) ** 2

        self.oracle = np.diag(
            [1.0, 1.0, -1.0, -1.0]
        ).astype(np.complex128)

        self.inverse_qft = QFT(
            self.m,
            inverse=True,
            do_swaps=True
        ).to_gate()

        self.p0 = np.array(
            [[1, 0], [0, 0]],
            dtype=np.complex128
        )

        self.p1 = np.array(
            [[0, 0], [0, 1]],
            dtype=np.complex128
        )

    def build_grover(self, psi):

        reflection = (
            2.0 * np.outer(psi, psi.conj())
            - np.eye(4)
        )

        grover = reflection @ self.oracle

        require(
            np.allclose(
                grover.conj().T @ grover,
                np.eye(4),
                atol=1.0e-10,
                rtol=0.0
            ),
            "Groverov operator nije unitaran."
        )

        return grover

    def estimate(self, psi):

        psi = np.asarray(
            psi,
            dtype=np.complex128
        )

        require(
            psi.shape == (4,),
            "QAE zahteva cetiri memorijske amplitude."
        )

        norm = float(
            np.linalg.norm(psi)
        )

        require(
            abs(norm - 1.0) < 1.0e-9,
            "QAE ulaz nije normalizovan."
        )

        psi = psi / norm

        grover = self.build_grover(
            psi
        )

        total_qubits = self.m + 2

        circuit = QuantumCircuit(
            total_qubits
        )

        phase_register = list(
            range(self.m)
        )

        system_register = [
            self.m,
            self.m + 1
        ]

        circuit.initialize(
            psi,
            system_register
        )

        for qubit in phase_register:

            circuit.h(qubit)

        power = grover.copy()

        for qubit in phase_register:

            controlled = (
                np.kron(np.eye(4), self.p0)
                + np.kron(power, self.p1)
            )

            circuit.unitary(
                controlled,
                [qubit] + system_register
            )

            power = power @ power

        circuit.append(
            self.inverse_qft,
            phase_register
        )

        state = Statevector.from_instruction(
            circuit
        )

        amplitudes = np.asarray(
            state.data,
            dtype=np.complex128
        ).reshape(
            4,
            self.M
        )

        phase_distribution = np.sum(
            np.abs(amplitudes) ** 2,
            axis=0
        )

        require(
            abs(phase_distribution.sum() - 1.0) < 1.0e-8,
            "Fazna raspodela nije normalizovana."
        )

        estimate = float(
            phase_distribution @ self.grid
        )

        require(
            -1.0e-10 <= estimate <= 1.0 + 1.0e-10,
            "QAE procena izvan granica."
        )

        return float(
            np.clip(estimate, 0.0, 1.0)
        )

    def estimate_memory(self, memory):

        table = np.empty(
            (N, N_CONTEXTS),
            dtype=np.float64
        )

        for number in range(N):

            for context in range(N_CONTEXTS):

                table[number, context] = self.estimate(
                    memory[number, context]
                )

        return np.clip(
            table,
            EPS,
            1.0 - EPS
        )


# =====================================================================
# KVANTNI MODEL
# =====================================================================

def fit_model(encoded, stop, config, qae):

    memory = QuantumMemory(
        config
    )

    memory.fit(
        encoded,
        stop
    )

    table = qae.estimate_memory(
        memory.memory
    )

    return table, memory


# =====================================================================
# CIKLICNA ZAJEDNICKA RASPODELA
# =====================================================================
#
# P(x) proporcionalno:
#
# proizvod_i F_i(x_(i-1), x_i)
#
# x_0 = x_39
#
# Svaki faktor F_i potice iz QAE procene.
#
# Za svaki broj postoje dva moguca stanja
# levog suseda i dva izlazna stanja.
#
# Ciklicna zavisnost zahteva zajednicku normalizaciju.
#
# =====================================================================

def build_factors(table, previous):

    previous = np.atleast_2d(
        previous
    ).astype(np.int64)

    batch = len(previous)

    factors = np.empty(
        (batch, N, 2, 2),
        dtype=np.float64
    )

    for neighbor in (0, 1):

        contexts = (
            2 * previous + neighbor
        )

        p = table[
            INDICES[None, :],
            contexts
        ]

        factors[:, :, neighbor, 0] = 1.0 - p

        factors[:, :, neighbor, 1] = p

    require(
        np.allclose(
            factors.sum(axis=3),
            1.0,
            atol=1.0e-10,
            rtol=0.0
        ),
        "Neispravni lokalni QAE faktori."
    )

    return factors


# =====================================================================
# EXACT TRANSFER MATRIX NORMALIZATION
# =====================================================================
#
# T_i(z) =
#
#     F_i(0,0)    z F_i(0,1)
#     F_i(1,0)    z F_i(1,1)
#
# Z_k je koeficijent uz z^k u izrazu:
#
#     Tr(T_1(z) T_2(z) ... T_N(z))
#
# Trag zatvara ciklus izmedju poslednjeg i prvog broja.
#
# =====================================================================

def cycle_partition(factors, cardinality=K):

    factors = np.asarray(
        factors,
        dtype=np.float64
    )

    if factors.ndim == 3:

        factors = factors[None, :, :, :]

    batch, width, _, _ = factors.shape

    require(
        0 <= cardinality <= width,
        "Neispravan kardinalitet."
    )

    dp = np.zeros(
        (batch, cardinality + 1, 2, 2),
        dtype=np.float64
    )

    dp[:, 0, 0, 0] = 1.0
    dp[:, 0, 1, 1] = 1.0

    for position in range(width):

        updated = np.zeros_like(dp)

        for previous in (0, 1):

            p0 = factors[
                :,
                position,
                previous,
                0
            ][:, None, None]

            p1 = factors[
                :,
                position,
                previous,
                1
            ][:, None, None]

            updated[:, :, :, 0] += (
                dp[:, :, :, previous] * p0
            )

            if cardinality > 0:

                updated[:, 1:, :, 1] += (
                    dp[:, :-1, :, previous] * p1
                )

        dp = updated

    result = (
        dp[:, cardinality, 0, 0]
        + dp[:, cardinality, 1, 1]
    )

    require(
        np.all(np.isfinite(result))
        and np.all(result > 0.0),
        "Neispravna ciklicna normalizacija."
    )

    return result


# =====================================================================
# NEGATIVE LOG LIKELIHOOD
# =====================================================================

def score_model(table, encoded, start, stop):

    previous = encoded[start:stop]

    targets = encoded[
        start + 1:stop + 1
    ].astype(np.int64)

    factors = build_factors(
        table,
        previous
    )

    neighbor = np.roll(
        targets,
        1,
        axis=1
    )

    rows = np.arange(
        len(targets)
    )[:, None]

    selected = factors[
        rows,
        INDICES[None, :],
        neighbor,
        targets
    ]

    log_joint = np.log(
        selected
    ).sum(axis=1)

    normalizer = cycle_partition(
        factors
    )

    log_probability = (
        log_joint - np.log(normalizer)
    )

    require(
        np.all(np.isfinite(log_probability))
        and np.all(log_probability <= 1.0e-8),
        "Ciklicna verovatnoca nije ispravna."
    )

    return -float(log_probability.mean())


# =====================================================================
# EXACT CYCLIC MAP
# =====================================================================
#
# Dve pocetne grane:
#
#     poslednji broj nije izabran
#     poslednji broj jeste izabran
#
# Prilikom zatvaranja ciklusa poslednji odgovor
# mora odgovarati pocetnoj pretpostavci.
#
# Ogranicenje cetiri uzastopna broja odnosi se
# na numericki redosled od 1 do 39.
#
# =====================================================================

def exact_cyclic_map(factors, cardinality=K):

    width = len(factors)

    candidates = []

    for closing_bit in (0, 1):

        states = {
            (0, closing_bit, 0): (
                0.0,
                tuple()
            )
        }

        for position in range(width):

            updated = {}

            remaining = width - position - 1

            for (
                count,
                previous,
                run
            ), (
                score,
                combination
            ) in states.items():

                for bit in (0, 1):

                    if (
                        position == width - 1
                        and bit != closing_bit
                    ):
                        continue

                    new_count = count + bit

                    if new_count > cardinality:
                        continue

                    if new_count + remaining < cardinality:
                        continue

                    new_run = run + 1 if bit else 0

                    if new_run > MAX_RUN:
                        continue

                    probability = float(
                        factors[
                            position,
                            previous,
                            bit
                        ]
                    )

                    if probability <= 0.0:
                        continue

                    new_score = (
                        score + math.log(probability)
                    )

                    selected = (
                        combination + (position + 1,)
                        if bit else combination
                    )

                    key = (
                        new_count,
                        bit,
                        new_run
                    )

                    old = updated.get(key)

                    if (
                        old is None
                        or new_score > old[0]
                        or (
                            new_score == old[0]
                            and selected < old[1]
                        )
                    ):

                        updated[key] = (
                            new_score,
                            selected
                        )

            states = updated

        for (
            count,
            last,
            run
        ), result in states.items():

            if (
                count == cardinality
                and last == closing_bit
            ):

                candidates.append(result)

    require(
        bool(candidates),
        "Nema dozvoljenog ciklicnog maksimuma."
    )

    return min(
        candidates,
        key=lambda item: (
            -item[0],
            item[1]
        )
    )


# =====================================================================
# DIREKTNA VEROVATNOCA KOMBINACIJE
# =====================================================================

def direct_log_probability(factors, combination):

    width = len(factors)

    selected = np.zeros(
        width,
        dtype=np.int64
    )

    selected[
        np.asarray(combination, dtype=np.int64) - 1
    ] = 1

    previous = np.roll(
        selected,
        1
    )

    return float(
        np.log(
            factors[
                np.arange(width),
                previous,
                selected
            ]
        ).sum()
    )


# =====================================================================
# PROVERA QAE
# =====================================================================

def check_qae(qae):

    for probability in (
        0.0,
        0.5,
        1.0
    ):

        psi = np.array([
            math.sqrt(1.0 - probability),
            0.0,
            math.sqrt(probability),
            0.0
        ], dtype=np.complex128)

        actual = qae.estimate(
            psi
        )

        require(
            abs(actual - probability) < 1.0e-9,
            "QAE granicni slucaj nije ispravan."
        )

    psi = np.array([
        0.71 + 0.10j,
        0.21 - 0.07j,
        0.32 + 0.13j,
        0.17 - 0.09j
    ], dtype=np.complex128)

    psi /= np.linalg.norm(psi)

    exact = float(
        np.sum(np.abs(psi[2:]) ** 2)
    )

    estimated = qae.estimate(
        psi
    )

    require(
        abs(exact - estimated) < 0.04,
        "QAE procena previse odstupa od Bornove verovatnoce."
    )


# =====================================================================
# PROVERA KVANTNE MEMORIJE
# =====================================================================

def check_memory():

    memory = QuantumMemory(
        CONFIGURATIONS[2]
    )

    first = memory.operators[0, 1]

    second = memory.operators[0, 0]

    require(
        np.linalg.norm(
            first @ second - second @ first
        ) > 1.0e-12,
        "Istorijski operatori neocekivano komutiraju."
    )

    circuit = QuantumCircuit(2)

    circuit.initialize(
        memory.initial,
        [0, 1]
    )

    state = memory.initial.copy()

    for observed in (1, 0, 1, 1, 0):

        circuit.compose(
            memory.transition_circuit(0, observed),
            inplace=True
        )

        state = (
            memory.operators[0, observed]
            @ state
        )

    direct = Statevector.from_instruction(
        circuit
    ).data

    require(
        abs(
            abs(np.vdot(direct, state)) - 1.0
        ) < 1.0e-10,
        "Memorijska evolucija se ne slaze sa Qiskit kolom."
    )


# =====================================================================
# PROVERA HRONOLOGIJE
# =====================================================================

def check_causality():

    encoded = np.zeros(
        (32, N),
        dtype=np.uint8
    )

    for row in range(len(encoded)):

        indices = (
            np.arange(K) + row * 3
        ) % N

        encoded[row, indices] = 1

    changed = encoded.copy()

    changed[18:] = np.roll(
        changed[18:],
        shift=5,
        axis=1
    )

    config = CONFIGURATIONS[1]

    first = QuantumMemory(config).fit(
        encoded,
        17
    )

    second = QuantumMemory(config).fit(
        changed,
        17
    )

    require(
        np.allclose(
            first.memory,
            second.memory,
            atol=1.0e-12,
            rtol=0.0
        ),
        "Buduci rezultat utice na kvantnu memoriju."
    )

    initial = np.broadcast_to(
        first.initial,
        first.memory.shape
    )

    require(
        np.max(
            np.abs(first.memory - initial)
        ) > 1.0e-9,
        "Kvantna memorija ignorise istoriju."
    )


# =====================================================================
# PROVERA CIKLICNE NORMALIZACIJE I MAP
# =====================================================================

def check_distribution():

    width = 11

    cardinality = 5

    factors = np.empty(
        (width, 2, 2),
        dtype=np.float64
    )

    for position in range(width):

        for previous in (0, 1):

            p = (
                0.13
                + 0.025 * position
                + 0.09 * previous
            )

            factors[position, previous, 0] = 1.0 - p

            factors[position, previous, 1] = p

    calculated = float(
        cycle_partition(
            factors,
            cardinality
        )[0]
    )

    brute_partition = 0.0

    brute_best = -math.inf

    for combination in itertools.combinations(
        range(1, width + 1),
        cardinality
    ):

        log_mass = direct_log_probability(
            factors,
            combination
        )

        brute_partition += math.exp(
            log_mass
        )

        if maximum_run(combination) <= MAX_RUN:

            brute_best = max(
                brute_best,
                log_mass
            )

    require(
        abs(
            calculated - brute_partition
        ) < 1.0e-10,
        "Transferna normalizacija nije ispravna."
    )

    score, combination = exact_cyclic_map(
        factors,
        cardinality
    )

    require(
        abs(score - brute_best) < 1.0e-10,
        "Ciklicni MAP se ne slaze sa enumeracijom."
    )

    require(
        maximum_run(combination) <= MAX_RUN,
        "MAP ima zabranjeni niz."
    )


def check_boundary_cases():

    factors = np.full(
        (N, 2, 2),
        0.5,
        dtype=np.float64
    )

    actual = float(
        cycle_partition(factors, K)[0]
    )

    expected = (
        math.comb(N, K)
        / (2 ** N)
    )

    require(
        abs(actual - expected) < 1.0e-14,
        "Pogresna kombinatorna normalizacija."
    )

    empty = float(
        cycle_partition(factors, 0)[0]
    )

    full = float(
        cycle_partition(factors, N)[0]
    )

    require(
        abs(empty - 0.5 ** N) < 1.0e-20,
        "Neispravan nulti kardinalitet."
    )

    require(
        abs(full - 0.5 ** N) < 1.0e-20,
        "Neispravan puni kardinalitet."
    )


def internal_checks(qae):

    check_qae(qae)

    check_memory()

    check_causality()

    check_distribution()

    check_boundary_cases()


# =====================================================================
# JEDAN CSV
# =====================================================================

def process_dataset(path, qae):

    print()

    print(
        path.name,
        flush=True
    )

    encoded = load_csv(path)

    n = len(encoded) - 1

    train_end = int(n * 0.70)

    validation_end = int(n * 0.85)

    best_config = None

    best_nll = math.inf

    # =============================================================
    # 1. VALIDACIJA KVANTNE DINAMIKE
    # =============================================================

    for config in CONFIGURATIONS:

        table, memory = fit_model(
            encoded,
            train_end,
            config,
            qae
        )

        nll = score_model(
            table,
            encoded,
            train_end,
            validation_end
        )

        if nll < best_nll:

            best_nll = nll

            best_config = config

    require(
        best_config is not None,
        "Validacija nije izabrala konfiguraciju."
    )

    print(
        f"VALIDACIJA | NLL {best_nll:.8f}",
        flush=True
    )

    # =============================================================
    # 2. NEZAVISNI TEST
    # =============================================================

    test_table, test_memory = fit_model(
        encoded,
        validation_end,
        best_config,
        qae
    )

    test_nll = score_model(
        test_table,
        encoded,
        validation_end,
        n
    )

    print(
        f"TEST       | NLL {test_nll:.8f}",
        flush=True
    )

    # =============================================================
    # 3. ZAVRSNA KVANTNA MEMORIJA
    # =============================================================

    final_table, final_memory = fit_model(
        encoded,
        n,
        best_config,
        qae
    )

    require(
        final_memory.transitions == n,
        "Nisu obradjeni svi istorijski prelazi."
    )

    # =============================================================
    # 4. NEXT
    # =============================================================

    factors = build_factors(
        final_table,
        encoded[-1:]
    )[0]

    normalizer = float(
        cycle_partition(
            factors,
            K
        )[0]
    )

    score, combination = exact_cyclic_map(
        factors,
        K
    )

    require(
        len(combination) == K
        and len(set(combination)) == K
        and min(combination) >= 1
        and max(combination) <= N
        and maximum_run(combination) <= MAX_RUN,
        "Neispravna NEXT kombinacija."
    )

    direct = direct_log_probability(
        factors,
        combination
    )

    require(
        abs(score - direct) < 1.0e-9,
        "MAP i direktni proracun se ne slazu."
    )

    log_probability = (
        direct - math.log(normalizer)
    )

    require(
        log_probability <= 1.0e-9,
        "NEXT verovatnoca veca je od jedan."
    )

    print(
        "NEXT       | "
        + " ".join(f"{x:02d}" for x in combination),
        flush=True
    )

    if DETAILS:

        print(f"Istorijski prelazi: {n}")

        print(f"Broj memorija: {N * N_CONTEXTS}")

        print(f"Memorijski kubiti: {MEMORY_QUBITS}")

        print(f"Fazni kubiti: {PHASE_QUBITS}")

        print(f"Interakcija: {best_config[0]}")

        print(f"Faza: {best_config[1]}")

        print(f"Z7: {normalizer:.12e}")

        print(
            f"NEXT P: {math.exp(log_probability):.12e}"
        )

        # Kontrolno poredjenje QAE sa direktnom
        # Bornovom verovatnocom.

        exact_born = np.sum(
            np.abs(
                final_memory.memory[:, :, 2:]
            ) ** 2,
            axis=2
        )

        error = np.abs(
            exact_born - final_table
        )

        print(
            f"QAE srednja greska: {error.mean():.10f}"
        )

        print(
            f"QAE maksimalna greska: {error.max():.10f}"
        )

    data_signature = hashlib.sha256(
        encoded.tobytes()
    ).hexdigest()

    memory_signature = hashlib.sha256(
        final_memory.memory.tobytes()
    ).hexdigest()

    return (
        path,
        combination,
        factors,
        data_signature,
        memory_signature
    )


# =====================================================================
# PROVERA ISTIH NEXT REZULTATA
# =====================================================================

def verify_duplicates(results):

    for first, second in itertools.combinations(results, 2):

        if first[1] != second[1]:
            continue

        print()

        print("PROVERA ISTOG NEXT REZULTATA")

        print(first[0].name)

        print(second[0].name)

        if first[3] == second[3]:

            print("Identicni ulazni podaci.")

            continue

        if first[4] == second[4]:

            print(
                "Upozorenje: razliciti ulazi daju identicnu memoriju."
            )

            continue

        if np.allclose(
            first[2],
            second[2],
            atol=1.0e-12,
            rtol=1.0e-10
        ):

            print(
                "Upozorenje: skoro identicne QAE raspodele."
            )

            continue

        require(
            exact_cyclic_map(first[2])[1] == first[1],
            "Prvi MAP nije ponovljiv."
        )

        require(
            exact_cyclic_map(second[2])[1] == second[1],
            "Drugi MAP nije ponovljiv."
        )

        print(
            "Razlicite kvantne memorije daju isti MAP maksimum."
        )


# =====================================================================
# MAIN
# =====================================================================

def main():

    print(LINE)

    print("Quantum Amplitude Estimation V2")

    print("156 Quantum Memories | Unitary Evolution")

    print("Controlled Grover Powers | Inverse QFT")

    print("Cyclic Transfer Distribution | Exact Global MAP")

    print(LINE, flush=True)

    files = resolve_files()

    qae = QuantumAmplitudeEstimation(
        PHASE_QUBITS
    )

    if RUN_INTERNAL_CHECKS:

        internal_checks(qae)

    results = []

    for path in files:

        results.append(
            process_dataset(path, qae)
        )

    verify_duplicates(results)

    print()

    print(LINE)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Amplitude Estimation V2
156 Quantum Memories | Unitary Evolution
Controlled Grover Powers | Inverse QFT
Cyclic Transfer Distribution | Exact Global MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.54515716
TEST       | NLL 16.55014936
NEXT       | 08 11 21 23 26 29 39

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.55143705
TEST       | NLL 16.54677594
NEXT       | 08 13 23 25 33 37 39

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.54619192
TEST       | NLL 16.56677225
NEXT       | 11 23 26 29 32 34 37

==================================================================
"""



"""
Quantum Amplitude Estimation (QAE).

Kvantna procena verovatnoće određenog događaja pomoću Groverovih operatora i procene faze.

Procena zajedničke verovatnoće istorijskih obrazaca i njihovih narednih ishoda.

Komponenta	                    V1 Hybrid	                    V2 Quantum
Priprema istorijskih stanja	    Klasično statističko učenje	    Kvantna memorija
Amplitude Estimation	        Qiskit	                        Qiskit
Groverov operator	            Da	                            Da
Inverzna QFT	                Da	                            Da
Klasični ML	                    Da	                            Ne

QAE ima teorijsku prednost u broju potrebnih upita u odnosu na klasično Monte Karlo uzorkovanje. 


U oba će Qiskit izvršavati kontrolisane Groverove operacije i inverznu QFT, a procena iz faznog registra ulaziće direktno u NEXT raspodelu.


V2 Quantum ima drugačiji mehanizam učenja i dekodiranja.
- 156 nezavisnih dvokubitnih kvantnih memorija.
- Unitarna istorijska evolucija.
- QAE sa kontrolisanim Groverovim operatorima.
- Inverzna QFT.
- Ciklična zajednička raspodela svih 39 brojeva.
- Egzaktna normalizacija preko transfernih matrica.
- Ciklični globalni MAP.
Nema klasičnih ML prediktora, brojanja istorijskih učestalosti, regresije ni Adama.


V2 koristi kvantnu memoriju bez klasičnog ML-a. 
Kontrolisane potencije Groverovog operatora pripremaju se matričnim stepenovanjem za lokalnu simulaciju. 
Ova implementacija ne demonstrira računarsko ubrzanje Monte Karlo simulacije.
"""
