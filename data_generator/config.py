"""
ForexGuard: Global Configuration & Calibration Knobs.

All tunable parameters for the synthetic data generator live here.
Changing these values adjusts population mix, anomaly rates, and simulation behavior
without touching any other module.
"""

from enum import Enum
from datetime import datetime, timezone

#
# Reproducibility
#
SEED = 42

#
# Simulation Window
#
SIM_DAYS = 30
START_DATE = datetime(2024, 1, 1, tzinfo=timezone.utc)

#
# Population
#
NUM_USERS = 700
ANOMALOUS_USER_FRACTION = 0.08  # ~55 users
HARD_NEGATIVE_USER_FRACTION = 0.05  # ~35 users

#
# Contamination Targets
#
TARGET_ANOMALY_EVENT_RATE_MIN = 0.04
TARGET_ANOMALY_EVENT_RATE_MAX = 0.12

#
# Persona Definitions
#


class Persona(Enum):
    RETAIL = "retail"
    INSTITUTIONAL = "institutional"
    CASUAL = "casual"
    SCALPER = "scalper"
    SWING = "swing"


# Population share per persona
PERSONA_MIX = {
    Persona.RETAIL: 0.35,
    Persona.INSTITUTIONAL: 0.10,
    Persona.CASUAL: 0.30,
    Persona.SCALPER: 0.10,
    Persona.SWING: 0.15,
}

# Mean events per user per day (before regime multiplier)
PERSONA_DAILY_RATES = {
    Persona.RETAIL: 1.8,
    Persona.INSTITUTIONAL: 2.4,
    Persona.CASUAL: 0.6,
    Persona.SCALPER: 3.0,
    Persona.SWING: 0.9,
}

# Sessions per day range (min, max)
PERSONA_SESSION_RANGE = {
    Persona.RETAIL: (0, 2),
    Persona.INSTITUTIONAL: (0, 3),
    Persona.CASUAL: (0, 1),
    Persona.SCALPER: (1, 3),
    Persona.SWING: (0, 1),
}

# Typical active hours (UTC): used for session start time weighting
PERSONA_ACTIVE_HOURS = {
    Persona.RETAIL: (8, 20),
    Persona.INSTITUTIONAL: (7, 18),
    Persona.CASUAL: (17, 23),
    Persona.SCALPER: (8, 22),
    Persona.SWING: (9, 17),
}

# Mean events per session
PERSONA_EVENTS_PER_SESSION = {
    Persona.RETAIL: 2.5,
    Persona.INSTITUTIONAL: 3.0,
    Persona.CASUAL: 1.5,
    Persona.SCALPER: 4.0,
    Persona.SWING: 2.0,
}

# Inter-event delay within session (seconds): (mean, std)
PERSONA_INTER_EVENT_DELAY = {
    Persona.RETAIL: (120, 60),  # ~2 min avg
    Persona.INSTITUTIONAL: (90, 45),  # ~1.5 min avg
    Persona.CASUAL: (180, 90),  # ~3 min avg
    Persona.SCALPER: (30, 15),  # ~30s avg
    Persona.SWING: (300, 150),  # ~5 min avg
}

#
# Financial Parameters
#

# Deposit amounts (min, max) in USD
PERSONA_DEPOSIT_RANGE = {
    Persona.RETAIL: (100, 5_000),
    Persona.INSTITUTIONAL: (10_000, 500_000),
    Persona.CASUAL: (50, 1_000),
    Persona.SCALPER: (500, 10_000),
    Persona.SWING: (1_000, 50_000),
}

# Withdrawal amounts as fraction of balance (min, max)
PERSONA_WITHDRAWAL_FRACTION = {
    Persona.RETAIL: (0.05, 0.40),
    Persona.INSTITUTIONAL: (0.05, 0.30),
    Persona.CASUAL: (0.10, 0.60),
    Persona.SCALPER: (0.05, 0.25),
    Persona.SWING: (0.10, 0.50),
}

# Trade lot sizes (min, max) in standard lots
PERSONA_LOT_SIZE_RANGE = {
    Persona.RETAIL: (0.01, 1.0),
    Persona.INSTITUTIONAL: (1.0, 50.0),
    Persona.CASUAL: (0.01, 0.10),
    Persona.SCALPER: (0.10, 2.0),
    Persona.SWING: (0.50, 5.0),
}

# Preferred instruments per persona (draw from these with higher probability)
PERSONA_PREFERRED_INSTRUMENTS = {
    Persona.RETAIL: ["EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD"],
    Persona.INSTITUTIONAL: ["EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF"],
    Persona.CASUAL: ["EUR/USD", "GBP/USD"],
    Persona.SCALPER: ["EUR/USD", "GBP/USD", "USD/JPY", "EUR/GBP", "GBP/JPY"],
    Persona.SWING: ["EUR/USD", "GBP/USD", "AUD/USD", "NZD/USD", "USD/CAD"],
}

#
# Instruments
#
ALL_INSTRUMENTS = [
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "USD/CHF",
    "AUD/USD",
    "NZD/USD",
    "USD/CAD",
    "EUR/GBP",
    "EUR/JPY",
    "GBP/JPY",
    "AUD/JPY",
    "EUR/AUD",
    "EUR/CAD",
    "GBP/AUD",
    "GBP/CAD",
    "USD/TRY",
    "USD/ZAR",
    "USD/MXN",  # exotics
]

CURRENCIES = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD"]

#
# Regime Multipliers (day-level)
#


class Regime(Enum):
    ACTIVE = "active"
    LIGHT = "light"
    DORMANT = "dormant"


# Probability weights for regime selection on a given day
REGIME_WEIGHTS = {
    Regime.ACTIVE: 0.45,
    Regime.LIGHT: 0.30,
    Regime.DORMANT: 0.25,
}

# Multiplier on daily event rate per regime
REGIME_MULTIPLIERS = {
    Regime.ACTIVE: 1.1,
    Regime.LIGHT: 0.6,
    Regime.DORMANT: 0.0,
}

#
# Anomaly Archetype Definitions
#


class AnomalyArchetype(Enum):
    IP_HOPPER = "ip_hopper"
    HIT_AND_RUN = "hit_and_run"
    VOLUME_SPIKER = "volume_spiker"
    STRUCTURER = "structurer"
    BOT_BEHAVIOR = "bot_behavior"
    COLLUSION_RING = "collusion_ring"
    BRUTE_FORCER = "brute_forcer"
    DORMANT_AWAKENER = "dormant_awakener"
    BONUS_ABUSER = "bonus_abuser"
    LATENCY_ARB = "latency_arb"


# Allocation: (count, activation_day_start, activation_day_end, mild_fraction)
ANOMALY_ALLOCATION = {
    AnomalyArchetype.IP_HOPPER: (8, 10, 25, 0.50),
    AnomalyArchetype.HIT_AND_RUN: (7, 15, 20, 0.43),
    AnomalyArchetype.VOLUME_SPIKER: (7, 18, 22, 0.43),
    AnomalyArchetype.STRUCTURER: (5, 8, 28, 0.40),
    AnomalyArchetype.BOT_BEHAVIOR: (4, 12, 20, 0.25),
    AnomalyArchetype.COLLUSION_RING: (6, 14, 24, 0.50),  # 2 rings  3 users
    AnomalyArchetype.BRUTE_FORCER: (5, 10, 18, 0.40),
    AnomalyArchetype.DORMANT_AWAKENER: (5, 25, 28, 0.40),  # dormant days 1-24
    AnomalyArchetype.BONUS_ABUSER: (4, 12, 22, 0.25),
    AnomalyArchetype.LATENCY_ARB: (4, 10, 28, 0.25),
}

#
# Markov Transition Matrices
#
# States: trade, deposit, withdrawal, kyc_change, profile_update,
#         support_ticket, document_upload, browse, logout
# First event of session is always "login"  then transition from here.
# Probabilities per persona for next event given current state.

EVENT_TYPES = [
    "login",
    "logout",
    "trade",
    "deposit",
    "withdrawal",
    "kyc_change",
    "profile_update",
    "support_ticket",
    "document_upload",
    "browse",
    "failed_login",
]

# Reduced set of states the Markov chain transitions between
# (login is always first, logout is terminal)
MARKOV_STATES = [
    "trade",
    "deposit",
    "withdrawal",
    "kyc_change",
    "profile_update",
    "support_ticket",
    "browse",
]

# Post-login initial state probabilities per persona
INITIAL_STATE_PROBS = {
    Persona.RETAIL: {
        "browse": 0.25,
        "trade": 0.40,
        "deposit": 0.15,
        "withdrawal": 0.05,
        "kyc_change": 0.03,
        "profile_update": 0.05,
        "support_ticket": 0.07,
    },
    Persona.INSTITUTIONAL: {
        "browse": 0.15,
        "trade": 0.50,
        "deposit": 0.15,
        "withdrawal": 0.05,
        "kyc_change": 0.03,
        "profile_update": 0.05,
        "support_ticket": 0.07,
    },
    Persona.CASUAL: {
        "browse": 0.40,
        "trade": 0.20,
        "deposit": 0.15,
        "withdrawal": 0.10,
        "kyc_change": 0.03,
        "profile_update": 0.05,
        "support_ticket": 0.07,
    },
    Persona.SCALPER: {
        "browse": 0.10,
        "trade": 0.65,
        "deposit": 0.10,
        "withdrawal": 0.05,
        "kyc_change": 0.02,
        "profile_update": 0.03,
        "support_ticket": 0.05,
    },
    Persona.SWING: {
        "browse": 0.30,
        "trade": 0.35,
        "deposit": 0.10,
        "withdrawal": 0.10,
        "kyc_change": 0.03,
        "profile_update": 0.05,
        "support_ticket": 0.07,
    },
}

# Transition probabilities: P(next_state | current_state)
# Shared across personas with persona-specific scaling applied at runtime.
# "logout" probability is implicit: 1 - sum(transitions)
BASE_TRANSITIONS = {
    "trade": {
        "trade": 0.45,
        "browse": 0.15,
        "deposit": 0.03,
        "withdrawal": 0.07,
        "kyc_change": 0.01,
        "profile_update": 0.02,
        "support_ticket": 0.02,
        # implicit logout: 0.25
    },
    "browse": {
        "trade": 0.30,
        "browse": 0.20,
        "deposit": 0.08,
        "withdrawal": 0.05,
        "kyc_change": 0.02,
        "profile_update": 0.05,
        "support_ticket": 0.05,
        # implicit logout: 0.25
    },
    "deposit": {
        "trade": 0.35,
        "browse": 0.15,
        "deposit": 0.05,
        "withdrawal": 0.05,
        "kyc_change": 0.03,
        "profile_update": 0.02,
        "support_ticket": 0.05,
        # implicit logout: 0.30
    },
    "withdrawal": {
        "trade": 0.10,
        "browse": 0.10,
        "deposit": 0.05,
        "withdrawal": 0.05,
        "kyc_change": 0.02,
        "profile_update": 0.03,
        "support_ticket": 0.05,
        # implicit logout: 0.60
    },
    "kyc_change": {
        "trade": 0.15,
        "browse": 0.20,
        "deposit": 0.10,
        "withdrawal": 0.05,
        "kyc_change": 0.05,
        "profile_update": 0.10,
        "support_ticket": 0.05,
        # implicit logout: 0.30
    },
    "profile_update": {
        "trade": 0.15,
        "browse": 0.25,
        "deposit": 0.05,
        "withdrawal": 0.05,
        "kyc_change": 0.10,
        "profile_update": 0.05,
        "support_ticket": 0.05,
        # implicit logout: 0.30
    },
    "support_ticket": {
        "trade": 0.10,
        "browse": 0.20,
        "deposit": 0.05,
        "withdrawal": 0.05,
        "kyc_change": 0.05,
        "profile_update": 0.05,
        "support_ticket": 0.10,
        # implicit logout: 0.40
    },
}

# Persona scaling factors applied to base transition probabilities.
# >1.0 means this persona does MORE of that action relative to baseline.
PERSONA_TRANSITION_SCALING = {
    Persona.RETAIL: {"trade": 1.1, "deposit": 1.0, "withdrawal": 1.0, "browse": 1.0},
    Persona.INSTITUTIONAL: {
        "trade": 1.3,
        "deposit": 1.2,
        "withdrawal": 0.8,
        "browse": 0.7,
    },
    Persona.CASUAL: {"trade": 0.7, "deposit": 0.8, "withdrawal": 1.2, "browse": 1.5},
    Persona.SCALPER: {"trade": 1.5, "deposit": 0.8, "withdrawal": 0.8, "browse": 0.5},
    Persona.SWING: {"trade": 0.9, "deposit": 1.0, "withdrawal": 1.0, "browse": 1.2},
}

#
# Hard Negative Parameters
#
HARD_NEGATIVE_PERTURBATIONS_PER_USER = (1, 3)  # range of operators applied
HARD_NEGATIVE_EVENTS_PER_PERTURBATION = (2, 5)  # range of events affected

#
# Bonus Thresholds (for structurer and bonus abuser)
#
REPORTING_THRESHOLD = 1_000  # deposits just under this look suspicious
BONUS_DEPOSIT_THRESHOLD = 500  # deposit this to get bonus
BONUS_MIN_LOTS = 5.0  # minimum lots to unlock bonus withdrawal

#
# Session Parameters
#
SESSION_INACTIVITY_THRESHOLD = 1800  # 30 min inactivity  new session

#
# Margin Parameters
#
MARGIN_PER_LOT = 1_000  # simplified: $1000 margin per standard lot

#
# Output Paths
#
OUTPUT_DIR = "output"
EVENTS_PARQUET = "events_unlabeled.parquet"
LABEL_KEY_PARQUET = "label_key.parquet"
EVENTS_JSONL = "events_stream.jsonl"
USER_METADATA_CSV = "user_metadata.csv"
RUN_MANIFEST_JSON = "run_manifest.json"

#
# User Agent Strings (for realism)
#
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_2) AppleWebKit/605.1.15 Safari/17.2",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_2 like Mac OS X) AppleWebKit/605.1.15",
    "Mozilla/5.0 (iPad; CPU OS 17_2 like Mac OS X) AppleWebKit/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
    "MetaTrader 5/5.0.45 (Windows NT 10.0)",
    "MetaTrader 4/4.0.32 (Windows NT 10.0)",
    "cTrader/4.5.2 (Windows NT 10.0)",
    "TradingView/1.0 (WebSocket)",
]

# KYC fields that can be changed
KYC_FIELDS = [
    "full_name",
    "address",
    "phone_number",
    "email",
    "id_document",
    "proof_of_address",
    "tax_id",
    "employment_status",
    "source_of_funds",
]
