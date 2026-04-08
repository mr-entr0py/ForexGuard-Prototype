"""
ForexGuard: Data Schemas.

Defines all data contracts: Event, UserProfile, AccountProfile,
DeviceProfile, NetworkProfile, UserAgent, LabelEntry, AnomalyConfig.
Uses dataclasses for zero-dependency in-memory objects.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import uuid


#
# Event Schema (unified, nullable domain fields)
#


@dataclass
class Event:
    """Canonical event in the unified event stream."""

    event_id: str
    user_id: str
    timestamp: datetime
    session_id: str
    event_type: str  # login, logout, trade, deposit, withdrawal, etc.

    # Identity context (present on every event)
    ip_address: str = ""
    geo_location: str = ""
    device_id: str = ""
    user_agent: str = ""

    # Financial fields (nullable)
    amount: Optional[float] = None
    currency: Optional[str] = None

    # Trading fields (nullable)
    instrument: Optional[str] = None
    trade_action: Optional[str] = None  # buy / sell
    lot_size: Optional[float] = None
    margin_used: Optional[float] = None
    pnl: Optional[float] = None

    # Portal fields (nullable)
    kyc_field: Optional[str] = None
    old_value: Optional[str] = None
    new_value: Optional[str] = None

    # Flexible payload for rare fields
    payload_json: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert to dict for DataFrame creation."""
        return {
            "event_id": self.event_id,
            "user_id": self.user_id,
            "timestamp": self.timestamp,
            "session_id": self.session_id,
            "event_type": self.event_type,
            "ip_address": self.ip_address,
            "geo_location": self.geo_location,
            "device_id": self.device_id,
            "user_agent": self.user_agent,
            "amount": self.amount,
            "currency": self.currency,
            "instrument": self.instrument,
            "trade_action": self.trade_action,
            "lot_size": self.lot_size,
            "margin_used": self.margin_used,
            "pnl": self.pnl,
            "kyc_field": self.kyc_field,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "payload_json": self.payload_json,
        }

    def to_stream_dict(self) -> dict:
        """Convert to dict for JSONL export (no labels)."""
        d = self.to_dict()
        # Convert datetime to ISO string for JSON serialization
        d["timestamp"] = self.timestamp.isoformat()
        # Remove None values to keep JSONL clean
        return {k: v for k, v in d.items() if v is not None}


def make_event_id() -> str:
    """Generate a unique event ID."""
    return str(uuid.uuid4())


def make_session_id(user_id: str, session_num: int, day: int) -> str:
    """Generate a deterministic session ID."""
    return f"{user_id}_d{day:02d}_s{session_num:02d}"


#
# Label Key Schema
#


@dataclass
class LabelEntry:
    """Ground truth label for a single event."""

    event_id: str
    user_id: str
    is_anomaly: bool
    anomaly_type: Optional[str] = None
    episode_id: Optional[str] = None
    severity: Optional[str] = None  # "mild" or "severe"
    severity_score: Optional[float] = None  # 0.0 to 1.0

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "user_id": self.user_id,
            "is_anomaly": self.is_anomaly,
            "anomaly_type": self.anomaly_type,
            "episode_id": self.episode_id,
            "severity": self.severity,
            "severity_score": self.severity_score,
        }


#
# Profile Schemas
#


@dataclass
class UserProfile:
    """Core user identity and persona."""

    user_id: str
    registration_date: datetime
    country: str
    persona: str  # Persona enum value
    timezone_offset_hours: int = 0  # offset from UTC


@dataclass
class AccountProfile:
    """Financial account characteristics."""

    leverage: int = 100  # e.g., 100:1
    base_currency: str = "USD"
    account_type: str = "standard"  # standard, premium, vip
    initial_balance: float = 10_000.0
    balance: float = 10_000.0


@dataclass
class DeviceProfile:
    """Device and access characteristics."""

    primary_device_id: str = ""
    primary_user_agent: str = ""
    device_switching_tendency: float = 0.05  # probability of using alt device
    fingerprint_stability: float = 0.95  # how stable the fingerprint is
    secondary_device_ids: list = field(default_factory=list)
    secondary_user_agents: list = field(default_factory=list)


@dataclass
class NetworkProfile:
    """Network and geolocation characteristics."""

    home_ip: str = ""
    home_geo: str = ""
    home_asn: str = ""
    ip_pool: list = field(default_factory=list)  # all IPs this user might use
    geo_pool: list = field(default_factory=list)  # corresponding geos
    vpn_likelihood: float = 0.05  # probability of using VPN


#
# Anomaly Configuration
#


@dataclass
class AnomalyConfig:
    """Configuration for an anomalous user's behavior."""

    archetype: str  # AnomalyArchetype enum value
    activation_day_start: int  # first day anomaly behavior kicks in
    activation_day_end: int  # last day of anomaly behavior
    severity: str  # "mild" or "severe"
    severity_score: float  # 0.0 to 1.0
    ring_id: Optional[str] = None  # for collusion ring members
    episode_counter: int = 0  # tracks episode numbering

    def is_active(self, day: int) -> bool:
        """Check if anomaly behavior should be active on this day."""
        return self.activation_day_start <= day <= self.activation_day_end

    def next_episode_id(self) -> str:
        """Generate next episode ID for this user."""
        self.episode_counter += 1
        return f"{self.archetype}_ep{self.episode_counter:03d}"


#
# Simulation State
#


@dataclass
class SimulationState:
    """Mutable state tracked during simulation for each user."""

    current_regime: str = "active"
    total_deposits: float = 0.0
    total_withdrawals: float = 0.0
    total_trades: int = 0
    total_lots_traded: float = 0.0
    total_pnl: float = 0.0
    last_event_timestamp: Optional[datetime] = None
    days_since_last_activity: int = 0
    current_balance: float = 10_000.0


#
# Composite UserAgent (runtime object)
#


@dataclass
class UserAgent:
    """
    Composite runtime object for a single simulated user.
    Holds all profile entities + simulation state + optional anomaly config.
    """

    profile: UserProfile
    account: AccountProfile
    device: DeviceProfile
    network: NetworkProfile
    state: SimulationState = field(default_factory=SimulationState)
    anomaly: Optional[AnomalyConfig] = None
    is_noisy_normal: bool = False

    @property
    def user_id(self) -> str:
        return self.profile.user_id

    @property
    def persona(self) -> str:
        return self.profile.persona

    @property
    def is_anomalous(self) -> bool:
        return self.anomaly is not None

    def metadata_dict(self) -> dict:
        """Flat metadata for user_metadata.csv export."""
        return {
            "user_id": self.profile.user_id,
            "registration_date": self.profile.registration_date.isoformat(),
            "country": self.profile.country,
            "persona": self.profile.persona,
            "timezone_offset_hours": self.profile.timezone_offset_hours,
            "account_type": self.account.account_type,
            "leverage": self.account.leverage,
            "base_currency": self.account.base_currency,
            "initial_balance": self.account.initial_balance,
            "primary_device_id": self.device.primary_device_id,
            "home_geo": self.network.home_geo,
            "is_anomalous": self.is_anomalous,
            "anomaly_archetype": self.anomaly.archetype if self.anomaly else None,
            "is_noisy_normal": self.is_noisy_normal,
        }
