"""
ForexGuard: IP / Geolocation Pool.

Provides realistic IP-to-country/city mapping. Each user gets a "home" IP range.
Anomalous users (IP hoppers, collusion rings) draw from foreign ranges.
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class GeoEntry:
    """A single geolocation entry with IP range."""

    country: str
    city: str
    ip_prefix: str  # e.g., "103.21.244"
    asn: str  # e.g., "AS13335"
    timezone_offset: int  # hours from UTC


# Pool of realistic geo entries grouped by region
GEO_POOL = [
    # North America
    GeoEntry("US", "New York", "198.51.100", "AS14618", -5),
    GeoEntry("US", "Chicago", "203.0.113", "AS16509", -6),
    GeoEntry("US", "Los Angeles", "192.0.2", "AS15169", -8),
    GeoEntry("US", "Miami", "100.24.32", "AS14618", -5),
    GeoEntry("CA", "Toronto", "99.79.12", "AS16509", -5),
    # Europe
    GeoEntry("UK", "London", "185.24.68", "AS5089", 0),
    GeoEntry("DE", "Frankfurt", "195.42.180", "AS3320", 1),
    GeoEntry("FR", "Paris", "176.31.42", "AS16276", 1),
    GeoEntry("CH", "Zurich", "193.5.216", "AS13030", 1),
    GeoEntry("NL", "Amsterdam", "185.69.144", "AS24940", 1),
    GeoEntry("CY", "Limassol", "185.163.108", "AS44684", 2),
    # Asia-Pacific
    GeoEntry("JP", "Tokyo", "103.5.140", "AS2516", 9),
    GeoEntry("SG", "Singapore", "103.21.244", "AS13335", 8),
    GeoEntry("HK", "Hong Kong", "103.68.60", "AS9269", 8),
    GeoEntry("AU", "Sydney", "103.22.200", "AS13335", 10),
    GeoEntry("IN", "Mumbai", "103.47.144", "AS55410", 5),
    # Middle East
    GeoEntry("AE", "Dubai", "94.200.96", "AS8966", 4),
    GeoEntry("SA", "Riyadh", "89.39.108", "AS39891", 3),
    # Africa
    GeoEntry("ZA", "Johannesburg", "196.38.114", "AS10474", 2),
    GeoEntry("NG", "Lagos", "105.112.78", "AS36873", 1),
    # South America
    GeoEntry("BR", "São Paulo", "177.67.80", "AS28573", -3),
    GeoEntry("MX", "Mexico City", "187.174.32", "AS8151", -6),
    # VPN / Data Center IPs (suspicious)
    GeoEntry("NL", "Amsterdam-DC", "104.238.170", "AS20473", 1),
    GeoEntry("US", "Ashburn-DC", "104.156.230", "AS20473", -5),
    GeoEntry("DE", "Frankfurt-DC", "45.32.156", "AS20473", 1),
    GeoEntry("SG", "Singapore-DC", "45.76.112", "AS20473", 8),
]

# Countries commonly used by forex traders
COMMON_COUNTRIES = [
    "US",
    "UK",
    "DE",
    "AU",
    "JP",
    "SG",
    "HK",
    "AE",
    "CA",
    "CH",
    "CY",
    "FR",
    "NL",
    "IN",
    "ZA",
    "BR",
]

# VPN/datacenter geos (used by IP hoppers and suspicious actors)
VPN_GEOS = [g for g in GEO_POOL if "DC" in g.city]
NON_VPN_GEOS = [g for g in GEO_POOL if "DC" not in g.city]


class IPGeoAllocator:
    """Allocates IP addresses and geolocations to users."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self._ip_counter = {}  # track allocated IPs per prefix

    def assign_home_geo(self, country: str = None) -> GeoEntry:
        """Assign a home geolocation for a user."""
        if country:
            candidates = [g for g in NON_VPN_GEOS if g.country == country]
            if candidates:
                return self.rng.choice(candidates)
        return self.rng.choice(NON_VPN_GEOS)

    def generate_ip(self, geo: GeoEntry) -> str:
        """Generate a specific IP from a geo entry's prefix."""
        prefix = geo.ip_prefix
        if prefix not in self._ip_counter:
            self._ip_counter[prefix] = 0
        self._ip_counter[prefix] += 1
        last_octet = (self._ip_counter[prefix] % 254) + 1
        return f"{prefix}.{last_octet}"

    def get_random_foreign_geo(self, home_geo: GeoEntry) -> GeoEntry:
        """Get a random geo that is NOT the user's home geo."""
        candidates = [g for g in GEO_POOL if g.country != home_geo.country]
        return self.rng.choice(candidates)

    def get_random_vpn_geo(self) -> GeoEntry:
        """Get a random VPN/datacenter geo."""
        return self.rng.choice(VPN_GEOS)

    def get_multiple_foreign_geos(self, home_geo: GeoEntry, count: int) -> list:
        """Get multiple distinct foreign geos for IP hopping."""
        candidates = [g for g in GEO_POOL if g.country != home_geo.country]
        count = min(count, len(candidates))
        indices = self.rng.choice(len(candidates), size=count, replace=False)
        return [candidates[i] for i in indices]

    def assign_country(self) -> str:
        """Assign a random country from common forex trading countries."""
        return self.rng.choice(COMMON_COUNTRIES)
