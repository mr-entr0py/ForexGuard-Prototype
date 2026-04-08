"""
ForexGuard: Latency Arbitrage Injector.

Simulates trades clustered suspiciously before major news events,
with abnormally high win rates. Uses shared news calendar.

Mild: 60% win rate, trades 3-5s before events
Severe: 80%+ win rate, trades 0.5-2s before events
"""

from datetime import datetime, timedelta

from .base import BaseInjector
from ..schemas import Event, LabelEntry, UserAgent, make_event_id, make_session_id
from ..news_calendar import NewsEvent


class LatencyArbInjector(BaseInjector):
    """Generates suspiciously well-timed trades around news events."""

    def __init__(self, rng, news_calendar: list[NewsEvent] = None):
        super().__init__(rng)
        self.news_calendar = news_calendar or []

    def set_news_calendar(self, calendar: list[NewsEvent]):
        """Set the news calendar (called after initialization)."""
        self.news_calendar = calendar

    def generate(
        self,
        user: UserAgent,
        day: int,
        day_start: datetime,
        normal_engine=None,
    ) -> tuple[list[Event], list[LabelEntry]]:
        events = []
        labels = []

        is_severe = user.anomaly.severity == "severe"
        ip, geo = self._select_normal_ip_geo(user)
        device, ua = self._select_normal_device(user)

        # Find news events on this day
        day_end = day_start + timedelta(days=1)
        todays_news = [
            n for n in self.news_calendar if day_start <= n.timestamp < day_end
        ]

        if not todays_news:
            # No news today: generate some normal-looking trades
            return self._generate_normal_day(user, day, day_start, ip, geo, device, ua)

        episode_id = user.anomaly.next_episode_id()

        for news_event in todays_news:
            session_id = make_session_id(user.user_id, 0, day)

            # Login before the news event
            login_before = float(self.rng.uniform(300, 900))  # 5-15 min before
            login_time = news_event.timestamp - timedelta(seconds=login_before)

            login = Event(
                event_id=make_event_id(),
                user_id=user.user_id,
                timestamp=login_time,
                session_id=session_id,
                event_type="login",
                ip_address=ip,
                geo_location=geo,
                device_id=device,
                user_agent=ua,
            )
            events.append(login)
            labels.append(self._make_label(login, user, episode_id))

            # Suspiciously timed trades just BEFORE the news release
            num_pre_news_trades = int(self.rng.integers(2, 5))
            win_rate = 0.80 if is_severe else 0.60
            pre_news_window = 2.0 if is_severe else 5.0  # seconds before news

            for t in range(num_pre_news_trades):
                # Trade placed just before news
                seconds_before = float(self.rng.uniform(0.5, pre_news_window))
                trade_time = news_event.timestamp - timedelta(seconds=seconds_before)

                # Map news currency to instrument
                currency = news_event.currency
                instrument_map = {
                    "USD": "EUR/USD",
                    "EUR": "EUR/USD",
                    "GBP": "GBP/USD",
                    "JPY": "USD/JPY",
                    "AUD": "AUD/USD",
                    "CNY": "USD/CNY",
                }
                instrument = instrument_map.get(currency, "EUR/USD")

                lot = round(float(self.rng.uniform(1.0, 10.0)), 2)

                # Suspicious: consistently profitable
                is_win = self.rng.random() < win_rate
                if is_win:
                    pnl = round(float(self.rng.uniform(50, 500)) * lot, 2)
                else:
                    pnl = round(float(self.rng.uniform(-100, -10)) * lot, 2)

                trade = Event(
                    event_id=make_event_id(),
                    user_id=user.user_id,
                    timestamp=trade_time,
                    session_id=session_id,
                    event_type="trade",
                    ip_address=ip,
                    geo_location=geo,
                    device_id=device,
                    user_agent=ua,
                    instrument=instrument,
                    trade_action="buy" if self.rng.random() < 0.5 else "sell",
                    lot_size=lot,
                    margin_used=round(lot * 1000, 2),
                    pnl=pnl,
                )
                events.append(trade)
                labels.append(self._make_label(trade, user, episode_id))

            # Some post-news trades (closing positions)
            for _ in range(int(self.rng.integers(1, 3))):
                post_time = news_event.timestamp + timedelta(
                    seconds=float(self.rng.uniform(5, 120))
                )
                trade = Event(
                    event_id=make_event_id(),
                    user_id=user.user_id,
                    timestamp=post_time,
                    session_id=session_id,
                    event_type="trade",
                    ip_address=ip,
                    geo_location=geo,
                    device_id=device,
                    user_agent=ua,
                    instrument=instrument,
                    trade_action="sell" if self.rng.random() < 0.5 else "buy",
                    lot_size=round(float(self.rng.uniform(0.5, 5.0)), 2),
                    margin_used=round(float(self.rng.uniform(500, 5000)), 2),
                    pnl=round(float(self.rng.normal(100, 50)), 2),
                )
                events.append(trade)
                labels.append(self._make_label(trade, user, episode_id))

            # Logout
            logout_time = news_event.timestamp + timedelta(
                minutes=float(self.rng.uniform(5, 30))
            )
            logout = Event(
                event_id=make_event_id(),
                user_id=user.user_id,
                timestamp=logout_time,
                session_id=session_id,
                event_type="logout",
                ip_address=ip,
                geo_location=geo,
                device_id=device,
                user_agent=ua,
            )
            events.append(logout)
            labels.append(self._make_label(logout, user, episode_id))

        return events, labels

    def _generate_normal_day(self, user, day, day_start, ip, geo, device, ua):
        """Generate normal-looking trading on non-news days."""
        events = []
        labels = []
        user.anomaly.next_episode_id()
        session_id = make_session_id(user.user_id, 0, day)
        current_time = day_start + timedelta(hours=float(self.rng.uniform(9, 16)))

        for evt_type in ["login", "browse", "trade", "trade", "logout"]:
            current_time += timedelta(minutes=float(self.rng.uniform(2, 15)))
            evt = Event(
                event_id=make_event_id(),
                user_id=user.user_id,
                timestamp=current_time,
                session_id=session_id,
                event_type=evt_type,
                ip_address=ip,
                geo_location=geo,
                device_id=device,
                user_agent=ua,
            )
            if evt_type == "trade":
                evt.instrument = str(self.rng.choice(["EUR/USD", "GBP/USD"]))
                evt.trade_action = "buy" if self.rng.random() < 0.5 else "sell"
                evt.lot_size = round(float(self.rng.uniform(0.5, 3.0)), 2)
                evt.margin_used = round(evt.lot_size * 1000, 2)
                evt.pnl = round(float(self.rng.normal(0, 100)), 2)

            events.append(evt)
            # Normal day events for latency arb users are still labeled
            # as anomaly (the user IS anomalous, just not every event)
            labels.append(
                LabelEntry(
                    event_id=evt.event_id,
                    user_id=user.user_id,
                    is_anomaly=False,  # normal day for this user
                )
            )

        return events, labels
