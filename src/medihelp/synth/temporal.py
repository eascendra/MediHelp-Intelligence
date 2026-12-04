"""TemporalEngine: monthly / weekly / hourly seasonality, high/low seasons, outbreaks and special events.

Profiles are configurable simulation parameters. They are inspired by generic patterns (rainy seasons,
year-end festivities, weekday ED peaks) and DO NOT represent real Bolívar epidemiology.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np

from ..catalogs.clinical import FAMILY_KEYS
from .distributions import negbin_mean


def easter_sunday(year: int) -> date:
    """Anonymous Gregorian algorithm (Meeus/Jones/Butcher)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def colombian_holidays(year: int) -> dict[date, str]:
    """Simplified holiday calendar (fixed-date + Holy Week). Moved 'Ley Emiliani' holidays are not shifted."""
    hol = {
        date(year, 1, 1): "Año Nuevo", date(year, 5, 1): "Día del Trabajo", date(year, 7, 20): "Independencia",
        date(year, 8, 7): "Batalla de Boyacá", date(year, 12, 8): "Inmaculada Concepción",
        date(year, 12, 25): "Navidad", date(year, 11, 11): "Independencia de Cartagena",
    }
    es = easter_sunday(year)
    hol[es - timedelta(days=3)] = "Jueves Santo"
    hol[es - timedelta(days=2)] = "Viernes Santo"
    return hol


def _in_md_range(d: date, start: str, end: str) -> bool:
    md = (d.month, d.day)
    s = tuple(int(x) for x in start.split("-"))
    e = tuple(int(x) for x in end.split("-"))
    if s <= e:
        return s <= md <= e
    return md >= s or md <= e  # wraps the year end


class TemporalEngine:
    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.cfg = cfg
        self.tcfg = cfg["temporal"]
        self.rng = rng
        self.start = date.fromisoformat(str(cfg["period"]["start_date"]))
        self.end = date.fromisoformat(str(cfg["period"]["end_date"]))
        self.days = [self.start + timedelta(days=i) for i in range((self.end - self.start).days + 1)]
        self.intensity = float(self.tcfg.get("season_intensity", 1.0))
        self.k = float(self.tcfg.get("overdispersion_k", 12.0))
        self.family_props = np.array([cfg["clinical"]["family_proportions"][f] for f in FAMILY_KEYS], dtype=float)
        self.family_props /= self.family_props.sum()
        self.holidays: dict[date, str] = {}
        for y in range(self.start.year, self.end.year + 1):
            self.holidays.update(colombian_holidays(y))
        hp = np.asarray(self.tcfg["hourly_profile"], dtype=float)
        self.hourly = hp / hp.sum()
        # Trauma peaks at night/weekends: shift mass towards 18h-03h.
        night = np.array([1.6, 1.6, 1.4, 1.2, 0.9, 0.7, 0.6, 0.7, 0.8, 0.85, 0.9, 0.9,
                          0.9, 0.9, 0.9, 0.95, 1.0, 1.1, 1.3, 1.5, 1.6, 1.7, 1.8, 1.7])
        tp = hp * night
        self.hourly_trauma = tp / tp.sum()
        prog = np.zeros(24)
        prog[[6, 7, 8, 9, 10, 11, 13, 14]] = [0.18, 0.24, 0.2, 0.13, 0.09, 0.06, 0.05, 0.05]
        self.hourly_programmed = prog / prog.sum()
        self._day_cache: dict[date, dict] = {}
        self.base_daily = None

    # ------------------------------------------------------------------ multipliers
    def _pow(self, x: float) -> float:
        return float(x) ** self.intensity

    def general_multiplier(self, d: date) -> tuple[float, list[str]]:
        t = self.tcfg
        m = self._pow(t["monthly_profile"][d.month - 1]) * self._pow(t["weekly_profile"][d.weekday()])
        labels = []
        for s in t.get("high_seasons", []) or []:
            if _in_md_range(d, s["start"], s["end"]):
                m *= self._pow(s["multiplier"])
                labels.append(s["name"])
        for s in t.get("low_seasons", []) or []:
            if _in_md_range(d, s["start"], s["end"]):
                m *= self._pow(s["multiplier"])
                labels.append(s["name"])
        if d in self.holidays:
            m *= self._pow(0.93)
        return m, labels

    def family_multipliers(self, d: date) -> tuple[np.ndarray, list[str]]:
        t = self.tcfg
        mult = np.ones(len(FAMILY_KEYS))
        fm = t.get("family_monthly_multipliers", {}) or {}
        for i, f in enumerate(FAMILY_KEYS):
            if f in fm:
                mult[i] *= self._pow(fm[f][d.month - 1])
        if d.weekday() >= 4:  # Fri-Sun trauma uplift
            mult[FAMILY_KEYS.index("trauma")] *= self._pow(1.15)
        events = []
        for ev in t.get("extraordinary_events", []) or []:
            s, e = date.fromisoformat(str(ev["start"])), date.fromisoformat(str(ev["end"]))
            if s <= d <= e:
                fam = ev.get("family")
                if fam in FAMILY_KEYS:
                    mult[FAMILY_KEYS.index(fam)] *= float(ev["multiplier"])  # events are NOT damped by intensity
                else:
                    mult *= float(ev["multiplier"])
                events.append(ev["name"])
        return mult, events

    def day_profile(self, d: date) -> dict:
        if d in self._day_cache:
            return self._day_cache[d]
        g, seasons = self.general_multiplier(d)
        fm, events = self.family_multipliers(d)
        weighted = self.family_props * fm
        total = g * weighted.sum()
        prof = {"general": g, "family_mix": weighted / weighted.sum(), "total_multiplier": total,
                "seasons": seasons, "events": events}
        self._day_cache[d] = prof
        return prof

    # ------------------------------------------------------------------ counts
    def calibrate(self, target_arrivals: float) -> None:
        totals = np.array([self.day_profile(d)["total_multiplier"] for d in self.days])
        self.base_daily = target_arrivals / totals.sum()

    def expected_arrivals(self, d: date) -> float:
        return self.base_daily * self.day_profile(d)["total_multiplier"]

    def daily_count(self, d: date) -> int:
        return int(negbin_mean(self.rng, self.expected_arrivals(d), self.k))

    def sample_arrival_hour(self, family: str, programmed: bool, weekend: bool) -> float:
        if programmed:
            prof = self.hourly_programmed
        elif family == "trauma":
            prof = self.hourly_trauma
            if weekend:
                boost = float(self.tcfg.get("trauma_weekend_night_multiplier", 1.6))
                prof = prof.copy()
                prof[[0, 1, 2, 3, 20, 21, 22, 23]] *= boost
                prof /= prof.sum()
        else:
            prof = self.hourly
        h = self.rng.choice(24, p=prof)
        return h + self.rng.uniform(0, 1)

    def is_programmed_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    # ------------------------------------------------------------------ context table
    def context_row(self, d: date) -> dict:
        prof = self.day_profile(d)
        rainy = d.month in (4, 5, 6, 9, 10, 11)
        temp = 28.5 + 1.2 * np.sin(2 * np.pi * (d.timetuple().tm_yday - 60) / 365) + self.rng.normal(0, 0.8)
        rain = float(self.rng.gamma(1.2, 9.0)) if (rainy and self.rng.uniform() < 0.55) else float(
            self.rng.gamma(0.8, 3.0) if self.rng.uniform() < 0.15 else 0.0)
        season_label = "alta" if prof["general"] > 1.05 else ("baja" if prof["general"] < 0.95 else "media")
        return {
            "date": d.isoformat(), "year": d.year, "month": d.month, "week_of_year": d.isocalendar()[1],
            "weekday": d.weekday(), "weekday_name": ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"][d.weekday()],
            "is_weekend": d.weekday() >= 5, "is_holiday": d in self.holidays, "holiday_name": self.holidays.get(d, ""),
            "season_label": season_label, "season_windows": "|".join(prof["seasons"]),
            "active_events": "|".join(prof["events"]), "rainy_season_sim": rainy,
            "general_multiplier": round(prof["general"], 4), "demand_multiplier": round(prof["total_multiplier"], 4),
            "expected_arrivals": round(self.expected_arrivals(d), 3),
            "sim_temperature_c": round(float(temp), 1), "sim_rain_mm": round(rain, 1),
        }

    @staticmethod
    def to_datetime(d: date, hour_float: float) -> datetime:
        return datetime(d.year, d.month, d.day) + timedelta(hours=float(hour_float))
