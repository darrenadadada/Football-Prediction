#!/usr/bin/env python3
"""
football_predictor.py - Match win-probability model on live football-data.org data.

You type Team A (home) and Team B (away); the script pulls fresh results from the
football-data.org v4 API and prints expected goals, win/draw/loss probabilities,
fair odds and a pick.

MODEL
-----
1. Data - fetched live on every run (about 5 API calls per prediction; match data is
   reused for only 2 minutes, the team list for 24 h; use --cache-minutes 0 for none):
     - competition teams   -> resolve the names you typed
     - competition matches -> league scoring averages (home / away) from finished
                              games, AND the real upcoming / live fixture between
                              your two teams (kick-off time, correct home side,
                              live score if it is being played right now)
     - each team's finished matches, this season + last season, across every
       competition your free key can see - including games finished today
       (regular-time scores only; older games count less, relative to NOW)
2. Ratings: exponentially time-decayed goals for / against per game, shrunk toward
   the league average (Bayesian pseudo-matches) -> attack and defence indices.
3. Poisson: expected goals
       lambda_home = mu_home * attack_home * defence_away
       lambda_away = mu_away * attack_away * defence_home
   Dixon-Coles low-score correction on the 0-0 / 1-0 / 0-1 / 1-1 cells.
4. Pythagorean expectation: GF^e / (GF^e + GA^e) per team, combined with log5 into a
   head-to-head "decisive share" (win chance ignoring draws).
5. Final: draw probability comes from the Poisson grid; the decisive share is
   75% Poisson + 25% Pythagorean log5.

SETUP (stdlib only, Python 3.8+, no pip installs)
-----
    PowerShell:   $env:FOOTBALL_DATA_API_KEY = "your_key"
    macOS/Linux:  export FOOTBALL_DATA_API_KEY=your_key
  or put   FOOTBALL_DATA_API_KEY=your_key   in a file named .env next to this script,
  or just run the script and paste the key when asked.

USAGE
-----
    python football_predictor.py                          # interactive
    python football_predictor.py "Real Madrid" "Arsenal"  # one-shot (Champions League)
    python football_predictor.py "Arsenal" "Chelsea" -c PL
    python football_predictor.py "Real Madrid" "Arsenal" --neutral   # e.g. a final
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import os
import re
import sys
import time
import unicodedata
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib import error, parse, request

# Team names like "Atletico" / "Besiktas" must never crash a Windows console.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

API_BASE = "https://api.football-data.org/v4"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------
# Model constants (all overridable from the command line where it makes sense)
# ----------------------------------------------------------------------------
DEFAULT_COMPETITION = "CL"
PRIOR_HOME_GOALS = 1.55     # league-average prior, goals per home team per match
PRIOR_AWAY_GOALS = 1.25     # league-average prior, goals per away team per match
PRIOR_MATCHES = 40          # pseudo-matches behind that prior
SHRINK_K = 4.0              # pseudo-matches pulling team rates toward league average
HALF_LIFE_DAYS = 120.0      # a match this old counts half as much
PYTH_EXPONENT = 1.35        # Pythagorean exponent for football
DC_RHO = -0.08              # Dixon-Coles dependence parameter
POISSON_WEIGHT = 0.75       # share of the Poisson decisive-share in the final blend
MAX_GOALS = 10              # Poisson grid size per side
CACHE_MINUTES_DEFAULT = 2   # match data is re-fetched after this long (0 = always fresh)
TEAMS_CACHE_SECONDS = 86400 # the team list of a competition barely changes
STALE_DAYS = 21             # warn when a team's latest result is older than this
LIVE_STATUSES = ("IN_PLAY", "PAUSED", "LIVE")
UPCOMING_STATUSES = ("SCHEDULED", "TIMED")

COMPETITIONS = {
    "CL": "UEFA Champions League", "PL": "Premier League", "PD": "La Liga",
    "SA": "Serie A", "BL1": "Bundesliga", "FL1": "Ligue 1", "DED": "Eredivisie",
    "PPL": "Primeira Liga", "ELC": "Championship", "BSA": "Brasileirao Serie A",
    "EC": "European Championship", "WC": "FIFA World Cup",
}


class ApiError(Exception):
    """The football-data.org API (or the network) refused or failed."""


class DataError(Exception):
    """The API answered, but the data is not usable for a prediction."""


# ----------------------------------------------------------------------------
# football-data.org client: rate limit (10/min on the free tier), retry, cache
# ----------------------------------------------------------------------------
def _api_message(body: str) -> str:
    try:
        return str(json.loads(body).get("message") or body)[:300]
    except Exception:
        return body[:300]


def _parse_wait_seconds(message: str, headers) -> int:
    found = re.search(r"(\d+)\s*seconds?", message or "", re.I)
    if found:
        return int(found.group(1)) + 1
    try:
        reset = headers.get("X-RequestCounter-Reset") if headers else None
        if reset:
            return int(reset) + 1
    except (TypeError, ValueError):
        pass
    return 61


class FootballDataClient:
    MAX_PER_MINUTE = 10

    def __init__(self, api_key: str, use_cache: bool = True, cache_ttl: int = 1800):
        self.api_key = api_key
        self.use_cache = use_cache
        self.cache_ttl = cache_ttl
        self.cache_dir = os.path.join(SCRIPT_DIR, ".fd_cache")
        self._stamps: deque = deque()
        self.live_calls = 0
        self.cache_hits = 0

    # -- cache ---------------------------------------------------------------
    def _cache_path(self, url: str) -> str:
        return os.path.join(self.cache_dir, hashlib.sha1(url.encode("utf-8")).hexdigest() + ".json")

    def _cache_read(self, url: str, ttl: float):
        if not self.use_cache or ttl <= 0:
            return None
        try:
            with open(self._cache_path(url), "r", encoding="utf-8") as fh:
                blob = json.load(fh)
            if time.time() - blob["t"] <= ttl:
                self.cache_hits += 1
                return blob["data"]
        except Exception:
            pass
        return None

    def _cache_write(self, url: str, data, ttl: float) -> None:
        if not self.use_cache or ttl <= 0:
            return
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            with open(self._cache_path(url), "w", encoding="utf-8") as fh:
                json.dump({"t": time.time(), "data": data}, fh)
        except Exception:
            pass

    # -- throttle ------------------------------------------------------------
    def _throttle(self) -> None:
        while True:
            now = time.monotonic()
            while self._stamps and now - self._stamps[0] > 60:
                self._stamps.popleft()
            if len(self._stamps) < self.MAX_PER_MINUTE:
                break
            wait = 60 - (now - self._stamps[0]) + 0.5
            print(f"  (free-tier rate limit: waiting {wait:.0f}s ...)")
            time.sleep(wait)
        self._stamps.append(time.monotonic())

    # -- request -------------------------------------------------------------
    def get(self, path: str, params: dict | None = None, ttl: float | None = None):
        ttl = self.cache_ttl if ttl is None else ttl
        params = {k: v for k, v in (params or {}).items() if v is not None}
        url = API_BASE + path
        if params:
            url += "?" + parse.urlencode(sorted(params.items()))
        cached = self._cache_read(url, ttl)
        if cached is not None:
            return cached

        for attempt in range(3):
            self._throttle()
            req = request.Request(url, headers={"X-Auth-Token": self.api_key, "Accept": "application/json"})
            try:
                with request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                self.live_calls += 1
                self._cache_write(url, data, ttl)
                return data
            except error.HTTPError as exc:
                msg = _api_message(exc.read().decode("utf-8", "replace"))
                if exc.code == 429 and attempt < 2:
                    wait = _parse_wait_seconds(msg, exc.headers)
                    print(f"  (API says slow down - waiting {wait}s ...)")
                    time.sleep(wait)
                    continue
                hint = ""
                if exc.code in (400, 401):
                    hint = " Check that your API key is correct."
                elif exc.code == 403:
                    hint = " Your plan may not include this competition or season."
                elif exc.code == 404:
                    hint = " Check the competition code / team id."
                raise ApiError(f"HTTP {exc.code} on {path}: {msg}.{hint}") from None
            except error.URLError as exc:
                raise ApiError(f"Network error reaching football-data.org: {exc.reason}") from None
        raise ApiError(f"Gave up on {path} after repeated rate-limit responses.")


# ----------------------------------------------------------------------------
# Team name resolution (accents, "FC", abbreviations, partial names)
# ----------------------------------------------------------------------------
_STOP = {"fc", "cf", "afc", "sc", "ac", "as", "ssc", "fk", "sk", "bk", "if", "club", "de", "the", "1"}


def _tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    words = re.sub(r"[^a-z0-9 ]+", " ", text).split()
    return [w for w in words if w not in _STOP] or words


def _match_score(query: str, team: dict) -> float:
    q = _tokens(query)
    if not q:
        return 0.0
    qs = " ".join(q)
    tla = (team.get("tla") or "").lower()
    if tla and qs.replace(" ", "") == tla:
        return 1.0
    best = 0.0
    for field in (team.get("name"), team.get("shortName")):
        if not field:
            continue
        t = _tokens(field)
        ts = " ".join(t)
        if qs == ts:
            return 1.0
        if all(any(tok.startswith(qt) for tok in t) for qt in q):
            best = max(best, 0.90 + 0.09 * min(1.0, len(q) / max(len(t), 1)))
        best = max(best, difflib.SequenceMatcher(None, qs, ts).ratio())
    return best


def team_label(team: dict) -> str:
    return team.get("shortName") or team.get("name") or str(team.get("id"))


def resolve_team(query: str, teams: list[dict], label: str) -> dict:
    ranked = sorted(((_match_score(query, t), t) for t in teams), key=lambda x: -x[0])
    top = [(s, t) for s, t in ranked[:6] if s >= 0.5]
    if not top:
        raise LookupError(f'No team in this competition matches "{query}" ({label}). '
                          'Type "list" at the prompt to see every team.')
    clear = top[0][0] >= 0.999 or (top[0][0] >= 0.6 and (len(top) == 1 or top[0][0] - top[1][0] >= 0.05))
    if clear:
        return top[0][1]
    print(f'"{query}" could be several teams ({label}):')
    for i, (_, t) in enumerate(top[:5], 1):
        print(f"  {i}. {t.get('name')} ({t.get('tla', '')})")
    try:
        pick = input("Pick a number (Enter to cancel): ").strip()
    except EOFError:
        pick = ""
    if pick.isdigit() and 1 <= int(pick) <= min(5, len(top)):
        return top[int(pick) - 1][1]
    raise LookupError(f'Could not decide which team "{query}" is ({label}).')


# ----------------------------------------------------------------------------
# Match data helpers
# ----------------------------------------------------------------------------
def regular_time_goals(match: dict):
    """90-minute score as (home, away), or None. Extra time / penalties are excluded."""
    if match.get("status") != "FINISHED":
        return None
    score = match.get("score") or {}
    if score.get("duration") in ("EXTRA_TIME", "PENALTY_SHOOTOUT"):
        part = score.get("regularTime") or {}
    else:
        part = score.get("fullTime") or {}
    home, away = part.get("home"), part.get("away")
    if home is None or away is None:
        return None
    return int(home), int(away)


def _parse_date(text: str):
    try:
        d = datetime.fromisoformat((text or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def league_goal_means(matches: list[dict]):
    """(mu_home, mu_away, n_matches), shrunk toward the prior when the sample is small."""
    n = hs = as_ = 0
    for m in matches:
        goals = regular_time_goals(m)
        if goals:
            n += 1
            hs += goals[0]
            as_ += goals[1]
    mu_h = (hs + PRIOR_MATCHES * PRIOR_HOME_GOALS) / (n + PRIOR_MATCHES)
    mu_a = (as_ + PRIOR_MATCHES * PRIOR_AWAY_GOALS) / (n + PRIOR_MATCHES)
    return mu_h, mu_a, n


@dataclass
class Profile:
    name: str
    n_matches: int
    weight: float
    gf_rate: float
    ga_rate: float
    attack: float
    defence: float
    pyth: float
    ppg: float | None
    first: str
    last: str
    comps: list
    days_since: float = 0.0     # days since the most recent finished match


def build_profile(team: dict, matches: list[dict], now: datetime, mu_team: float,
                  half_life: float, shrink_k: float, exponent: float) -> Profile:
    seen = set()
    sw = sgf = sga = spts = 0.0
    n = 0
    dates, comps = [], set()
    for m in matches:
        mid = m.get("id")
        goals = regular_time_goals(m)
        when = _parse_date(m.get("utcDate", ""))
        if mid in seen or goals is None or when is None:
            continue
        home_id = (m.get("homeTeam") or {}).get("id")
        away_id = (m.get("awayTeam") or {}).get("id")
        if team["id"] not in (home_id, away_id):
            continue
        seen.add(mid)
        gf, ga = goals if home_id == team["id"] else (goals[1], goals[0])
        age = max((now - when).total_seconds() / 86400.0, 0.0)
        w = 0.5 ** (age / half_life)
        sw += w
        sgf += w * gf
        sga += w * ga
        spts += w * (3 if gf > ga else 1 if gf == ga else 0)
        n += 1
        dates.append(when)
        code = (m.get("competition") or {}).get("code")
        if code:
            comps.add(code)
    if n == 0:
        raise DataError(f"No finished matches found for {team_label(team)} - cannot rate this team. "
                        "(Free keys only return competitions included in the free plan.)")
    gf_rate = (sgf + shrink_k * mu_team) / (sw + shrink_k)
    ga_rate = (sga + shrink_k * mu_team) / (sw + shrink_k)
    pyth = gf_rate ** exponent / (gf_rate ** exponent + ga_rate ** exponent)
    return Profile(
        name=team_label(team), n_matches=n, weight=sw, gf_rate=gf_rate, ga_rate=ga_rate,
        attack=gf_rate / mu_team, defence=ga_rate / mu_team, pyth=pyth,
        ppg=spts / sw if sw > 0 else None,
        first=min(dates).strftime("%Y-%m-%d"), last=max(dates).strftime("%Y-%m-%d"),
        comps=sorted(comps), days_since=max((now - max(dates)).total_seconds() / 86400.0, 0.0),
    )


def find_fixture(matches: list[dict], id_a: int, id_b: int, now: datetime):
    """The live match, else the soonest upcoming match, between the two teams (either way
    round). Stale 'scheduled' games that should have kicked off long ago are ignored."""
    best = None
    for m in matches:
        status = m.get("status")
        if status not in LIVE_STATUSES + UPCOMING_STATUSES:
            continue
        ids = {(m.get("homeTeam") or {}).get("id"), (m.get("awayTeam") or {}).get("id")}
        when = _parse_date(m.get("utcDate", ""))
        if ids != {id_a, id_b} or when is None:
            continue
        if status in UPCOMING_STATUSES and (now - when).total_seconds() > 6 * 3600:
            continue
        rank = (0 if status in LIVE_STATUSES else 1, when)
        if best is None or rank < best[0]:
            best = (rank, m)
    return best[1] if best else None


def fixture_lines(fixture: dict | None, names: dict, comp: str, now: datetime) -> list[str]:
    if fixture is None:
        return [f"Fixture: no upcoming or live {comp} match between these two teams was found "
                "(treated as a hypothetical meeting)."]
    home = names.get((fixture.get("homeTeam") or {}).get("id"), "?")
    away = names.get((fixture.get("awayTeam") or {}).get("id"), "?")
    stage = (fixture.get("stage") or "").replace("_", " ").title()
    matchday = fixture.get("matchday")
    tag = ", ".join(x for x in (stage, f"matchday {matchday}" if matchday else "") if x)
    tag = f"  [{tag}]" if tag else ""
    status = fixture.get("status")
    if status in LIVE_STATUSES:
        full = (fixture.get("score") or {}).get("fullTime") or {}
        has_score = full.get("home") is not None and full.get("away") is not None
        score = f"{full['home']}-{full['away']}" if has_score else "score n/a"
        minute = f", minute {fixture['minute']}" if fixture.get("minute") else ""
        label = "at HALF-TIME" if status == "PAUSED" else "LIVE"
        return [f"Fixture: {home} vs {away} is {label} right now ({score}{minute}){tag}",
                "         The probabilities below are PRE-MATCH and ignore the current score."]
    when = _parse_date(fixture.get("utcDate", ""))
    local = when.astimezone()
    days = (local.date() - now.astimezone().date()).days
    rel = "today" if days == 0 else "tomorrow" if days == 1 else f"in {days} days" if days > 1 else "just now"
    return [f"Fixture: {home} vs {away} - kick-off {local:%a %d %b %Y, %H:%M} (UTC{local:%z}), {rel}{tag}"]


# ----------------------------------------------------------------------------
# Maths: Poisson grid with Dixon-Coles correction, Pythagorean + log5
# ----------------------------------------------------------------------------
def poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * lam ** k / math.factorial(k)


def dc_tau(i: int, j: int, lam_h: float, lam_a: float, rho: float) -> float:
    if i == 0 and j == 0:
        return max(1.0 - lam_h * lam_a * rho, 0.0)
    if i == 0 and j == 1:
        return max(1.0 + lam_h * rho, 0.0)
    if i == 1 and j == 0:
        return max(1.0 + lam_a * rho, 0.0)
    if i == 1 and j == 1:
        return max(1.0 - rho, 0.0)
    return 1.0


def score_grid(lam_h: float, lam_a: float, rho: float, max_goals: int = MAX_GOALS):
    ph = [poisson_pmf(k, lam_h) for k in range(max_goals + 1)]
    pa = [poisson_pmf(k, lam_a) for k in range(max_goals + 1)]
    grid = [[ph[i] * pa[j] * dc_tau(i, j, lam_h, lam_a, rho) for j in range(max_goals + 1)]
            for i in range(max_goals + 1)]
    total = sum(sum(row) for row in grid)
    return [[p / total for p in row] for row in grid]


def outcome_probs(grid):
    home = draw = away = 0.0
    for i, row in enumerate(grid):
        for j, p in enumerate(row):
            if i > j:
                home += p
            elif i == j:
                draw += p
            else:
                away += p
    return home, draw, away


def log5(p_a: float, p_b: float) -> float:
    num = p_a * (1.0 - p_b)
    den = num + p_b * (1.0 - p_a)
    return num / den if den > 0 else 0.5


@dataclass
class Prediction:
    home: Profile
    away: Profile
    lam_h: float
    lam_a: float
    mu_team: float
    p_home: float
    p_draw: float
    p_away: float
    poisson_only: tuple
    log5_home: float
    top_scores: list
    over25: float
    btts: float


def predict(home: Profile, away: Profile, mu_home: float, mu_away: float, rho: float,
            poisson_weight: float) -> Prediction:
    mu_team = (mu_home + mu_away) / 2.0
    lam_h = min(max(mu_home * home.attack * away.defence, 0.15), 6.0)
    lam_a = min(max(mu_away * away.attack * home.defence, 0.15), 6.0)
    grid = score_grid(lam_h, lam_a, rho)
    ph, pd, pa = outcome_probs(grid)

    decisive = ph + pa
    dec_poisson = ph / decisive if decisive > 0 else 0.5
    l5 = log5(home.pyth, away.pyth)
    dec = poisson_weight * dec_poisson + (1.0 - poisson_weight) * l5

    scores = sorted(((i, j, p) for i, row in enumerate(grid) for j, p in enumerate(row)),
                    key=lambda x: -x[2])[:5]
    over25 = sum(p for i, row in enumerate(grid) for j, p in enumerate(row) if i + j >= 3)
    btts = sum(p for i, row in enumerate(grid) for j, p in enumerate(row) if i > 0 and j > 0)
    return Prediction(
        home=home, away=away, lam_h=lam_h, lam_a=lam_a, mu_team=mu_team,
        p_home=(1 - pd) * dec, p_draw=pd, p_away=(1 - pd) * (1 - dec),
        poisson_only=(ph, pd, pa), log5_home=l5, top_scores=scores, over25=over25, btts=btts,
    )


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
def _bar(p: float, width: int = 40) -> str:
    return "#" * (max(1, round(p * width)) if p > 0 else 0)


def _odds(p: float) -> float:
    return 1.0 / p if p > 0 else float("inf")


def print_report(pred: Prediction, comp: str, neutral: bool, notes: str,
                 as_of: datetime, fixture_info: list[str]) -> None:
    h, a = pred.home, pred.away
    line = "=" * 78
    venue = "neutral venue" if neutral else f"{h.name} at home"
    print("\n" + line)
    print(f" {h.name} vs {a.name}   [{COMPETITIONS.get(comp, comp)} | {venue}]")
    print(line)
    local = as_of.astimezone()
    print(f"Data as of {local:%a %d %b %Y, %H:%M} (UTC{local:%z}) - fetched live from football-data.org")
    for text in fixture_info:
        print(text)
    print()
    print(f"Expected goals (Poisson lambda): {h.name} {pred.lam_h:.2f} | {a.name} {pred.lam_a:.2f}"
          f"   [league avg {pred.mu_team:.2f}/team]\n")

    width = max(len(h.name), len(a.name), 4) + 2
    print("Win probability (90 minutes)")
    for label, p in ((h.name, pred.p_home), ("Draw", pred.p_draw), (a.name, pred.p_away)):
        print(f"  {label:<{width}}{p * 100:5.1f}%  {_bar(p):<40}  fair odds {_odds(p):.2f}")

    gap = (pred.p_home - pred.p_away) * 100
    leader, lp = (h.name, pred.p_home) if gap >= 0 else (a.name, pred.p_away)
    if abs(gap) < 3.0:
        print(f"\nPICK: Too close to call - {leader} edges it ({lp * 100:.1f}%, {abs(gap):.1f} pp ahead)")
    else:
        print(f"\nPICK: {leader} is more likely to win ({lp * 100:.1f}%, "
              f"{abs(gap):.1f} pp ahead of the opponent's win chance)")
    outcomes = [(f"a {h.name} win", pred.p_home), ("a draw", pred.p_draw), (f"a {a.name} win", pred.p_away)]
    best = max(outcomes, key=lambda x: x[1])
    print(f"Single most likely result: {best[0]} ({best[1] * 100:.1f}%)")

    print("\nWhy (model inputs)")
    print(f"  {'team':<{width}}{'attack':>8}{'defence':>9}{'pyth':>7}{'ppg':>7}{'matches':>9}{'eff.wt':>8}")
    for p in (h, a):
        ppg = f"{p.ppg:.2f}" if p.ppg is not None else "  -"
        print(f"  {p.name:<{width}}{p.attack:>8.2f}{p.defence:>9.2f}{p.pyth:>7.2f}{ppg:>7}"
              f"{p.n_matches:>9}{p.weight:>8.1f}")
    print("  (attack >1 scores more than average; defence <1 concedes less than average;")
    print("   ppg = time-weighted points per game, shown for context only)")
    ph, pd, pa = pred.poisson_only
    print(f"  Poisson only: {ph * 100:.1f} / {pd * 100:.1f} / {pa * 100:.1f}   |   "
          f"Pythagorean log5 decisive share for {h.name}: {pred.log5_home * 100:.1f}%")

    print("\nExtras")
    scores = ", ".join(f"{i}-{j} ({p * 100:.1f}%)" for i, j, p in pred.top_scores)
    print(f"  Most likely scores: {scores}")
    print(f"  Over 2.5 goals: {pred.over25 * 100:.1f}%  |  Under 2.5: {(1 - pred.over25) * 100:.1f}%"
          f"  |  Both teams score: {pred.btts * 100:.1f}%")
    print(f"  Expected goal difference ({h.name}): {pred.lam_h - pred.lam_a:+.2f}")

    print("\nData")
    for p in (h, a):
        ago = "within the last 24 h" if p.days_since < 1 else f"{p.days_since:.0f} days ago"
        print(f"  {p.name}: {p.n_matches} finished matches, {p.first} to {p.last}"
              f" ({', '.join(p.comps) or 'n/a'}); latest result {ago}")
    print(f"  {notes}")
    for p in (h, a):
        if p.weight < 4.0:
            print(f"  WARNING: small sample for {p.name} - treat the numbers with extra caution.")
        if p.days_since > STALE_DAYS:
            print(f"  WARNING: {p.name}'s latest result is {p.days_since:.0f} days old "
                  "(break / off-season?) - the ratings may be out of date.")
    print("\nStatistical estimate only; football is high-variance and 90-minute results exclude extra time.")
    print(line)


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
def _default_season_year() -> int:
    now = datetime.now(timezone.utc)
    return now.year if now.month >= 7 else now.year - 1


def load_competition(client, comp: str):
    data = client.get(f"/competitions/{comp}/teams", ttl=TEAMS_CACHE_SECONDS)
    teams = data.get("teams") or []
    if not teams:
        raise DataError(f'No teams returned for competition "{comp}". Valid examples: '
                        + ", ".join(COMPETITIONS))
    start = ((data.get("season") or {}).get("startDate") or "")[:4]
    return teams, int(start) if start.isdigit() else _default_season_year()


def fetch_team_matches(client, team: dict, season_year: int) -> list[dict]:
    out: list[dict] = []
    for year in (season_year, season_year - 1):
        try:
            data = client.get(f"/teams/{team['id']}/matches", {"season": year, "status": "FINISHED"})
        except ApiError as exc:
            if year == season_year:
                raise
            print(f"  note: previous season not available for {team_label(team)} ({exc})")
            continue
        out.extend(data.get("matches") or [])
    return out


def run_match(client, comp: str, teams: list[dict], season_year: int, query_a: str, query_b: str, opts) -> Prediction:
    team_a = resolve_team(query_a, teams, "Team A")
    team_b = resolve_team(query_b, teams, "Team B")
    if team_a["id"] == team_b["id"]:
        raise LookupError("Team A and Team B resolved to the same team.")
    print(f"\nAnalysing {team_a.get('name')} vs {team_b.get('name')} ...")

    now = datetime.now(timezone.utc)
    calls_before, hits_before = client.live_calls, client.cache_hits
    # One call returns the whole season: finished results (league averages) AND the
    # upcoming / live fixtures (so the real A-vs-B match can be spotted).
    try:
        comp_matches = client.get(f"/competitions/{comp}/matches", {"season": season_year}).get("matches") or []
    except ApiError as exc:
        print(f"  note: league averages / fixture lookup fall back to defaults ({exc})")
        comp_matches = []

    neutral = opts.neutral
    extra_notes: list[str] = []
    fixture = find_fixture(comp_matches, team_a["id"], team_b["id"], now)
    if fixture:
        real_home = (fixture.get("homeTeam") or {}).get("id")
        if real_home == team_b["id"] and not neutral and not opts.keep_order:
            team_a, team_b = team_b, team_a
            extra_notes.append(f"{team_label(team_a)} is the real home side in this fixture, so the order "
                               "was swapped (use --keep-order to disable).")
        if fixture.get("stage") == "FINAL" and not neutral:
            neutral = True
            extra_notes.append("This fixture is a final, so no home advantage was applied.")
    names = {team_a["id"]: team_label(team_a), team_b["id"]: team_label(team_b)}
    fixture_info = fixture_lines(fixture, names, comp, now) + [f"         {t}" for t in extra_notes]

    mu_home, mu_away, n_league = league_goal_means(comp_matches)
    if neutral:
        mu_home = mu_away = (mu_home + mu_away) / 2.0
    mu_team = (mu_home + mu_away) / 2.0

    profiles = []
    for team in (team_a, team_b):
        matches = fetch_team_matches(client, team, season_year)
        profiles.append(build_profile(team, matches, now, mu_team, opts.half_life, opts.shrink, opts.exponent))

    pred = predict(profiles[0], profiles[1], mu_home, mu_away, opts.rho, opts.poisson_weight)
    notes = (f"League averages from {n_league} {comp} matches (home {mu_home:.2f} / away {mu_away:.2f}); "
             f"API calls: {client.live_calls - calls_before} live, {client.cache_hits - hits_before} cached.")
    print_report(pred, comp, neutral, notes, now, fixture_info)
    return pred


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def get_api_key(cli_key: str | None) -> str:
    key = cli_key or os.environ.get("FOOTBALL_DATA_API_KEY") or os.environ.get("FOOTBALL_DATA_TOKEN")
    if not key:
        env_path = os.path.join(SCRIPT_DIR, ".env")
        if os.path.isfile(env_path):
            with open(env_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    found = re.match(r"\s*FOOTBALL_DATA_(?:API_KEY|TOKEN)\s*=\s*(.+?)\s*$", line)
                    if found:
                        key = found.group(1).strip("'\"")
    if not key:
        key = input("football-data.org API key: ").strip()
    if not key:
        sys.exit("An API key is required (get a free one at https://www.football-data.org/client/register).")
    return key


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Football match win-probability model (football-data.org).")
    p.add_argument("team_a", nargs="?", help="Team A (home side)")
    p.add_argument("team_b", nargs="?", help="Team B (away side)")
    p.add_argument("-c", "--competition", default=DEFAULT_COMPETITION,
                   help="competition code: " + ", ".join(COMPETITIONS) + f" (default {DEFAULT_COMPETITION})")
    p.add_argument("--neutral", action="store_true", help="neutral venue: no home advantage")
    p.add_argument("--api-key", help="API key (otherwise FOOTBALL_DATA_API_KEY / .env / prompt)")
    p.add_argument("--no-cache", action="store_true", help="never reuse any cached response (uses more of the 10 calls/min)")
    p.add_argument("--cache-minutes", type=int, default=CACHE_MINUTES_DEFAULT,
                   help=f"how long match data may be reused (default {CACHE_MINUTES_DEFAULT}; 0 = always fetch fresh)")
    p.add_argument("--keep-order", action="store_true",
                   help="do not swap Team A / Team B to match the real fixture's home side")
    p.add_argument("--half-life", type=float, default=HALF_LIFE_DAYS, help="recency half-life in days")
    p.add_argument("--shrink", type=float, default=SHRINK_K, help="shrinkage pseudo-matches toward league average")
    p.add_argument("--exponent", type=float, default=PYTH_EXPONENT, help="Pythagorean exponent")
    p.add_argument("--rho", type=float, default=DC_RHO, help="Dixon-Coles rho (0 disables the correction)")
    p.add_argument("--poisson-weight", type=float, default=POISSON_WEIGHT,
                   help="weight of Poisson vs Pythagorean log5 in the decisive share (0-1)")
    args = p.parse_args(argv)
    if bool(args.team_a) != bool(args.team_b):
        p.error("give both team names, or none to run interactively")
    if not 0.0 <= args.poisson_weight <= 1.0:
        p.error("--poisson-weight must be between 0 and 1")
    return args


def _prompt_team(label: str, teams: list[dict]) -> str:
    while True:
        text = input(f"{label}: ").strip()
        if text.lower() in {"q", "quit", "exit"}:
            raise EOFError
        if text.lower() == "list":
            for t in sorted(teams, key=lambda t: t.get("name", "")):
                print(f"   {t.get('name')} ({t.get('tla', '')})")
            continue
        if text:
            return text


def main(argv=None) -> None:
    args = parse_args(argv)
    client = FootballDataClient(get_api_key(args.api_key), use_cache=not args.no_cache,
                                cache_ttl=args.cache_minutes * 60)
    comp = args.competition.upper()
    interactive = not (args.team_a and args.team_b)

    try:
        if interactive:
            print("Football match predictor - Poisson + Dixon-Coles + Pythagorean log5")
            print("Competitions: " + ", ".join(f"{k} ({v})" for k, v in COMPETITIONS.items()))
            comp = input(f"Competition code [{comp}]: ").strip().upper() or comp
        teams, season_year = load_competition(client, comp)
    except (ApiError, DataError, EOFError, KeyboardInterrupt) as exc:
        sys.exit(f"\nError: {exc}" if str(exc) else "\nBye.")

    if not interactive:
        try:
            run_match(client, comp, teams, season_year, args.team_a, args.team_b, args)
        except (ApiError, DataError, LookupError) as exc:
            sys.exit(f"\nError: {exc}")
        return

    print(f'\n{len(teams)} teams loaded for {comp} (season {season_year}/{season_year + 1}). '
          'Type "list" to see them, "q" to quit.\n')
    while True:
        try:
            name_a = _prompt_team("Team A (home)", teams)
            name_b = _prompt_team("Team B (away)", teams)
            run_match(client, comp, teams, season_year, name_a, name_b, args)
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return
        except (ApiError, DataError, LookupError) as exc:
            print(f"\nError: {exc}\n")
            continue
        try:
            if input("\nAnother match? [Y/n]: ").strip().lower().startswith("n"):
                return
        except (EOFError, KeyboardInterrupt):
            return
        print()


if __name__ == "__main__":
    main()
