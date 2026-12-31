"""
ScoreMind AI - Moteur Backend IA (ESPN Parallèle + Météo Open-Meteo + Absents & Stars + Gemini Search + Modèle Poisson HT/FT)
Calcule les espérances de buts (lambda_home, lambda_away), les probabilités d'issue (1/N/2) calibrées,
les lignes de buts & BTTS (strictement limitées aux bookmakers FR via The Odds API h2h, totals & alternate_totals,
avec fallback API-Football sur la ligne 2.5 si absente),
les résultats à la mi-temps (HT), un score de confiance sur 100 et une note en étoiles (1 à 5),
une analyse détaillée et les 3 paris les plus sûrs par match.
Bascule automatiquement le pronostic principal sur l'option ayant le plus fort taux de confiance
(Double Chance, buts, BTTS, HT ou 1N2) avec plancher de cote à @1.30 et poids renforcé sur la value (edge).
Fige les combinés quotidiens de 11h00 dans Supabase (-999998), évalue les résultats FT (WON/LOST),
enregistre les quotas & statistiques par marché (-999999), gère le rafraîchissement ponctuel des cotes demandé
par l'Admin, et fige strictement LIVE / FT.
"""

import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
try:
    from zoneinfo import ZoneInfo
    PARIS_TZ = ZoneInfo("Europe/Paris")
except Exception:
    PARIS_TZ = timezone(timedelta(hours=1))
from threading import Lock, Semaphore
from typing import Dict, List, Optional, Tuple

import requests

# Identifiants techniques réservés dans `predictions`
QUOTA_STATUS_FIXTURE_ID = -999999
DAILY_COMBOS_FIXTURE_ID = -999998

# Clés bookmakers français agréés ANJ dans The Odds API (regions="fr")
FRENCH_BOOKMAKER_KEYS = {
    "winamax_fr",
    "betclic_fr",
    "unibet_fr",
    "parionssport_fr",
    "pmu_fr",
    "zebet_fr",
    "netbet_fr",
}

FRENCH_BOOKMAKER_LABELS = {
    "winamax_fr": "Winamax",
    "betclic_fr": "Betclic",
    "unibet_fr": "Unibet",
    "parionssport_fr": "Parions Sport",
    "pmu_fr": "PMU Sport",
    "zebet_fr": "ZEbet",
    "netbet_fr": "NetBet",
}

def _resolve_best_bookmaker_for_pick(bms: Dict, pick_str: str, home_name: str, away_name: str) -> Tuple[Optional[str], Optional[float]]:
    if not isinstance(bms, dict) or not bms or not pick_str:
        return None, None
    p_low = str(pick_str).lower()
    entry = None
    if f"victoire {home_name}".lower() in p_low:
        entry = bms.get("home")
    elif f"victoire {away_name}".lower() in p_low:
        entry = bms.get("away")
    elif "match nul" in p_low:
        entry = bms.get("draw")
    elif "plus de" in p_low:
        m_num = re.search(r"([0-9]+\.[0-9]+)", p_low)
        if m_num:
            entry = bms.get("over_" + m_num.group(1))
    elif "moins de" in p_low:
        m_num = re.search(r"([0-9]+\.[0-9]+)", p_low)
        if m_num:
            entry = bms.get("under_" + m_num.group(1))
    if isinstance(entry, dict) and entry.get("bookmaker") and entry.get("odd"):
        return str(entry["bookmaker"]), float(entry["odd"])
    return None, None


def _format_bookmaker_label(bm: Dict) -> str:
    key = (bm.get("key") or "").lower().strip()
    if key in FRENCH_BOOKMAKER_LABELS:
        return FRENCH_BOOKMAKER_LABELS[key]
    title = (bm.get("title") or key or "").strip()
    return title.replace(" (FR)", "").strip() or "Bookmaker FR"


# Bookmakers internationaux "Sharp" utilisés uniquement comme référence de probabilité réelle (jamais affichés)
SHARP_BOOKMAKER_KEYS = {
    "pinnacle",
    "betfair_ex_eu",
    "matchbook",
    "sbobet",
}

# Réglages d'ajustement par marché (modifiable selon les retours du bilan réel)
MARKET_BIAS_OVERRIDES: Dict[str, float] = {
    "Issue du match (1N2)": -1.5,
    "Double Chance": 3.5,
    "Nombre de buts (FT)": 0.0,
    "Les 2 équipes marquent (BTTS)": 0.5,
    "Résultat Mi-Temps (HT)": -5.0,
}

# Seuils de buts (+ / -) autorisés uniquement : 0.5 à 5.5 par pas de 1.0
ALLOWED_GOAL_LINES = {"0.5", "1.5", "2.5", "3.5", "4.5", "5.5"}

# Profils statistiques par championnat (moyenne de buts, corrélation Dixon-Coles rho, avantage domicile)
LEAGUE_PROFILES: Dict[str, Dict[str, float]] = {
    "fra.1": {"avg_goals": 2.60, "rho": -0.11, "home_adv": 1.12},
    "fra.coupe_de_france": {"avg_goals": 2.65, "rho": -0.09, "home_adv": 1.08},
    "eng.1": {"avg_goals": 2.95, "rho": -0.09, "home_adv": 1.11},
    "eng.fa": {"avg_goals": 2.80, "rho": -0.09, "home_adv": 1.08},
    "eng.league_cup": {"avg_goals": 2.85, "rho": -0.09, "home_adv": 1.08},
    "esp.1": {"avg_goals": 2.52, "rho": -0.12, "home_adv": 1.14},
    "esp.copa_del_rey": {"avg_goals": 2.60, "rho": -0.10, "home_adv": 1.09},
    "ita.1": {"avg_goals": 2.58, "rho": -0.12, "home_adv": 1.11},
    "ita.coppa_italia": {"avg_goals": 2.55, "rho": -0.11, "home_adv": 1.09},
    "ger.1": {"avg_goals": 3.15, "rho": -0.08, "home_adv": 1.12},
    "ger.dfb_pokal": {"avg_goals": 3.10, "rho": -0.08, "home_adv": 1.09},
    "por.1": {"avg_goals": 2.68, "rho": -0.11, "home_adv": 1.13},
    "ned.1": {"avg_goals": 3.12, "rho": -0.08, "home_adv": 1.12},
    "bel.1": {"avg_goals": 2.88, "rho": -0.09, "home_adv": 1.12},
    "tur.1": {"avg_goals": 2.82, "rho": -0.10, "home_adv": 1.15},
    "bra.1": {"avg_goals": 2.45, "rho": -0.13, "home_adv": 1.16},
    "usa.1": {"avg_goals": 2.98, "rho": -0.08, "home_adv": 1.15},
    "mex.1": {"avg_goals": 2.78, "rho": -0.10, "home_adv": 1.14},
    "uefa.champions": {"avg_goals": 2.95, "rho": -0.09, "home_adv": 1.10},
    "uefa.europa": {"avg_goals": 2.82, "rho": -0.10, "home_adv": 1.11},
    "uefa.europa.conf": {"avg_goals": 2.78, "rho": -0.10, "home_adv": 1.11},
}
DEFAULT_LEAGUE_PROFILE = {"avg_goals": 2.70, "rho": -0.10, "home_adv": 1.12}

# Stades à forte spécificité (Altitude extrême ou Pelouse synthétique) donnant un avantage domicile mesurable
SPECIAL_VENUES: Dict[str, Dict] = {
    # Altitude (Liga MX / Amériques)
    "toluca": {"type": "altitude", "home_mult": 1.07, "away_mult": 0.92, "label": "Altitude élevée (Toluca ~2660m)"},
    "nemesio diez": {"type": "altitude", "home_mult": 1.07, "away_mult": 0.92, "label": "Altitude élevée (Toluca ~2660m)"},
    "azteca": {"type": "altitude", "home_mult": 1.05, "away_mult": 0.94, "label": "Altitude (Mexico ~2240m)"},
    "universitario": {"type": "altitude", "home_mult": 1.04, "away_mult": 0.95, "label": "Altitude (Mexico)"},
    "pachuca": {"type": "altitude", "home_mult": 1.06, "away_mult": 0.93, "label": "Altitude élevée (Pachuca ~2430m)"},
    "hidalgo": {"type": "altitude", "home_mult": 1.06, "away_mult": 0.93, "label": "Altitude élevée (Pachuca ~2430m)"},
    "puebla": {"type": "altitude", "home_mult": 1.05, "away_mult": 0.94, "label": "Altitude (Puebla ~2140m)"},
    "cuauhtemoc": {"type": "altitude", "home_mult": 1.05, "away_mult": 0.94, "label": "Altitude (Puebla ~2140m)"},
    "colorado": {"type": "altitude", "home_mult": 1.05, "away_mult": 0.94, "label": "Altitude (Denver ~1600m)"},
    "salt lake": {"type": "altitude", "home_mult": 1.04, "away_mult": 0.95, "label": "Altitude (Salt Lake City ~1300m)"},
    # Pelouse synthétique (Europe & MLS)
    "aspmyra": {"type": "turf", "home_mult": 1.08, "away_mult": 0.91, "label": "Pelouse synthétique & climat nordique (Bodø/Glimt)"},
    "bodo": {"type": "turf", "home_mult": 1.08, "away_mult": 0.91, "label": "Pelouse synthétique (Bodø/Glimt)"},
    "wankdorf": {"type": "turf", "home_mult": 1.05, "away_mult": 0.95, "label": "Pelouse synthétique (Young Boys Berne)"},
    "lumen field": {"type": "turf", "home_mult": 1.04, "away_mult": 0.96, "label": "Pelouse synthétique (Seattle)"},
    "bc place": {"type": "turf", "home_mult": 1.04, "away_mult": 0.96, "label": "Pelouse synthétique (Vancouver)"},
    "mercedes-benz": {"type": "turf", "home_mult": 1.03, "away_mult": 0.97, "label": "Pelouse synthétique (Atlanta)"},
    "gillette": {"type": "turf", "home_mult": 1.03, "away_mult": 0.97, "label": "Pelouse synthétique (New England)"},
    "providence park": {"type": "turf", "home_mult": 1.04, "away_mult": 0.96, "label": "Pelouse synthétique (Portland)"},
}

# Profils d'arbitres majeurs (Ligue 1, Top 5 Europe & UEFA)
# style="strict" : hache le jeu, beaucoup de fautes/cartons -> léger malus buts ouverts (favorable Under), hausse légère penaltys
# style="fluid"  : laisse jouer, peu d'interruptions -> léger bonus rythme / Over / BTTS
REFEREE_PROFILES: Dict[str, Dict] = {
    # France (Ligue 1)
    "clement turpin": {"style": "fluid", "goals_mult": 1.03, "label": "Arbitre permissif / jeu fluide"},
    "clément turpin": {"style": "fluid", "goals_mult": 1.03, "label": "Arbitre permissif / jeu fluide"},
    "francois letexier": {"style": "strict", "goals_mult": 0.97, "label": "Arbitre strict (fautes/cartons fréquents)"},
    "françois letexier": {"style": "strict", "goals_mult": 0.97, "label": "Arbitre strict (fautes/cartons fréquents)"},
    "benoit bastien": {"style": "strict", "goals_mult": 0.96, "label": "Arbitre strict / rythme haché"},
    "benoît bastien": {"style": "strict", "goals_mult": 0.96, "label": "Arbitre strict / rythme haché"},
    "jerome brisard": {"style": "strict", "goals_mult": 0.97, "label": "Arbitre strict"},
    "jérôme brisard": {"style": "strict", "goals_mult": 0.97, "label": "Arbitre strict"},
    "ruddy buquet": {"style": "strict", "goals_mult": 0.96, "label": "Arbitre très strict (cartons élevés)"},
    "stephanie frappart": {"style": "strict", "goals_mult": 0.97, "label": "Arbitre strict"},
    "stéphanie frappart": {"style": "strict", "goals_mult": 0.97, "label": "Arbitre strict"},
    "willy delajod": {"style": "fluid", "goals_mult": 1.02, "label": "Arbitre plutôt fluide"},
    # Angleterre (Premier League)
    "michael oliver": {"style": "fluid", "goals_mult": 1.03, "label": "Arbitre fluide (laisse jouer)"},
    "anthony taylor": {"style": "strict", "goals_mult": 0.97, "label": "Arbitre strict (cartons/penaltys)"},
    "simon hooper": {"style": "fluid", "goals_mult": 1.02, "label": "Arbitre fluide"},
    "chris kavanagh": {"style": "strict", "goals_mult": 0.97, "label": "Arbitre strict"},
    "stuart attwell": {"style": "strict", "goals_mult": 0.97, "label": "Arbitre strict"},
    # Espagne (LaLiga)
    "jesus gil manzano": {"style": "strict", "goals_mult": 0.95, "label": "Arbitre très strict (rythme haché)"},
    "jesús gil manzano": {"style": "strict", "goals_mult": 0.95, "label": "Arbitre très strict (rythme haché)"},
    "jose maria sanchez martinez": {"style": "strict", "goals_mult": 0.96, "label": "Arbitre strict (cartons élevés)"},
    "alejandro hernandez": {"style": "strict", "goals_mult": 0.96, "label": "Arbitre strict"},
    "ricardo de burgos": {"style": "fluid", "goals_mult": 1.02, "label": "Arbitre plutôt fluide"},
    # Italie (Serie A)
    "daniele orsato": {"style": "strict", "goals_mult": 0.96, "label": "Arbitre strict"},
    "marco guida": {"style": "strict", "goals_mult": 0.97, "label": "Arbitre strict"},
    "davide massa": {"style": "strict", "goals_mult": 0.96, "label": "Arbitre strict"},
    "maurizio mariani": {"style": "fluid", "goals_mult": 1.02, "label": "Arbitre fluide"},
    # Allemagne (Bundesliga) & UEFA
    "felix zwayer": {"style": "strict", "goals_mult": 0.97, "label": "Arbitre strict"},
    "daniel siebert": {"style": "strict", "goals_mult": 0.97, "label": "Arbitre strict"},
    "deniz aytekin": {"style": "fluid", "goals_mult": 1.03, "label": "Arbitre fluide (jeu ouvert)"},
    "szymon marciniak": {"style": "fluid", "goals_mult": 1.03, "label": "Arbitre UEFA fluide (laisse jouer)"},
    "slavko vincic": {"style": "strict", "goals_mult": 0.97, "label": "Arbitre UEFA strict"},
    "slavko vinčić": {"style": "strict", "goals_mult": 0.97, "label": "Arbitre UEFA strict"},
    "danny makkelie": {"style": "fluid", "goals_mult": 1.03, "label": "Arbitre UEFA fluide"},
    "istvan kovacs": {"style": "strict", "goals_mult": 0.96, "label": "Arbitre UEFA très strict"},
    "istván kovács": {"style": "strict", "goals_mult": 0.96, "label": "Arbitre UEFA très strict"},
}

# Statistiques globales de consommation API durant une exécution
API_USAGE_STATS = {
    "gemini_calls": 0,
    "gemini_cache_hits": 0,
    "odds_api_calls": 0,
    "odds_cache_hits": 0,
    "odds_requests_remaining": "N/A",
    "odds_requests_used": "N/A",
}
GEMINI_QUOTA_EXHAUSTED = False

try:
    from google import genai
    from google.genai import types
    HAS_GENAI_SDK = True
except ImportError:
    HAS_GENAI_SDK = False

SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip()
SUPABASE_SERVICE_KEY = os.environ.get("SUPABASE_SERVICE_KEY", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
ODDS_API_KEY = os.environ.get("ODDS_API_KEY", "").strip()
API_FOOTBALL_KEY = os.environ.get("API_FOOTBALL_KEY", "").strip()
API_FOOTBALL_BASE = "https://v3.football.api-sports.io"

API_FOOTBALL_QUOTA = {
    "used_this_run": 0,
    "remaining_daily": None,
    "limit_per_minute": None,
    "remaining_per_minute": None,
    "matches_enriched": 0,
    "last_error": None,
}
_APIFB_LOCK = Lock()
_APIFB_RATE_LIMITED_THIS_RUN = False
_APIFB_FIXTURES_DATE_CACHE: Dict[str, List[Dict]] = {}
_APIFB_H2H_CACHE: Dict[str, Dict] = {}
_APIFB_TEAM_STATS_CACHE: Dict[str, Dict] = {}
_APIFB_EXTRA_ODDS_CACHE: Dict[str, Dict] = {}
MAX_APIFB_H2H_PER_RUN = 15
MAX_APIFB_TEAM_STATS_PER_RUN = 15
MAX_APIFB_EXTRA_ODDS_PER_RUN = 15
MAX_APIFB_LINEUPS_PER_RUN = int(os.environ.get("MAX_APIFB_LINEUPS_PER_RUN", "60") or "60")
_APIFB_H2H_CALLS_THIS_RUN = 0
_APIFB_TEAM_STATS_CALLS_THIS_RUN = 0
_APIFB_EXTRA_ODDS_CALLS_THIS_RUN = 0
_APIFB_LINEUPS_CALLS_THIS_RUN = 0
_APIFB_LINEUPS_CACHE: Dict[str, Dict] = {}

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/126.0.0.0",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
}

ESPN_LEAGUES: List[Tuple[str, str]] = [
    ("fra.1", "Ligue 1 • France"),
    ("fra.coupe_de_france", "Coupe de France • France"),
    ("eng.1", "Premier League • Angleterre"),
    ("eng.fa", "FA Cup • Angleterre"),
    ("eng.league_cup", "EFL Cup • Angleterre"),
    ("esp.1", "LaLiga • Espagne"),
    ("esp.copa_del_rey", "Copa del Rey • Espagne"),
    ("ita.1", "Serie A • Italie"),
    ("ita.coppa_italia", "Coppa Italia • Italie"),
    ("ger.1", "Bundesliga • Allemagne"),
    ("ger.dfb_pokal", "DFB-Pokal • Allemagne"),
    ("por.1", "Liga Portugal • Portugal"),
    ("ned.1", "Eredivisie • Pays-Bas"),
    ("bel.1", "Jupiler Pro League • Belgique"),
    ("tur.1", "Süper Lig • Turquie"),
    ("bra.1", "Brasileirão Série A • Brésil"),
    ("usa.1", "MLS • États-Unis & Canada"),
    ("mex.1", "Liga MX • Mexique"),
    ("uefa.champions", "Ligue des Champions • UEFA"),
    ("uefa.europa", "Europa League • UEFA"),
    ("uefa.europa.conf", "Conference League • UEFA"),
]

CUP_TO_DOMESTIC_SLUGS: Dict[str, List[str]] = {
    "fra.coupe_de_france": ["fra.1", "fra.2"],
    "eng.fa": ["eng.1", "eng.2"],
    "eng.league_cup": ["eng.1", "eng.2"],
    "esp.copa_del_rey": ["esp.1", "esp.2"],
    "ita.coppa_italia": ["ita.1", "ita.2"],
    "ger.dfb_pokal": ["ger.1", "ger.2"],
}

_GEO_CACHE: Dict[str, Optional[Tuple[float, float]]] = {}
_ROSTER_CACHE: Dict[str, Dict] = {}
_ODDS_API_CACHE: Dict[str, List[Dict]] = {}
_ALT_TOTALS_CACHE: Dict[str, Dict[str, Dict[str, float]]] = {}
_FR_BTTS_CACHE: Dict[str, Dict[str, float]] = {}
_GEMINI_SEM = Semaphore(3)
_RESOLVED_GEMINI_MODEL: Optional[str] = None
_FAILED_GEMINI_MODELS: set = set()

# Économie stricte Gemini :
# - Plafond strict par run (ex. 12 appels max)
# - Google Search activé UNIQUEMENT sur le créneau matinal (08h30–11h15 Europe/Paris) ET sur les ligues/coupes majeures
MAX_GEMINI_CALLS_PER_RUN = int(os.environ.get("MAX_GEMINI_CALLS_PER_RUN", "12") or "12")
GEMINI_PRIORITY_SLUGS = {
    "fra.1",
    "fra.coupe_de_france",
    "eng.1",
    "eng.fa",
    "eng.league_cup",
    "esp.1",
    "esp.copa_del_rey",
    "ita.1",
    "ita.coppa_italia",
    "ger.1",
    "ger.dfb_pokal",
    "uefa.champions",
    "uefa.europa",
    "uefa.europa.conf",
}

ESPN_TO_ODDS_SPORT_KEY: Dict[str, str] = {
    "fra.1": "soccer_france_ligue_one",
    "fra.coupe_de_france": "soccer_france_coupe_de_france",
    "eng.1": "soccer_epl",
    "eng.fa": "soccer_fa_cup",
    "eng.league_cup": "soccer_england_efl_cup",
    "esp.1": "soccer_spain_la_liga",
    "esp.copa_del_rey": "soccer_spain_copa_del_rey",
    "ita.1": "soccer_italy_serie_a",
    "ita.coppa_italia": "soccer_italy_coppa_italia",
    "ger.1": "soccer_germany_bundesliga",
    "ger.dfb_pokal": "soccer_germany_dfb_pokal",
    "por.1": "soccer_portugal_primeira_liga",
    "ned.1": "soccer_netherlands_eredivisie",
    "bel.1": "soccer_belgium_first_div",
    "tur.1": "soccer_turkey_super_league",
    "bra.1": "soccer_brazil_campeonato",
    "usa.1": "soccer_usa_mls",
    "mex.1": "soccer_mexico_ligamx",
    "uefa.champions": "soccer_uefa_champs_league",
    "uefa.europa": "soccer_uefa_europa_league",
    "uefa.europa.conf": "soccer_uefa_europa_conference_league",
}


def stars_from_confidence(score: float) -> int:
    """Convertit un score de confiance (0-100) ou une probabilité en note de 1 à 5 étoiles."""
    val = float(score or 0.0)
    if val >= 80.0:
        return 5
    if val >= 68.0:
        return 4
    if val >= 56.0:
        return 3
    if val >= 45.0:
        return 2
    return 1


def sharpen_three_way(p1: float, pn: float, p2: float, gamma: float = 1.04) -> Tuple[float, float, float]:
    """
    Calibration douce pour préserver la fidélité des probabilités réelles
    sans gonfler artificiellement les favoris.
    """
    a1 = max(0.03, float(p1)) ** gamma
    an = max(0.03, float(pn)) ** gamma
    a2 = max(0.03, float(p2)) ** gamma
    tot = a1 + an + a2
    r1 = max(0.05, min(0.88, a1 / tot))
    rn = max(0.08, min(0.42, an / tot))
    r2 = max(0.05, min(0.88, a2 / tot))
    s = r1 + rn + r2
    return r1 / s, rn / s, r2 / s


def is_bettable_in_france(slug: str, league_label: str, event_name: str = "", stage_text: str = "") -> bool:
    """
    Vérifie si la compétition / phase est ouverte aux paris sportifs en France.
    Pour la Coupe du Roi (esp.copa_del_rey), exclut les tours préliminaires (1er/2e/3e tour)
    et autorise à partir des 16es de finale (Round of 32 / Last 32 / 4th round et tours suivants).
    """
    if slug == "esp.copa_del_rey" or "copa del rey" in str(league_label or "").lower():
        combined = f"{event_name} {stage_text}".lower().strip()
        excluded_phases = (
            "preliminary", "préliminaire",
            "qualifying", "qualification",
            "1st round", "first round", "1er tour", "premier tour",
            "2nd round", "second round", "2e tour", "deuxième tour",
            "3rd round", "third round", "3e tour", "troisième tour",
        )
        if any(ex in combined for ex in excluded_phases):
            return False

        allowed_phases = (
            "round of 32", "last 32", "4th round", "fourth round", "16e", "16èmes", "seizième",
            "round of 16", "last 16", "8e", "8èmes", "huitième",
            "quarter", "quart",
            "semi", "demi",
            "final", "finale",
        )
        if any(p in combined for p in allowed_phases):
            return True

        return True

    return True


TEAM_ALIASES: Dict[str, str] = {
    "paris saint germain": "psg",
    "paris sg": "psg",
    "olympique de marseille": "marseille",
    "olympique marseille": "marseille",
    "olympique lyonnais": "lyon",
    "olympique de lyon": "lyon",
    "as monaco": "monaco",
    "losc lille": "lille",
    "stade rennais": "rennes",
    "ogc nice": "nice",
    "rc lens": "lens",
    "stade brestois": "brest",
    "inter milan": "intermilan",
    "fc internazionale": "intermilan",
    "internazionale": "intermilan",
    "ac milan": "acmilan",
    "manchester united": "manutd",
    "manchester city": "mancity",
    "tottenham hotspur": "tottenham",
    "newcastle united": "newcastle",
    "west ham united": "westham",
    "wolverhampton wanderers": "wolves",
    "nottingham forest": "nottingham",
    "atletico madrid": "atleticomadrid",
    "atlético madrid": "atleticomadrid",
    "atletico de madrid": "atleticomadrid",
    "athletic bilbao": "athleticbilbao",
    "athletic club": "athleticbilbao",
    "real betis": "betis",
    "real sociedad": "realsociedad",
    "bayern munich": "bayern",
    "bayern munchen": "bayern",
    "bayern münchen": "bayern",
    "borussia dortmund": "dortmund",
    "bayer leverkusen": "leverkusen",
    "rb leipzig": "leipzig",
    "eintracht frankfurt": "frankfurt",
    "sporting cp": "sportingportugal",
    "sporting lisbon": "sportingportugal",
}

def _norm_team(name: str) -> str:
    raw_clean = re.sub(r"[^a-z0-9àâäéèêëîïôöùûüçñ]+", " ", (name or "").lower()).strip()
    if raw_clean in TEAM_ALIASES:
        return TEAM_ALIASES[raw_clean]
    txt = f" {raw_clean} "
    for token in (
        " fc ", " cf ", " sc ", " ac ", " as ", " rc ", " cd ", " ud ", " sd ", " bv ",
        " afc ", " bfc ", " vfb ", " vfl ", " rb ", " 1 ", " club ", " fk ", " sk ", " nk "
    ):
        txt = txt.replace(token, " ")
    compact = re.sub(r"[^a-z0-9]+", "", txt)
    return compact


def _norm_player(name: str) -> str:
    base = re.sub(r"\(.*?\)", "", str(name or "")).lower().strip()
    return re.sub(r"[^a-z0-9]+", "", base)


def _apifb_get(path: str, params: Optional[Dict] = None) -> Optional[Dict]:
    """Requête GET vers API-Football v3 sérialisée par verrou avec arrêt immédiat sur rateLimit."""
    global _APIFB_RATE_LIMITED_THIS_RUN
    if not API_FOOTBALL_KEY or _APIFB_RATE_LIMITED_THIS_RUN:
        return None
    if API_FOOTBALL_QUOTA["remaining_daily"] is not None and API_FOOTBALL_QUOTA["remaining_daily"] <= 0:
        return None

    query = urllib.parse.urlencode(params or {})
    url = f"{API_FOOTBALL_BASE}{path}" + (f"?{query}" if query else "")
    req = urllib.request.Request(
        url,
        headers={
            "x-apisports-key": API_FOOTBALL_KEY,
            "Accept": "application/json",
        },
        method="GET",
    )

    with _APIFB_LOCK:
        if _APIFB_RATE_LIMITED_THIS_RUN:
            return None
        if API_FOOTBALL_QUOTA["used_this_run"] > 0:
            time.sleep(0.75)

        API_FOOTBALL_QUOTA["used_this_run"] += 1
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                hdrs = resp.headers
                rem_day = hdrs.get("x-ratelimit-requests-remaining")
                lim_min = hdrs.get("x-ratelimit-limit") or hdrs.get("X-RateLimit-Limit")
                rem_min = hdrs.get("x-ratelimit-remaining") or hdrs.get("X-RateLimit-Remaining")
                if rem_day is not None and str(rem_day).isdigit():
                    API_FOOTBALL_QUOTA["remaining_daily"] = int(rem_day)
                if lim_min is not None and str(lim_min).isdigit():
                    API_FOOTBALL_QUOTA["limit_per_minute"] = int(lim_min)
                if rem_min is not None and str(rem_min).isdigit():
                    API_FOOTBALL_QUOTA["remaining_per_minute"] = int(rem_min)

                raw = resp.read().decode("utf-8", errors="replace")
                data = json.loads(raw) if raw else {}
                errors = data.get("errors")
                if errors:
                    err_str = str(errors)
                    API_FOOTBALL_QUOTA["last_error"] = err_str[:180]
                    if "ratelimit" in err_str.lower() or "too many requests" in err_str.lower():
                        _APIFB_RATE_LIMITED_THIS_RUN = True
                    return None
                return data
        except Exception as exc:
            err_str = str(exc)
            API_FOOTBALL_QUOTA["last_error"] = err_str[:180]
            if "429" in err_str or "ratelimit" in err_str.lower() or "too many requests" in err_str.lower():
                _APIFB_RATE_LIMITED_THIS_RUN = True
            return None


def _apifb_parse_ou_label(label: str) -> Tuple[Optional[str], Optional[str]]:
    """Convertit un libellé type 'Over 2.5' / 'Under 2.5' en ('2.5', 'over'|'under')."""
    low = (label or "").strip().lower().replace(",", ".")
    side = None
    if low.startswith("over"):
        side = "over"
    elif low.startswith("under"):
        side = "under"
    if not side:
        return None, None
    for token in low.split()[1:]:
        try:
            val = float(token)
            return f"{val:.1f}", side
        except ValueError:
            continue
    return None, None


def _apifb_get_fixtures_for_date(date_str: str) -> List[Dict]:
    if date_str in _APIFB_FIXTURES_DATE_CACHE:
        return _APIFB_FIXTURES_DATE_CACHE[date_str]
    data = _apifb_get("/fixtures", {"date": date_str})
    items = (data or {}).get("response") or []
    _APIFB_FIXTURES_DATE_CACHE[date_str] = items
    return items


def fetch_apifootball_h2h_for_match(
    home_name: str,
    away_name: str,
    kickoff_iso: Optional[str] = None,
) -> Dict:
    """
    Récupère les 5 dernières confrontations directes (H2H) via API-Football
    pour enrichir le modèle statistique pur (plafonné par run et mis en cache 24h).
    """
    global _APIFB_H2H_CALLS_THIS_RUN
    if not API_FOOTBALL_KEY or _APIFB_H2H_CALLS_THIS_RUN >= MAX_APIFB_H2H_PER_RUN:
        return {}
    if API_FOOTBALL_QUOTA["remaining_daily"] is not None and API_FOOTBALL_QUOTA["remaining_daily"] <= 50:
        return {}

    target_h = _norm_team(home_name)
    target_a = _norm_team(away_name)
    if not target_h or not target_a:
        return {}

    cache_key = f"{target_h}::{target_a}"
    if cache_key in _APIFB_H2H_CACHE:
        return _APIFB_H2H_CACHE[cache_key]

    date_str = (kickoff_iso or "")[:10]
    if len(date_str) != 10:
        date_str = time.strftime("%Y-%m-%d", time.gmtime())

    fixtures = _apifb_get_fixtures_for_date(date_str)
    home_id, away_id = None, None
    for fx in fixtures:
        teams = fx.get("teams") or {}
        h_obj = teams.get("home") or {}
        a_obj = teams.get("away") or {}
        h_n = _norm_team(h_obj.get("name") or "")
        a_n = _norm_team(a_obj.get("name") or "")
        if h_n and a_n and (target_h in h_n or h_n in target_h) and (target_a in a_n or a_n in target_a):
            home_id = h_obj.get("id")
            away_id = a_obj.get("id")
            break

    if not home_id or not away_id:
        _APIFB_H2H_CACHE[cache_key] = {}
        return {}

    _APIFB_H2H_CALLS_THIS_RUN += 1
    h2h_data = _apifb_get("/fixtures/headtohead", {"h2h": f"{home_id}-{away_id}", "last": 5})
    resp = (h2h_data or {}).get("response") or []
    if not resp:
        _APIFB_H2H_CACHE[cache_key] = {}
        return {}

    h_wins, a_wins, draws, tot_goals, btts_cnt, valid_n = 0, 0, 0, 0, 0, 0
    for item in resp:
        goals = item.get("goals") or {}
        gh, ga = goals.get("home"), goals.get("away")
        if gh is None or ga is None:
            continue
        teams = item.get("teams") or {}
        cur_h_id = (teams.get("home") or {}).get("id")
        gh_i, ga_i = int(gh), int(ga)
        valid_n += 1
        tot_goals += gh_i + ga_i
        if gh_i > 0 and ga_i > 0:
            btts_cnt += 1
        if gh_i == ga_i:
            draws += 1
        elif (cur_h_id == home_id and gh_i > ga_i) or (cur_h_id == away_id and ga_i > gh_i):
            h_wins += 1
        else:
            a_wins += 1

    out_h2h = {}
    if valid_n >= 2:
        out_h2h = {
            "sample": valid_n,
            "home_win_rate": round(h_wins / valid_n, 3),
            "away_win_rate": round(a_wins / valid_n, 3),
            "draw_rate": round(draws / valid_n, 3),
            "avg_goals": round(tot_goals / valid_n, 2),
            "btts_rate": round(btts_cnt / valid_n, 3),
        }
    _APIFB_H2H_CACHE[cache_key] = out_h2h
    return out_h2h

def fetch_apifootball_team_domination_stats(
    team_name: str,
    home_name: str,
    away_name: str,
    kickoff_iso: Optional[str] = None,
) -> Dict:
    """
    Récupère les statistiques avancées d'équipe via API-Football (/teams/statistics) :
    clean sheets, matchs sans marquer, et part des buts inscrits en 1re mi-temps (0-45 min).
    """
    global _APIFB_TEAM_STATS_CALLS_THIS_RUN
    if not API_FOOTBALL_KEY or _APIFB_TEAM_STATS_CALLS_THIS_RUN >= MAX_APIFB_TEAM_STATS_PER_RUN:
        return {}
    if API_FOOTBALL_QUOTA["remaining_daily"] is not None and API_FOOTBALL_QUOTA["remaining_daily"] <= 50:
        return {}

    t_norm = _norm_team(team_name)
    h_norm = _norm_team(home_name)
    a_norm = _norm_team(away_name)
    if not t_norm or not h_norm or not a_norm:
        return {}

    if t_norm in _APIFB_TEAM_STATS_CACHE:
        return _APIFB_TEAM_STATS_CACHE[t_norm]

    date_str = (kickoff_iso or "")[:10]
    if len(date_str) != 10:
        date_str = time.strftime("%Y-%m-%d", time.gmtime())

    fixtures = _apifb_get_fixtures_for_date(date_str)
    team_id, league_id, season = None, None, None
    for fx in fixtures:
        teams = fx.get("teams") or {}
        h_obj = teams.get("home") or {}
        a_obj = teams.get("away") or {}
        hn = _norm_team(h_obj.get("name") or "")
        an = _norm_team(a_obj.get("name") or "")
        if hn and an and (h_norm in hn or hn in h_norm) and (a_norm in an or an in a_norm):
            lg_obj = fx.get("league") or {}
            league_id = lg_obj.get("id")
            season = lg_obj.get("season")
            team_id = h_obj.get("id") if t_norm == h_norm else a_obj.get("id")
            break

    if not team_id or not league_id or not season:
        _APIFB_TEAM_STATS_CACHE[t_norm] = {}
        return {}

    _APIFB_TEAM_STATS_CALLS_THIS_RUN += 1
    data = _apifb_get("/teams/statistics", {"team": team_id, "league": league_id, "season": season})
    resp = (data or {}).get("response") or {}
    if not isinstance(resp, dict) or not resp:
        _APIFB_TEAM_STATS_CACHE[t_norm] = {}
        return {}

    played_tot = int(((resp.get("fixtures") or {}).get("played") or {}).get("total") or 0)
    if played_tot < 4:
        _APIFB_TEAM_STATS_CACHE[t_norm] = {}
        return {}

    cs_tot = int((resp.get("clean_sheet") or {}).get("total") or 0)
    fts_tot = int((resp.get("failed_to_score") or {}).get("total") or 0)

    # Part des buts marqués en 1re mi-temps (0-15, 16-30, 31-45)
    g_min = ((resp.get("goals") or {}).get("for") or {}).get("minute") or {}
    ht_goals = 0
    ft_goals = 0
    for slot_k, slot_v in g_min.items():
        if not isinstance(slot_v, dict):
            continue
        cnt = int(slot_v.get("total") or 0)
        ft_goals += cnt
        if slot_k in ("0-15", "16-30", "31-45"):
            ht_goals += cnt
    ht_goal_share = round(ht_goals / ft_goals, 3) if ft_goals >= 5 else None

    out_stats = {
        "played": played_tot,
        "clean_sheet_rate": round(cs_tot / played_tot, 3),
        "failed_to_score_rate": round(fts_tot / played_tot, 3),
        "ht_goal_share": ht_goal_share,
    }
    _APIFB_TEAM_STATS_CACHE[t_norm] = out_stats
    return out_stats


def fetch_apifootball_dc_btts_odds(
    home_name: str,
    away_name: str,
    kickoff_iso: Optional[str] = None,
) -> Dict:
    """
    Récupère les vraies cotes Double Chance (bet=12) et BTTS (bet=8) via API-Football
    pour remplacer les estimations mathématiques et permettre un vrai calcul d'EV.
    """
    global _APIFB_EXTRA_ODDS_CALLS_THIS_RUN
    if not API_FOOTBALL_KEY or _APIFB_EXTRA_ODDS_CALLS_THIS_RUN >= MAX_APIFB_EXTRA_ODDS_PER_RUN:
        return {}
    if API_FOOTBALL_QUOTA["remaining_daily"] is not None and API_FOOTBALL_QUOTA["remaining_daily"] <= 50:
        return {}

    target_h = _norm_team(home_name)
    target_a = _norm_team(away_name)
    if not target_h or not target_a:
        return {}

    cache_key = f"{target_h}::{target_a}"
    if cache_key in _APIFB_EXTRA_ODDS_CACHE:
        return _APIFB_EXTRA_ODDS_CACHE[cache_key]

    date_str = (kickoff_iso or "")[:10]
    if len(date_str) != 10:
        date_str = time.strftime("%Y-%m-%d", time.gmtime())

    fixtures = _apifb_get_fixtures_for_date(date_str)
    matched_fixture_id = None
    for fx in fixtures:
        teams = fx.get("teams") or {}
        h_n = _norm_team((teams.get("home") or {}).get("name") or "")
        a_n = _norm_team((teams.get("away") or {}).get("name") or "")
        if h_n and a_n and (target_h in h_n or h_n in target_h) and (target_a in a_n or a_n in target_a):
            matched_fixture_id = (fx.get("fixture") or {}).get("id")
            break

    if not matched_fixture_id:
        _APIFB_EXTRA_ODDS_CACHE[cache_key] = {}
        return {}

    _APIFB_EXTRA_ODDS_CALLS_THIS_RUN += 1
    preferred_books = {"winamax", "betclic", "unibet", "bwin", "betsson", "parionssport"}
    dc_out: Dict[str, float] = {}
    btts_out: Dict[str, float] = {}

    for bet_id_q in (12, 8):
        odds_data = _apifb_get("/odds", {"fixture": matched_fixture_id, "bet": bet_id_q})
        resp_list = (odds_data or {}).get("response") or []
        if not resp_list:
            continue
        bookmakers = sorted(
            (resp_list[0] or {}).get("bookmakers") or [],
            key=lambda b: 0 if any(k in (b.get("name") or "").lower() for k in preferred_books) else 1,
        )
        for bk in bookmakers:
            for bet in bk.get("bets") or []:
                b_id = int(bet.get("id") or 0)
                if b_id == 12:
                    for entry in bet.get("values") or []:
                        val_low = str(entry.get("value") or "").strip().lower()
                        try:
                            o_f = round(float(str(entry.get("odd") or "0").replace(",", ".")), 2)
                        except ValueError:
                            continue
                        if o_f <= 1.01:
                            continue
                        if "home/draw" in val_low and "1X" not in dc_out:
                            dc_out["1X"] = o_f
                        elif "draw/away" in val_low and "X2" not in dc_out:
                            dc_out["X2"] = o_f
                        elif "home/away" in val_low and "12" not in dc_out:
                            dc_out["12"] = o_f
                elif b_id == 8:
                    for entry in bet.get("values") or []:
                        val_low = str(entry.get("value") or "").strip().lower()
                        try:
                            o_f = round(float(str(entry.get("odd") or "0").replace(",", ".")), 2)
                        except ValueError:
                            continue
                        if o_f <= 1.01:
                            continue
                        if val_low == "yes" and "yes" not in btts_out:
                            btts_out["yes"] = o_f
                        elif val_low == "no" and "no" not in btts_out:
                            btts_out["no"] = o_f

    res = {}
    if dc_out:
        res["double_chance"] = dc_out
    if btts_out:
        res["btts"] = btts_out
    _APIFB_EXTRA_ODDS_CACHE[cache_key] = res
    return res



def fetch_apifootball_lineups_for_match(
    home_name: str,
    away_name: str,
    kickoff_iso: Optional[str] = None,
) -> Dict:
    """
    Fallback ponctuel API-Football (/fixtures/lineups) utilisé uniquement quand
    ESPN n'a pas encore confirmé la compo dans la fenêtre d'affinage (<= 45 min).
    """
    global _APIFB_LINEUPS_CALLS_THIS_RUN
    if not API_FOOTBALL_KEY or _APIFB_LINEUPS_CALLS_THIS_RUN >= MAX_APIFB_LINEUPS_PER_RUN:
        return {}
    rem_d = API_FOOTBALL_QUOTA.get("remaining_daily")
    if rem_d is not None and int(rem_d) <= 500:
        return {}

    target_h = _norm_team(home_name)
    target_a = _norm_team(away_name)
    if not target_h or not target_a:
        return {}

    cache_key = f"{target_h}::{target_a}"
    if cache_key in _APIFB_LINEUPS_CACHE:
        return _APIFB_LINEUPS_CACHE[cache_key]

    date_str = (kickoff_iso or "")[:10]
    if len(date_str) != 10:
        date_str = time.strftime("%Y-%m-%d", time.gmtime())

    fixtures = _apifb_get_fixtures_for_date(date_str)
    matched_fixture_id = None
    for fx in fixtures:
        teams = fx.get("teams") or {}
        h_n = _norm_team((teams.get("home") or {}).get("name") or "")
        a_n = _norm_team((teams.get("away") or {}).get("name") or "")
        if h_n and a_n and (target_h in h_n or h_n in target_h) and (target_a in a_n or a_n in target_a):
            matched_fixture_id = (fx.get("fixture") or {}).get("id")
            break

    if not matched_fixture_id:
        _APIFB_LINEUPS_CACHE[cache_key] = {}
        return {}

    _APIFB_LINEUPS_CALLS_THIS_RUN += 1
    data = _apifb_get("/fixtures/lineups", {"fixture": matched_fixture_id})
    resp = (data or {}).get("response") or []
    if not isinstance(resp, list) or len(resp) < 2:
        _APIFB_LINEUPS_CACHE[cache_key] = {}
        return {}

    home_xi: List[str] = []
    away_xi: List[str] = []
    for idx_t, t_entry in enumerate(resp[:2]):
        t_name = ((t_entry.get("team") or {}).get("name") or "")
        t_norm = _norm_team(t_name)
        xi = [
            str(((p.get("player") or {}).get("name") or "")).strip()
            for p in (t_entry.get("startXI") or [])
            if ((p.get("player") or {}).get("name") or "").strip()
        ][:11]
        if (target_h and target_h in t_norm) or (idx_t == 0 and not away_xi):
            home_xi = xi
        else:
            away_xi = xi

    out = {}
    if home_xi or away_xi:
        out = {
            "confirmed": bool(home_xi and away_xi),
            "home_lineup": home_xi,
            "away_lineup": away_xi,
        }
    _APIFB_LINEUPS_CACHE[cache_key] = out
    return out


def fetch_apifootball_goals_lines_for_match(
    home_name: str,
    away_name: str,
    kickoff_iso: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Récupère les lignes Over/Under (Goals Over/Under, bet id = 5) depuis API-Football
    uniquement quand la ligne '2.5' est absente chez The Odds API.
    """
    if not API_FOOTBALL_KEY:
        return {}
    if API_FOOTBALL_QUOTA["remaining_daily"] is not None and API_FOOTBALL_QUOTA["remaining_daily"] <= 0:
        return {}

    target_h = _norm_team(home_name)
    target_a = _norm_team(away_name)
    if not target_h or not target_a:
        return {}

    date_str = (kickoff_iso or "")[:10]
    if len(date_str) != 10:
        date_str = time.strftime("%Y-%m-%d", time.gmtime())

    fixtures = _apifb_get_fixtures_for_date(date_str)
    matched_fixture_id = None

    for fx in fixtures:
        teams = fx.get("teams") or {}
        h_n = _norm_team((teams.get("home") or {}).get("name") or "")
        a_n = _norm_team((teams.get("away") or {}).get("name") or "")
        if h_n and a_n and (target_h in h_n or h_n in target_h) and (target_a in a_n or a_n in target_a):
            matched_fixture_id = (fx.get("fixture") or {}).get("id")
            break

    if not matched_fixture_id:
        return {}

    odds_data = _apifb_get("/odds", {"fixture": matched_fixture_id, "bet": 5})
    resp_list = (odds_data or {}).get("response") or []
    if not resp_list:
        return {}

    preferred_books = {"winamax", "betclic", "unibet", "bwin", "betsson", "parionssport"}
    bookmakers = sorted(
        (resp_list[0] or {}).get("bookmakers") or [],
        key=lambda b: 0 if any(k in (b.get("name") or "").lower() for k in preferred_books) else 1,
    )

    collected: Dict[str, Dict[str, float]] = {}
    for bk in bookmakers:
        for bet in bk.get("bets") or []:
            bet_id = int(bet.get("id") or 0)
            bet_name = (bet.get("name") or "").lower()
            if bet_id != 5 and "goals over/under" not in bet_name:
                continue
            for entry in bet.get("values") or []:
                pt_key, side = _apifb_parse_ou_label(str(entry.get("value") or ""))
                odd_raw = entry.get("odd")
                if not pt_key or pt_key not in ALLOWED_GOAL_LINES or not side or odd_raw is None:
                    continue
                try:
                    odd_val = round(float(str(odd_raw).replace(",", ".")), 2)
                except ValueError:
                    continue
                if odd_val <= 1.01:
                    continue

                slot = collected.setdefault(pt_key, {})
                if side not in slot:
                    slot[side] = odd_val

    return {k: v for k, v in collected.items() if v.get("over") or v.get("under")}


def _geocode_city(city: str) -> Optional[Tuple[float, float]]:
    key = city.strip().lower()
    if key in _GEO_CACHE:
        return _GEO_CACHE[key]
    try:
        r = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "fr"},
            timeout=3,
        )
        results = (r.json() or {}).get("results") or []
        if results:
            coords = (float(results[0]["latitude"]), float(results[0]["longitude"]))
            _GEO_CACHE[key] = coords
            return coords
    except Exception:
        pass
    _GEO_CACHE[key] = None
    return None


def compute_travel_distance_km(away_team: str, destination_city: str) -> int:
    away_coords = _geocode_city(re.sub(r"\b(FC|CF|SC|AC|AS|CD|UD|AFC|RB|1\. FC|VfB|VfL)\b", "", away_team or "", flags=re.I).strip())
    dest_coords = _geocode_city(destination_city or "")
    if not away_coords or not dest_coords:
        return 0
    lat1, lon1 = away_coords
    lat2, lon2 = dest_coords
    r_earth = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return int(round(2 * r_earth * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))))


def resolve_available_gemini_model() -> Optional[str]:
    global _RESOLVED_GEMINI_MODEL
    if _RESOLVED_GEMINI_MODEL and _RESOLVED_GEMINI_MODEL not in _FAILED_GEMINI_MODELS:
        return _RESOLVED_GEMINI_MODEL
    _RESOLVED_GEMINI_MODEL = None
    if not GEMINI_API_KEY or not HAS_GENAI_SDK:
        return None
    preferred = [
        "gemini-2.0-flash-lite",
        "gemini-2.0-flash",
        "gemini-flash-latest",
        "gemini-3-flash-preview",
    ]
    available: List[str] = []
    for api_ver in ("v1beta", "v1"):
        try:
            client = genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(api_version=api_ver))
            for m in client.models.list():
                m_name = (getattr(m, "name", "") or "").replace("models/", "")
                if not m_name or m_name in _FAILED_GEMINI_MODELS:
                    continue
                low = m_name.lower()
                if "flash" in low and not any(bad in low for bad in ("image", "audio", "tts", "live", "embedding")):
                    if m_name not in available:
                        available.append(m_name)
            if available:
                break
        except Exception:
            continue

    for pref in preferred:
        if pref in available and pref not in _FAILED_GEMINI_MODELS:
            _RESOLVED_GEMINI_MODEL = pref
            return _RESOLVED_GEMINI_MODEL
    if available:
        _RESOLVED_GEMINI_MODEL = available[0]
        return _RESOLVED_GEMINI_MODEL

    for fallback_m in preferred:
        if fallback_m not in _FAILED_GEMINI_MODELS:
            _RESOLVED_GEMINI_MODEL = fallback_m
            return _RESOLVED_GEMINI_MODEL
    return None


def fetch_team_roster_and_injuries(slug: str, team_name: str, is_home: bool = True) -> Dict:
    cache_key = f"{slug}::{team_name.lower().strip()}"
    if cache_key in _ROSTER_CACHE:
        return _ROSTER_CACHE[cache_key]
    out_data = {"scorers": [], "absents": [], "squad_names": [], "goalkeepers": [], "defenders": []}
    if not slug or not team_name:
        return out_data

    candidate_slugs = [slug] + CUP_TO_DOMESTIC_SLUGS.get(slug, [])
    target_norm = _norm_team(team_name)
    matched_slug = None
    matched_id = None

    for c_slug in candidate_slugs:
        try:
            r = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{c_slug}/teams", headers=BROWSER_HEADERS, timeout=4)
            if r.status_code != 200:
                continue
            teams_data = (((r.json() or {}).get("sports") or [{}])[0].get("leagues") or [{}])[0].get("teams") or []
            for entry in teams_data:
                t_obj = entry.get("team") or {}
                d_name = (t_obj.get("displayName") or "").strip()
                if d_name.lower() == team_name.lower() or (target_norm and (target_norm in _norm_team(d_name) or _norm_team(d_name) in target_norm)):
                    matched_slug = c_slug
                    matched_id = t_obj.get("id")
                    break
            if matched_id:
                break
        except Exception:
            continue

    if not matched_id or not matched_slug:
        _ROSTER_CACHE[cache_key] = out_data
        return out_data

    try:
        rr = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{matched_slug}/teams/{matched_id}/roster", headers=BROWSER_HEADERS, timeout=5)
        if rr.status_code != 200:
            _ROSTER_CACHE[cache_key] = out_data
            return out_data
        athletes = (rr.json() or {}).get("athletes") or []
        attackers: List[str] = []
        others: List[str] = []
        goalkeepers: List[str] = []
        defenders: List[str] = []
        absents_found: List[str] = []
        squad_names: List[str] = []

        for ath in athletes:
            full_name = (ath.get("fullName") or ath.get("displayName") or "").strip()
            if not full_name:
                continue
            squad_names.append(full_name)

            inj_list = ath.get("injuries") or []
            st_obj = ath.get("status") or {}
            st_type = (st_obj.get("type") or st_obj.get("name") or "").lower()
            if inj_list:
                first_inj = inj_list[0] if isinstance(inj_list[0], dict) else {}
                inj_status = (first_inj.get("status") or "Blessé / Absent").strip()
                inj_detail = ((first_inj.get("details") or {}).get("detail") or (first_inj.get("details") or {}).get("type") or "").strip()
                lbl = f"{full_name} ({inj_detail} - {inj_status})" if inj_detail else f"{full_name} ({inj_status})"
                absents_found.append(lbl)
            elif st_type and st_type not in ("active", "healthy", ""):
                absents_found.append(f"{full_name} ({st_obj.get('name') or st_type})")

            pos_name = ((ath.get("position") or {}).get("name") or "").lower()
            pos_abbr = ((ath.get("position") or {}).get("abbreviation") or "").upper()
            if any(k in pos_name for k in ("goalkeeper", "keeper")) or pos_abbr in ("G", "GK"):
                goalkeepers.append(full_name)
            elif any(k in pos_name for k in ("defender", "back", "center-back", "centre-back")) or pos_abbr in ("D", "DF", "CB", "LB", "RB", "WB"):
                defenders.append(full_name)
            elif any(k in pos_name for k in ("forward", "striker", "wing", "attack")) or pos_abbr in ("F", "FW", "ST", "LW", "RW"):
                attackers.append(full_name)
            elif any(k in pos_name for k in ("midfield",)) or pos_abbr in ("M", "MF", "AM", "CM"):
                others.append(full_name)

        pool_names = (attackers + others)[:4]
        if pool_names:
            base_odds = [2.35, 2.85, 3.45, 4.10] if is_home else [2.65, 3.20, 3.85, 4.50]
            base_probs = [39, 32, 25, 20] if is_home else [35, 28, 22, 18]
            out_data["scorers"] = [
                {
                    "player": p_name,
                    "team": team_name,
                    "odd": base_odds[idx % len(base_odds)],
                    "prob": base_probs[idx % len(base_probs)],
                }
                for idx, p_name in enumerate(pool_names)
            ]
        out_data["absents"] = absents_found[:8]
        out_data["squad_names"] = squad_names
        out_data["goalkeepers"] = goalkeepers[:3]
        out_data["defenders"] = defenders[:8]
    except Exception:
        pass

    _ROSTER_CACHE[cache_key] = out_data
    return out_data


def fetch_event_injuries_and_lineups(slug: str, event_id: str, home_team: str, away_team: str) -> Dict:
    result = {
        "home_absents": [],
        "away_absents": [],
        "home_lineup": [],
        "away_lineup": [],
        "home_squad_sheet": [],
        "away_squad_sheet": [],
        "lineups_confirmed": False,
        "espn_odds": None,
        "referee": None,
    }
    if not slug or not event_id:
        return result
    try:
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary"
        r = requests.get(url, params={"event": event_id}, headers=BROWSER_HEADERS, timeout=5)
        if r.status_code != 200:
            return result
        data = r.json() or {}

        # Extraction de l'arbitre principal (gameInfo.officials)
        officials = ((data.get("gameInfo") or {}).get("officials")) or []
        if officials and isinstance(officials, list):
            ref_obj = next(
                (o for o in officials if "referee" in str(((o or {}).get("position") or {}).get("name") or "").lower()),
                officials[0],
            )
            ref_name = str((ref_obj or {}).get("fullName") or (ref_obj or {}).get("displayName") or "").strip()
            if ref_name:
                result["referee"] = ref_name

        pickcenter = data.get("pickcenter") or []
        if pickcenter and isinstance(pickcenter, list):
            pc = pickcenter[0] or {}
            h_odds = (((pc.get("homeTeamOdds") or {}).get("moneyLine")) or ((pc.get("homeTeamOdds") or {}).get("odds")))
            a_odds = (((pc.get("awayTeamOdds") or {}).get("moneyLine")) or ((pc.get("awayTeamOdds") or {}).get("odds")))
            d_odds = (((pc.get("drawOdds") or {}).get("moneyLine")) or ((pc.get("drawOdds") or {}).get("odds")))

            def _to_decimal_odd(val) -> Optional[float]:
                try:
                    f = float(val)
                    if 1.01 <= f <= 50.0:
                        return round(f, 2)
                    if f <= -100:
                        return round(1.0 + (100.0 / abs(f)), 2)
                    if f >= 100:
                        return round(1.0 + (f / 100.0), 2)
                except Exception:
                    return None
                return None

            oh_d = _to_decimal_odd(h_odds)
            oa_d = _to_decimal_odd(a_odds)
            od_d = _to_decimal_odd(d_odds)
            if oh_d and oa_d:
                if not od_d:
                    imp_h, imp_a = 1.0 / oh_d, 1.0 / oa_d
                    rem = max(0.08, 1.04 - (imp_h + imp_a))
                    od_d = round(max(2.60, 1.0 / rem), 2)
                result["espn_odds"] = {"home": oh_d, "draw": od_d, "away": oa_d}

        h_norm = _norm_team(home_team)
        a_norm = _norm_team(away_team)

        for inj_group in data.get("injuries") or []:
            t_obj = inj_group.get("team") or {}
            t_name = (t_obj.get("displayName") or "").strip()
            t_norm = _norm_team(t_name)
            is_home_grp = (t_name.lower() == home_team.lower()) or (h_norm and h_norm in t_norm)
            is_away_grp = (t_name.lower() == away_team.lower()) or (a_norm and a_norm in t_norm)
            parsed_players: List[str] = []
            for item in inj_group.get("injuries") or []:
                ath = item.get("athlete") or {}
                p_name = (ath.get("displayName") or ath.get("fullName") or "").strip()
                if not p_name:
                    continue
                status_txt = (item.get("status") or ((item.get("type") or {}).get("description")) or "Absent").strip()
                detail_txt = ((item.get("details") or {}).get("detail") or (item.get("details") or {}).get("type") or "").strip()
                label = f"{p_name} ({detail_txt} - {status_txt})" if detail_txt else f"{p_name} ({status_txt})"
                parsed_players.append(label)
            if parsed_players:
                if is_home_grp:
                    result["home_absents"].extend(parsed_players)
                elif is_away_grp:
                    result["away_absents"].extend(parsed_players)

        rosters_list = data.get("rosters") or ((data.get("boxscore") or {}).get("players")) or []
        for idx_r, roster_grp in enumerate(rosters_list):
            ha = (roster_grp.get("homeAway") or "").lower()
            t_name = ((roster_grp.get("team") or {}).get("displayName") or "").strip()
            t_norm = _norm_team(t_name)
            if not ha:
                if (h_norm and h_norm in t_norm) or idx_r == 0:
                    ha = "home"
                else:
                    ha = "away"

            starters: List[str] = []
            full_sheet: List[str] = []
            for entry in roster_grp.get("roster") or []:
                ath = entry.get("athlete") or {}
                p_name = (ath.get("displayName") or ath.get("fullName") or "").strip()
                if p_name:
                    full_sheet.append(p_name)
                    if entry.get("starter"):
                        starters.append(p_name)

            if not starters:
                for stat_blk in roster_grp.get("statistics") or []:
                    for ath_entry in stat_blk.get("athletes") or []:
                        ath = ath_entry.get("athlete") or {}
                        p_name = (ath.get("displayName") or ath.get("fullName") or "").strip()
                        if p_name:
                            if p_name not in full_sheet:
                                full_sheet.append(p_name)
                            if ath_entry.get("starter") and p_name not in starters:
                                starters.append(p_name)

            if starters:
                result["lineups_confirmed"] = True
                if ha == "home":
                    result["home_lineup"] = starters[:11]
                    result["home_squad_sheet"] = full_sheet
                elif ha == "away":
                    result["away_lineup"] = starters[:11]
                    result["away_squad_sheet"] = full_sheet
    except Exception:
        pass
    return result


def _is_morning_search_window_utc(now_utc: Optional[datetime] = None) -> bool:
    """Fenêtre matinale Europe/Paris dédiée au briefing avant publication à 11h00 (08h30 à 11h15 Paris)."""
    dt = (now_utc or datetime.now(timezone.utc)).astimezone(PARIS_TZ)
    mins = dt.hour * 60 + dt.minute
    return (8 * 60 + 30) <= mins <= (11 * 60 + 15)


def enrich_match_with_gemini_search(m: Dict) -> Dict:
    """
    Interroge Gemini avec plafond par run, sans Google Search par défaut (activé uniquement
    sur le créneau matinal 08h30–11h15 pour les ligues/coupes majeures) et sans thinking coûteux.
    """
    global GEMINI_QUOTA_EXHAUSTED, _RESOLVED_GEMINI_MODEL
    if m.get("status_short") != "NS":
        return {}
    if not GEMINI_API_KEY or not HAS_GENAI_SDK or GEMINI_QUOTA_EXHAUSTED:
        return {}
    slug = str(m.get("espn_slug") or "")
    if slug not in GEMINI_PRIORITY_SLUGS:
        return {}
    if API_USAGE_STATS["gemini_calls"] >= MAX_GEMINI_CALLS_PER_RUN:
        return {}

    use_web_search = _is_morning_search_window_utc()

    with _GEMINI_SEM:
        if GEMINI_QUOTA_EXHAUSTED or API_USAGE_STATS["gemini_calls"] >= MAX_GEMINI_CALLS_PER_RUN:
            return {}
        for _attempt in range(3):
            model_name = resolve_available_gemini_model()
            if not model_name:
                return {}
            try:
                client = genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(api_version="v1beta"))
                prompt = (
                    f"Match ({m.get('league')}) : {m.get('home_team')} vs {m.get('away_team')} ({m.get('kickoff')}). "
                    "Donne un JSON court (sans texte autour) : "
                    '{"home_absents": ["Nom (motif)"], '
                    '"away_absents": ["Nom (motif)"], '
                    '"home_morale_delta": 0, '
                    '"away_morale_delta": 0, '
                    '"home_new_manager": false, '
                    '"away_new_manager": false, '
                    '"press_tension_summary": "1 phrase max ou RAS", '
                    '"tactical_note": "1-2 phrases courtes sur forme/style", '
                    '"lineup_note": "1 phrase courte"}. '
                    "Deltas entiers entre -2 et +2."
                )
                cfg_kwargs = {
                    "temperature": 0.1,
                    "max_output_tokens": 350,
                }
                if use_web_search:
                    cfg_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
                try:
                    cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                except Exception:
                    pass

                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
                API_USAGE_STATS["gemini_calls"] += 1
                raw_txt = (response.text or "").strip()
                json_match = re.search(r"\{.*\}", raw_txt, re.DOTALL)
                if not json_match:
                    return {}
                parsed = json.loads(json_match.group(0))
                if not isinstance(parsed, dict):
                    return {}
                for k in ("home_morale_delta", "away_morale_delta"):
                    try:
                        val = int(round(float(parsed.get(k, 0))))
                        parsed[k] = max(-2, min(2, val))
                    except Exception:
                        parsed[k] = 0
                return parsed
            except Exception as exc:
                err_msg = str(exc)
                print(f"[Gemini Search Info:{model_name}] {m.get('home_team')} vs {m.get('away_team')} : {err_msg[:140]}", flush=True)
                if "404" in err_msg or "not_found" in err_msg.lower() or "no longer available" in err_msg.lower():
                    _FAILED_GEMINI_MODELS.add(model_name)
                    _RESOLVED_GEMINI_MODEL = None
                    continue
                if any(k in err_msg.lower() for k in ("429", "402", "quota", "resource_exhausted", "depleted")):
                    GEMINI_QUOTA_EXHAUSTED = True
                return {}
        return {}


def fetch_stadium_weather(city_or_venue: str, kickoff_iso: str) -> Dict:
    default_weather = {
        "temp_c": None,
        "wind_kmh": None,
        "humidity_pct": None,
        "precip_mm": 0.0,
        "summary": "Conditions météo standards prévues au coup d’envoi.",
    }
    clean_city = re.sub(r"\(.*?\)", "", (city_or_venue or "")).split(",")[-1].strip()
    if not clean_city or len(clean_city) < 3:
        return default_weather

    try:
        coords = _geocode_city(clean_city)
        if not coords:
            return default_weather
        lat, lon = coords
        w_r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code",
            },
            timeout=4,
        )
        cur = (w_r.json() or {}).get("current") or {}
        if not cur:
            return default_weather
        temp = round(float(cur.get("temperature_2m", 14.0)), 1)
        wind = round(float(cur.get("wind_speed_10m", 8.0)), 1)
        hum = int(cur.get("relative_humidity_2m", 65))
        precip = round(float(cur.get("precipitation", 0.0)), 1)
        sky = "Pluie active" if precip > 1.0 else ("Vent soutenu" if wind > 28 else "Ciel dégagé à variable")
        return {
            "temp_c": temp,
            "wind_kmh": wind,
            "humidity_pct": hum,
            "precip_mm": precip,
            "summary": f"{sky} à {clean_city} ({temp}°C, vent {wind} km/h, humidité {hum}%).",
        }
    except Exception:
        return default_weather


def _parse_recent_form_score(streak_or_form: str) -> float:
    """Convertit une série/forme (ex: 'WWLDW', 'W3', 'L2') en bonus/malus de forme (-0.12 à +0.12)."""
    txt = str(streak_or_form or "").strip().upper()
    if not txt:
        return 0.0
    m_streak = re.match(r"^([WDL])(\d+)$", txt)
    if m_streak:
        res_ch, cnt = m_streak.group(1), int(m_streak.group(2))
        base = 0.04 if res_ch == "W" else (-0.04 if res_ch == "L" else 0.0)
        return max(-0.12, min(0.12, base * min(3, cnt)))
    letters = [ch for ch in txt if ch in ("W", "D", "L")][-5:]
    if not letters:
        return 0.0
    pts = sum(3 if ch == "W" else (1 if ch == "D" else 0) for ch in letters)
    avg_pts = pts / (3.0 * len(letters))
    return round(max(-0.12, min(0.12, (avg_pts - 0.5) * 0.24)), 4)


def fetch_league_standings_map(slug: str) -> Dict[str, Dict]:
    standings_map: Dict[str, Dict] = {}
    try:
        url = f"https://site.api.espn.com/apis/v2/sports/soccer/{slug}/standings"
        r = requests.get(url, headers=BROWSER_HEADERS, timeout=5)
        if r.status_code != 200:
            return standings_map
        for group in (r.json() or {}).get("children") or []:
            entries = ((group.get("standings") or {}).get("entries")) or []
            total_teams = len(entries)
            for idx, entry in enumerate(entries, start=1):
                t_name = ((entry.get("team") or {}).get("displayName") or "").strip()
                if not t_name:
                    continue
                stats_dict = {s.get("name"): s.get("value") for s in (entry.get("stats") or []) if s.get("name")}
                disp_dict = {s.get("name"): s.get("displayValue") for s in (entry.get("stats") or []) if s.get("name")}
                gp_raw = int(stats_dict.get("gamesPlayed") or 0)
                gp = max(1, gp_raw)
                gf = int(stats_dict.get("pointsFor") or stats_dict.get("goalsFor") or 0)
                ga = int(stats_dict.get("pointsAgainst") or stats_dict.get("goalsAgainst") or 0)
                gf_pg = round(gf / gp, 2) if gp_raw > 0 else None
                ga_pg = round(ga / gp, 2) if gp_raw > 0 else None

                h_gp = int(stats_dict.get("homeGamesPlayed") or 0)
                h_gf = stats_dict.get("homePointsFor") if stats_dict.get("homePointsFor") is not None else stats_dict.get("homeGoalsFor")
                h_ga = stats_dict.get("homePointsAgainst") if stats_dict.get("homePointsAgainst") is not None else stats_dict.get("homeGoalsAgainst")
                a_gp = int(stats_dict.get("awayGamesPlayed") or stats_dict.get("roadGamesPlayed") or 0)
                a_gf = stats_dict.get("awayPointsFor") if stats_dict.get("awayPointsFor") is not None else (stats_dict.get("awayGoalsFor") if stats_dict.get("awayGoalsFor") is not None else stats_dict.get("roadPointsFor"))
                a_ga = stats_dict.get("awayPointsAgainst") if stats_dict.get("awayPointsAgainst") is not None else (stats_dict.get("awayGoalsAgainst") if stats_dict.get("awayGoalsAgainst") is not None else stats_dict.get("roadPointsAgainst"))

                home_gf_pg = round(float(h_gf) / h_gp, 2) if (h_gp > 0 and h_gf is not None) else (round(gf_pg * 1.12, 2) if gf_pg is not None else None)
                home_ga_pg = round(float(h_ga) / h_gp, 2) if (h_gp > 0 and h_ga is not None) else (round(ga_pg * 0.90, 2) if ga_pg is not None else None)
                away_gf_pg = round(float(a_gf) / a_gp, 2) if (a_gp > 0 and a_gf is not None) else (round(gf_pg * 0.88, 2) if gf_pg is not None else None)
                away_ga_pg = round(float(a_ga) / a_gp, 2) if (a_gp > 0 and a_ga is not None) else (round(ga_pg * 1.10, 2) if ga_pg is not None else None)

                form_raw = str(disp_dict.get("streak") or disp_dict.get("form") or stats_dict.get("streak") or "")
                standings_map[t_name.lower()] = {
                    "rank": int(stats_dict.get("rank") or idx),
                    "points": int(stats_dict.get("points") or 0),
                    "gd": int(stats_dict.get("pointDifferential") or (gf - ga)),
                    "games_played": gp_raw,
                    "gf": gf,
                    "ga": ga,
                    "gf_per_game": gf_pg,
                    "ga_per_game": ga_pg,
                    "home_gf_per_game": home_gf_pg,
                    "home_ga_per_game": home_ga_pg,
                    "away_gf_per_game": away_gf_pg,
                    "away_ga_per_game": away_ga_pg,
                    "has_real_ha_splits": bool(h_gp > 0 and a_gp > 0 and h_gf is not None and a_gf is not None),
                    "total_teams": max(total_teams, int(stats_dict.get("rank") or idx)),
                    "record": str(disp_dict.get("overall") or disp_dict.get("total") or ""),
                    "form_raw": form_raw,
                    "form_delta": _parse_recent_form_score(form_raw),
                }
    except Exception:
        pass
    return standings_map


def _is_iso_recent(iso_str: Optional[str], max_age_seconds: int) -> bool:
    if not iso_str:
        return False
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - dt).total_seconds() <= max_age_seconds
    except Exception:
        return False


def _fetch_fr_event_markets(sp_key: str, odd_event_id: str) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    """
    Récupère les lignes de buts (alternate_totals) ET le marché BTTS (btts) chez les
    bookmakers français via l'endpoint événement /events/{eventId}/odds.
    """
    cache_key = f"{sp_key}::{odd_event_id}"
    if cache_key in _ALT_TOTALS_CACHE and cache_key in _FR_BTTS_CACHE:
        return _ALT_TOTALS_CACHE[cache_key], _FR_BTTS_CACHE[cache_key]

    out_lines: Dict[str, Dict[str, float]] = {}
    out_btts: Dict[str, float] = {}
    if not ODDS_API_KEY or not sp_key or not odd_event_id:
        _ALT_TOTALS_CACHE[cache_key] = out_lines
        _FR_BTTS_CACHE[cache_key] = out_btts
        return out_lines, out_btts

    try:
        r = requests.get(
            f"https://api.the-odds-api.com/v4/sports/{sp_key}/events/{odd_event_id}/odds",
            params={
                "apiKey": ODDS_API_KEY,
                "regions": "fr",
                "markets": "alternate_totals,btts",
                "oddsFormat": "decimal",
            },
            timeout=6,
        )
        API_USAGE_STATS["odds_api_calls"] += 1
        rem_hdr = r.headers.get("x-requests-remaining")
        used_hdr = r.headers.get("x-requests-used")
        if rem_hdr is not None:
            API_USAGE_STATS["odds_requests_remaining"] = str(rem_hdr)
        if used_hdr is not None:
            API_USAGE_STATS["odds_requests_used"] = str(used_hdr)

        if r.status_code == 200:
            ev_data = r.json() or {}
            all_bms = ev_data.get("bookmakers") or []
            fr_bms = [bm for bm in all_bms if (bm.get("key") or "").lower() in FRENCH_BOOKMAKER_KEYS]
            selected_bms = fr_bms if fr_bms else all_bms

            buckets: Dict[str, Dict[str, List[float]]] = {}
            btts_yes_list: List[float] = []
            btts_no_list: List[float] = []

            for bm in selected_bms:
                for mkt in bm.get("markets") or []:
                    m_key = mkt.get("key")
                    if m_key == "alternate_totals":
                        for oc in mkt.get("outcomes") or []:
                            pt = oc.get("point")
                            price = oc.get("price")
                            if pt is None or not isinstance(price, (int, float)) or price <= 1.01:
                                continue
                            pt_key = f"{float(pt):.1f}"
                            if pt_key not in ALLOWED_GOAL_LINES:
                                continue
                            side = (oc.get("name") or "").strip().lower()
                            slot = buckets.setdefault(pt_key, {"over": [], "under": []})
                            if side == "over":
                                slot["over"].append(float(price))
                            elif side == "under":
                                slot["under"].append(float(price))
                    elif m_key == "btts":
                        for oc in mkt.get("outcomes") or []:
                            price = oc.get("price")
                            if not isinstance(price, (int, float)) or price <= 1.01:
                                continue
                            side_raw = (oc.get("name") or "").strip().lower()
                            if side_raw in ("yes", "oui"):
                                btts_yes_list.append(float(price))
                            elif side_raw in ("no", "non"):
                                btts_no_list.append(float(price))

            for pt_key, sides in buckets.items():
                entry_t: Dict[str, float] = {}
                if sides["over"]:
                    entry_t["over"] = round(sum(sides["over"]) / len(sides["over"]), 2)
                if sides["under"]:
                    entry_t["under"] = round(sum(sides["under"]) / len(sides["under"]), 2)
                if entry_t:
                    out_lines[pt_key] = entry_t

            if btts_yes_list:
                out_btts["yes"] = round(sum(btts_yes_list) / len(btts_yes_list), 2)
            if btts_no_list:
                out_btts["no"] = round(sum(btts_no_list) / len(btts_no_list), 2)
    except Exception:
        pass

    _ALT_TOTALS_CACHE[cache_key] = out_lines
    _FR_BTTS_CACHE[cache_key] = out_btts
    return out_lines, out_btts


def _maybe_apply_apifootball_fallback(m: Dict, totals_real: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """
    Complète totals_real avec API-Football uniquement si le match est à venir (NS)
    dans les prochaines 24h et que la ligne '2.5' est absente.
    """
    if not API_FOOTBALL_KEY or "2.5" in totals_real:
        return totals_real

    is_soon = True
    try:
        ko_dt = datetime.fromisoformat(str(m.get("kickoff") or "").replace("Z", "+00:00"))
        if ko_dt.tzinfo is None:
            ko_dt = ko_dt.replace(tzinfo=timezone.utc)
        is_soon = (ko_dt - datetime.now(timezone.utc)).total_seconds() <= 24 * 3600
    except Exception:
        pass

    if not is_soon:
        return totals_real

    fb_lines = fetch_apifootball_goals_lines_for_match(
        home_name=m.get("home_team") or "",
        away_name=m.get("away_team") or "",
        kickoff_iso=m.get("kickoff"),
    )
    if fb_lines:
        for pt_k, slot_v in fb_lines.items():
            if pt_k not in totals_real:
                totals_real[pt_k] = slot_v
        if "2.5" in totals_real:
            API_FOOTBALL_QUOTA["matches_enriched"] += 1
    return totals_real


def fetch_all_matches(max_matches: int = 350, existing_predictions: Optional[Dict[int, Dict]] = None) -> List[Dict]:
    existing_map = existing_predictions or {}
    now_utc = datetime.now(timezone.utc)
    horizon_utc = now_utc + timedelta(hours=54)
    yesterday_str = (now_utc - timedelta(days=1)).strftime("%Y%m%d")
    today_str = now_utc.strftime("%Y%m%d")
    tomorrow_str = (now_utc + timedelta(days=1)).strftime("%Y%m%d")
    day2_str = (now_utc + timedelta(days=2)).strftime("%Y%m%d")
    day3_str = (now_utc + timedelta(days=3)).strftime("%Y%m%d")
    day4_str = (now_utc + timedelta(days=4)).strftime("%Y%m%d")
    lookahead_horizon_utc = now_utc + timedelta(hours=114)

    standings_by_slug: Dict[str, Dict[str, Dict]] = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        slugs_list = [s for s, _ in ESPN_LEAGUES]
        for s_key, st_data in zip(slugs_list, pool.map(fetch_league_standings_map, slugs_list)):
            standings_by_slug[s_key] = st_data

    def _lookup_team_standing(slug: str, team_name: str) -> Dict:
        t_norm = _norm_team(team_name)
        t_low = (team_name or "").lower().strip()
        if not t_low:
            return {}
        for idx_s, c_slug in enumerate([slug] + CUP_TO_DOMESTIC_SLUGS.get(slug, [])):
            s_map = standings_by_slug.get(c_slug) or {}
            div_label = "D1" if idx_s <= 1 and c_slug.endswith(".1") else ("D2" if c_slug.endswith(".2") else "")
            if t_low in s_map:
                res_st = dict(s_map[t_low])
                if div_label:
                    res_st["division"] = div_label
                return res_st
            for k_name, val in s_map.items():
                k_norm = _norm_team(k_name)
                if (len(t_low) >= 4 and t_low in k_name) or (len(k_name) >= 4 and k_name in t_low) or (len(t_norm) >= 4 and (t_norm in k_norm or k_norm in t_norm)):
                    res_st = dict(val)
                    if div_label:
                        res_st["division"] = div_label
                    return res_st
        return {}

    def _fetch_league(item: Tuple[str, str]) -> List[Dict]:
        slug, league_label = item
        found: List[Dict] = []
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
        date_queries: List[Optional[str]] = [None, yesterday_str, today_str, tomorrow_str, day2_str, day3_str, day4_str]
        for d_str in date_queries:
            try:
                req_params = {"dates": d_str} if d_str else None
                r = requests.get(url, params=req_params, headers=BROWSER_HEADERS, timeout=5)
                if r.status_code != 200:
                    continue
                for ev in r.json().get("events") or []:
                    st_obj = (ev.get("status") or {}).get("type") or {}
                    state = (st_obj.get("state") or "").lower()
                    ev_id = str(ev.get("id") or "")
                    if not ev_id.isdigit():
                        continue
                    fid = int(ev_id) % 2000000000
                    kickoff_raw = ev.get("date") or ""
                    try:
                        ko_dt = datetime.fromisoformat(kickoff_raw.replace("Z", "+00:00"))
                        if state == "post" and ko_dt < (now_utc - timedelta(hours=36)):
                            continue
                        if state == "pre" and ko_dt > lookahead_horizon_utc:
                            continue
                    except Exception:
                        if state == "post":
                            continue

                    comp = (ev.get("competitions") or [{}])[0]
                    ev_name = str(ev.get("name") or comp.get("name") or "")
                    notes_txt = " ".join(
                        str((n or {}).get("headline") or (n or {}).get("text") or "")
                        for n in (comp.get("notes") or [])
                    )
                    week_obj = ev.get("week") or comp.get("week") or {}
                    week_txt = str(week_obj.get("text") or week_obj.get("label") or week_obj.get("number") or "")
                    comp_type_txt = str(((comp.get("type") or {}).get("text")) or "")
                    stage_info = f"{comp_type_txt} {week_txt} {notes_txt}".strip()

                    if not is_bettable_in_france(slug, league_label, ev_name, stage_info):
                        continue

                    comps = comp.get("competitors") or []
                    hc = next((c for c in comps if c.get("homeAway") == "home"), {})
                    ac = next((c for c in comps if c.get("homeAway") == "away"), {})
                    home_name = ((hc.get("team") or {}).get("displayName") or "").strip()
                    away_name = ((ac.get("team") or {}).get("displayName") or "").strip()
                    if not home_name or not away_name:
                        continue
                    venue_obj = comp.get("venue") or {}
                    venue_name = venue_obj.get("fullName") or "Stade officiel"
                    city_name = (venue_obj.get("address") or {}).get("city") or venue_name
                    status_short = "FT" if state == "post" else ("LIVE" if state == "in" else "NS")
                    elapsed_min = int((ev.get("status") or {}).get("clock") or 0) // 60 if status_short == "LIVE" else (90 if status_short == "FT" else 0)
                    ht_gh, ht_ga = None, None
                    try:
                        h_ls = hc.get("linescores") or []
                        a_ls = ac.get("linescores") or []
                        if h_ls and a_ls:
                            v_h = h_ls[0].get("value")
                            v_a = a_ls[0].get("value")
                            if v_h is not None and v_a is not None:
                                ht_gh = int(float(v_h))
                                ht_ga = int(float(v_a))
                    except Exception:
                        ht_gh, ht_ga = None, None
                    found.append({
                        "fixture_id": fid,
                        "espn_event_id": ev_id,
                        "espn_slug": slug,
                        "league": league_label,
                        "stage_info": stage_info,
                        "home_team": home_name,
                        "away_team": away_name,
                        "kickoff": kickoff_raw,
                        "venue": venue_name,
                        "city": city_name,
                        "status_short": status_short,
                        "elapsed": elapsed_min,
                        "goals_home": int(hc.get("score") or 0),
                        "goals_away": int(ac.get("score") or 0),
                        "ht_goals_home": ht_gh,
                        "ht_goals_away": ht_ga,
                        "home_standing": _lookup_team_standing(slug, home_name),
                        "away_standing": _lookup_team_standing(slug, away_name),
                    })
            except Exception:
                continue
        return found

    all_raw: List[Dict] = []
    league_counts: Dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for (slug, league_label), batch in zip(ESPN_LEAGUES, pool.map(_fetch_league, ESPN_LEAGUES)):
            unique_batch = {m["fixture_id"]: m for m in batch}
            live_in_batch = sum(1 for x in unique_batch.values() if x["status_short"] == "LIVE")
            league_counts[league_label] = len(unique_batch)
            all_raw.extend(unique_batch.values())
            if live_in_batch > 0:
                print(f"  [LIVE] {league_label} : {live_in_batch} match(s) en cours", flush=True)

    print("[Vérification Ligue par Ligue]", flush=True)
    for _, l_label in ESPN_LEAGUES:
        cnt = league_counts.get(l_label, 0)
        if cnt > 0:
            print(f"  - {l_label} : {cnt} match(s)", flush=True)

    dedup = {m["fixture_id"]: m for m in all_raw}
    # On ne garde dans `ordered` (matchs à synchroniser) que ceux dans la fenêtre 54h,
    # tout en conservant `all_raw` sur 4 jours pour la détection Look-Ahead.
    in_horizon_matches = []
    for m_d in dedup.values():
        if m_d.get("status_short") != "NS":
            in_horizon_matches.append(m_d)
            continue
        try:
            ko_d = datetime.fromisoformat(str(m_d.get("kickoff") or "").replace("Z", "+00:00"))
            if ko_d <= horizon_utc:
                in_horizon_matches.append(m_d)
        except Exception:
            in_horizon_matches.append(m_d)

    ordered = sorted(
        in_horizon_matches,
        key=lambda x: (0 if x["status_short"] == "LIVE" else (1 if x["status_short"] == "NS" else 2), x.get("kickoff") or "")
    )[:max_matches]

    def _kickoff_delta_seconds(match_obj: Dict) -> float:
        if match_obj.get("status_short") == "LIVE":
            return -999999.0
        ko_raw = str(match_obj.get("kickoff") or "").strip()
        if not ko_raw:
            return 999999.0
        try:
            ko_dt = datetime.fromisoformat(ko_raw.replace("Z", "+00:00"))
            if ko_dt.tzinfo is None:
                ko_dt = ko_dt.replace(tzinfo=timezone.utc)
            return (ko_dt - datetime.now(timezone.utc)).total_seconds()
        except Exception:
            return 999999.0

    ordered = sorted(
        ordered,
        key=lambda x: (
            0 if x.get("status_short") == "LIVE" else (1 if x.get("status_short") == "NS" else 2),
            _kickoff_delta_seconds(x),
        ),
    )

    def _attach_details(m: Dict) -> Dict:
        if m.get("status_short") != "NS":
            return m

        fid = int(m["fixture_id"])
        prev_pl = existing_map.get(fid) or {}
        if prev_pl.get("refined_locked"):
            return m

        dest = m.get("city") or m.get("venue") or ""
        m["weather_details"] = fetch_stadium_weather(dest, m.get("kickoff") or "")
        m["travel_distance_km"] = compute_travel_distance_km(m.get("away_team") or "", dest)

        home_roster_info = fetch_team_roster_and_injuries(m.get("espn_slug") or "", m.get("home_team") or "", True)
        away_roster_info = fetch_team_roster_and_injuries(m.get("espn_slug") or "", m.get("away_team") or "", False)
        m["home_scorers"] = home_roster_info["scorers"]
        m["away_scorers"] = away_roster_info["scorers"]
        m["home_goalkeepers"] = home_roster_info.get("goalkeepers") or []
        m["away_goalkeepers"] = away_roster_info.get("goalkeepers") or []
        m["home_defenders"] = home_roster_info.get("defenders") or []
        m["away_defenders"] = away_roster_info.get("defenders") or []

        summary_info = fetch_event_injuries_and_lineups(
            m.get("espn_slug") or "",
            m.get("espn_event_id") or "",
            m.get("home_team") or "",
            m.get("away_team") or "",
        )

        h_abs = list(dict.fromkeys(home_roster_info["absents"] + summary_info["home_absents"]))
        a_abs = list(dict.fromkeys(away_roster_info["absents"] + summary_info["away_absents"]))

        is_within_gemini_window = True
        is_within_apifb_window = True
        is_imminent_kickoff = False
        try:
            ko_dt = datetime.fromisoformat(str(m.get("kickoff") or "").replace("Z", "+00:00"))
            delta_sec = (ko_dt - datetime.now(timezone.utc)).total_seconds()
            is_within_gemini_window = delta_sec <= 18 * 3600
            is_within_apifb_window = delta_sec <= 14 * 3600
            is_imminent_kickoff = -600 <= delta_sec <= 5400
        except Exception:
            pass

        is_priority_league = str(m.get("espn_slug") or "") in GEMINI_PRIORITY_SLUGS
        gemini_cache = prev_pl.get("gemini_cache") if isinstance(prev_pl.get("gemini_cache"), dict) else None
        cache_ttl = 1800 if is_imminent_kickoff else 64800
        if gemini_cache and _is_iso_recent(gemini_cache.get("cached_at"), cache_ttl):
            API_USAGE_STATS["gemini_cache_hits"] += 1
            if isinstance(gemini_cache.get("home_absents"), list):
                h_abs = list(dict.fromkeys(h_abs + [str(x).strip() for x in gemini_cache["home_absents"] if str(x).strip()]))
            if isinstance(gemini_cache.get("away_absents"), list):
                a_abs = list(dict.fromkeys(a_abs + [str(x).strip() for x in gemini_cache["away_absents"] if str(x).strip()]))
            m["home_morale_delta"] = int(gemini_cache.get("home_morale_delta") or 0)
            m["away_morale_delta"] = int(gemini_cache.get("away_morale_delta") or 0)
            m["home_new_manager"] = bool(gemini_cache.get("home_new_manager"))
            m["away_new_manager"] = bool(gemini_cache.get("away_new_manager"))
            m["press_tension_summary"] = str(gemini_cache.get("press_tension_summary") or "").strip()
            m["gemini_tactical_note"] = str(gemini_cache.get("tactical_note") or "").strip()
            m["gemini_lineup_note"] = str(gemini_cache.get("lineup_note") or "").strip()
            m["gemini_cache"] = gemini_cache
        elif (not is_imminent_kickoff) and is_priority_league and is_within_gemini_window and GEMINI_API_KEY and HAS_GENAI_SDK and API_USAGE_STATS["gemini_calls"] < MAX_GEMINI_CALLS_PER_RUN:
            try:
                g_data = enrich_match_with_gemini_search(m)
                if g_data:
                    if isinstance(g_data.get("home_absents"), list) and g_data["home_absents"]:
                        h_abs = list(dict.fromkeys(h_abs + [str(x).strip() for x in g_data["home_absents"] if str(x).strip()]))
                    if isinstance(g_data.get("away_absents"), list) and g_data["away_absents"]:
                        a_abs = list(dict.fromkeys(a_abs + [str(x).strip() for x in g_data["away_absents"] if str(x).strip()]))
                    m["home_morale_delta"] = g_data.get("home_morale_delta", 0)
                    m["away_morale_delta"] = g_data.get("away_morale_delta", 0)
                    m["home_new_manager"] = bool(g_data.get("home_new_manager"))
                    m["away_new_manager"] = bool(g_data.get("away_new_manager"))
                    if g_data.get("press_tension_summary"):
                        m["press_tension_summary"] = str(g_data["press_tension_summary"]).strip()
                    if g_data.get("tactical_note"):
                        m["gemini_tactical_note"] = str(g_data["tactical_note"]).strip()
                    if g_data.get("lineup_note"):
                        m["gemini_lineup_note"] = str(g_data["lineup_note"]).strip()
                    m["gemini_cache"] = {
                        "cached_at": datetime.now(timezone.utc).isoformat(),
                        "home_absents": g_data.get("home_absents") or [],
                        "away_absents": g_data.get("away_absents") or [],
                        "home_morale_delta": m.get("home_morale_delta", 0),
                        "away_morale_delta": m.get("away_morale_delta", 0),
                        "home_new_manager": bool(m.get("home_new_manager")),
                        "away_new_manager": bool(m.get("away_new_manager")),
                        "press_tension_summary": m.get("press_tension_summary", ""),
                        "tactical_note": m.get("gemini_tactical_note", ""),
                        "lineup_note": m.get("gemini_lineup_note", ""),
                    }
            except Exception:
                pass

        if summary_info["lineups_confirmed"]:
            if not h_abs and home_roster_info.get("squad_names") and summary_info.get("home_squad_sheet"):
                sheet_low = {s.lower() for s in summary_info["home_squad_sheet"]}
                missing_h = [p for p in home_roster_info["squad_names"] if p.lower() not in sheet_low][:6]
                if missing_h:
                    h_abs = [f"{p} (absent feuille de match)" for p in missing_h]
            if not a_abs and away_roster_info.get("squad_names") and summary_info.get("away_squad_sheet"):
                sheet_low = {s.lower() for s in summary_info["away_squad_sheet"]}
                missing_a = [p for p in away_roster_info["squad_names"] if p.lower() not in sheet_low][:6]
                if missing_a:
                    a_abs = [f"{p} (absent feuille de match)" for p in missing_a]

        m["home_absents"] = h_abs
        m["away_absents"] = a_abs
        home_xi_final = summary_info["home_lineup"]
        away_xi_final = summary_info["away_lineup"]
        lineups_ok_final = bool(summary_info["lineups_confirmed"])
        lineup_src_final = "espn" if lineups_ok_final else "none"

        cached_xi = prev_pl.get("apifb_lineups_cache") if isinstance(prev_pl.get("apifb_lineups_cache"), dict) else None
        if (not lineups_ok_final) and cached_xi and _is_iso_recent(cached_xi.get("cached_at"), 7200):
            c_data = cached_xi.get("data") or {}
            if c_data.get("home_lineup") or c_data.get("away_lineup"):
                home_xi_final = c_data.get("home_lineup") or home_xi_final
                away_xi_final = c_data.get("away_lineup") or away_xi_final
                lineups_ok_final = bool(c_data.get("confirmed") or (home_xi_final and away_xi_final))
                lineup_src_final = "api_football_cache"
                m["apifb_lineups_cache"] = cached_xi
        elif (not lineups_ok_final) and is_priority_league and is_imminent_kickoff and API_FOOTBALL_KEY:
            fb_xi = fetch_apifootball_lineups_for_match(
                m.get("home_team") or "",
                m.get("away_team") or "",
                m.get("kickoff"),
            )
            if fb_xi.get("home_lineup") or fb_xi.get("away_lineup"):
                home_xi_final = fb_xi.get("home_lineup") or home_xi_final
                away_xi_final = fb_xi.get("away_lineup") or away_xi_final
                lineups_ok_final = bool(fb_xi.get("confirmed") or (home_xi_final and away_xi_final))
                lineup_src_final = "api_football"
                m["apifb_lineups_cache"] = {
                    "cached_at": datetime.now(timezone.utc).isoformat(),
                    "data": fb_xi,
                }

        m["home_lineup"] = home_xi_final
        m["away_lineup"] = away_xi_final
        m["lineups_confirmed"] = lineups_ok_final
        m["lineup_source"] = lineup_src_final
        if summary_info.get("referee"):
            m["referee"] = summary_info["referee"]
        prev_lineups_confirmed = bool(prev_pl.get("lineups_confirmed"))
        m["lineup_just_confirmed"] = bool(summary_info["lineups_confirmed"] and not prev_lineups_confirmed)

        # Conserve la première sélection et cote publiée pour calculer la CLV (Closing Line Value)
        if prev_pl.get("initial_pick") and prev_pl.get("initial_pick_odd"):
            m["initial_pick"] = prev_pl["initial_pick"]
            m["initial_pick_odd"] = float(prev_pl["initial_pick_odd"])
        elif prev_pl.get("recommended_pick") and prev_pl.get("bookmaker_odd"):
            m["initial_pick"] = prev_pl["recommended_pick"]
            m["initial_pick_odd"] = float(prev_pl["bookmaker_odd"])

        # Conserve les cotes d'ouverture FR et Sharp (Pinnacle/Betfair) pour détecter le Sharp Steam
        if isinstance(prev_pl.get("opening_odds"), dict) and prev_pl["opening_odds"].get("home"):
            m["opening_odds"] = prev_pl["opening_odds"]
        elif isinstance(prev_pl.get("odds_cache"), dict) and prev_pl["odds_cache"].get("home"):
            m["opening_odds"] = {
                "home": float(prev_pl["odds_cache"]["home"]),
                "draw": float(prev_pl["odds_cache"].get("draw") or 3.50),
                "away": float(prev_pl["odds_cache"]["away"]),
            }
        if isinstance(prev_pl.get("opening_sharp_odds"), dict) and prev_pl["opening_sharp_odds"].get("home"):
            m["opening_sharp_odds"] = prev_pl["opening_sharp_odds"]
        elif isinstance(prev_pl.get("sharp_benchmark"), dict) and prev_pl["sharp_benchmark"].get("home"):
            m["opening_sharp_odds"] = {
                "home": float(prev_pl["sharp_benchmark"]["home"]),
                "draw": float(prev_pl["sharp_benchmark"].get("draw") or 3.50),
                "away": float(prev_pl["sharp_benchmark"]["away"]),
            }

        if summary_info.get("espn_odds"):
            m["bookmaker_odds_real"] = summary_info["espn_odds"]

        # Conserve le verrouillage Sélection Officielle Top 10 si déjà attribué avant coup d'envoi
        if prev_pl.get("is_official_selection"):
            m["is_official_selection"] = True
            if prev_pl.get("official_selection_rank") is not None:
                m["official_selection_rank"] = int(prev_pl["official_selection_rank"])

        # Enrichissement H2H via API-Football (avec cache 24h dans Supabase)
        h2h_cache = prev_pl.get("apifb_h2h_cache") if isinstance(prev_pl.get("apifb_h2h_cache"), dict) else None
        if h2h_cache and _is_iso_recent(h2h_cache.get("cached_at"), 86400):
            m["apifb_h2h"] = h2h_cache.get("data") or {}
            m["apifb_h2h_cache"] = h2h_cache
        elif API_FOOTBALL_KEY and is_within_apifb_window:
            h2h_res = fetch_apifootball_h2h_for_match(
                m.get("home_team") or "",
                m.get("away_team") or "",
                m.get("kickoff"),
            )
            if h2h_res:
                m["apifb_h2h"] = h2h_res
                m["apifb_h2h_cache"] = {
                    "cached_at": datetime.now(timezone.utc).isoformat(),
                    "data": h2h_res,
                }

        # Statistiques de domination réelle (Clean Sheets, Failed-to-Score, buts 1re MT) via API-Football (cache 24h)
        tstats_cache = prev_pl.get("apifb_team_stats_cache") if isinstance(prev_pl.get("apifb_team_stats_cache"), dict) else None
        if tstats_cache and _is_iso_recent(tstats_cache.get("cached_at"), 86400):
            m["home_domination_stats"] = tstats_cache.get("home") or {}
            m["away_domination_stats"] = tstats_cache.get("away") or {}
            m["apifb_team_stats_cache"] = tstats_cache
        elif API_FOOTBALL_KEY and is_priority_league and is_within_apifb_window:
            h_ds = fetch_apifootball_team_domination_stats(m.get("home_team") or "", m.get("home_team") or "", m.get("away_team") or "", m.get("kickoff"))
            a_ds = fetch_apifootball_team_domination_stats(m.get("away_team") or "", m.get("home_team") or "", m.get("away_team") or "", m.get("kickoff"))
            if h_ds or a_ds:
                m["home_domination_stats"] = h_ds
                m["away_domination_stats"] = a_ds
                m["apifb_team_stats_cache"] = {
                    "cached_at": datetime.now(timezone.utc).isoformat(),
                    "home": h_ds,
                    "away": a_ds,
                }

        # Vraies cotes Double Chance & BTTS via API-Football (cache 2h)
        ex_odds_cache = prev_pl.get("apifb_extra_odds_cache") if isinstance(prev_pl.get("apifb_extra_odds_cache"), dict) else None
        if ex_odds_cache and _is_iso_recent(ex_odds_cache.get("cached_at"), 7200):
            if ex_odds_cache.get("double_chance"):
                m["bookmaker_dc_real"] = ex_odds_cache["double_chance"]
            if ex_odds_cache.get("btts") and not m.get("bookmaker_btts_real"):
                m["bookmaker_btts_real"] = ex_odds_cache["btts"]
            m["apifb_extra_odds_cache"] = ex_odds_cache
        elif API_FOOTBALL_KEY and is_priority_league and is_within_apifb_window:
            ex_res = fetch_apifootball_dc_btts_odds(m.get("home_team") or "", m.get("away_team") or "", m.get("kickoff"))
            if ex_res:
                if ex_res.get("double_chance"):
                    m["bookmaker_dc_real"] = ex_res["double_chance"]
                if ex_res.get("btts") and not m.get("bookmaker_btts_real"):
                    m["bookmaker_btts_real"] = ex_res["btts"]
                m["apifb_extra_odds_cache"] = {
                    "cached_at": datetime.now(timezone.utc).isoformat(),
                    **ex_res,
                }
        return m

    # Construction de la carte des derniers matchs (FT) pour calculer la fatigue ET la sur/sous-performance xG (régression à la moyenne)
    last_match_by_team: Dict[str, List[datetime]] = {}
    xg_diff_history_by_team: Dict[str, List[float]] = {}
    for prev_fid, prev_pl in existing_map.items():
        if prev_fid in (QUOTA_STATUS_FIXTURE_ID, DAILY_COMBOS_FIXTURE_ID) or not isinstance(prev_pl, dict):
            continue
        if prev_pl.get("status_short") != "FT":
            continue
        xg_obj = prev_pl.get("expected_goals")
        if not isinstance(xg_obj, dict):
            continue
        try:
            xg_h = float(xg_obj.get("home") or 0.0)
            xg_a = float(xg_obj.get("away") or 0.0)
            gh = float(prev_pl.get("goals_home") or 0.0)
            ga = float(prev_pl.get("goals_away") or 0.0)
            if xg_h > 0:
                nh = _norm_team(prev_pl.get("home_team") or "")
                if nh:
                    xg_diff_history_by_team.setdefault(nh, []).append(gh - xg_h)
            if xg_a > 0:
                na = _norm_team(prev_pl.get("away_team") or "")
                if na:
                    xg_diff_history_by_team.setdefault(na, []).append(ga - xg_a)
        except Exception:
            continue
    def _register_recent_match(h_name: str, a_name: str, ko_str: str, st: str):
        if st != "FT" or not ko_str:
            return
        try:
            dt_m = datetime.fromisoformat(str(ko_str).replace("Z", "+00:00"))
            if dt_m.tzinfo is None:
                dt_m = dt_m.replace(tzinfo=timezone.utc)
        except Exception:
            return
        for tn in (h_name, a_name):
            nk = _norm_team(tn or "")
            if nk:
                last_match_by_team.setdefault(nk, []).append(dt_m)

    for prev_fid, prev_pl in existing_map.items():
        if prev_fid in (QUOTA_STATUS_FIXTURE_ID, DAILY_COMBOS_FIXTURE_ID) or not isinstance(prev_pl, dict):
            continue
        _register_recent_match(
            prev_pl.get("home_team") or "",
            prev_pl.get("away_team") or "",
            prev_pl.get("kickoff") or "",
            prev_pl.get("status_short") or "",
        )
    for rm in all_raw:
        _register_recent_match(rm.get("home_team") or "", rm.get("away_team") or "", rm.get("kickoff") or "", rm.get("status_short") or "")

    # Carte des matchs à venir (NS) pour détecter l'effet "Match d'après" (Look-Ahead Spot)
    upcoming_by_team: Dict[str, List[Tuple[datetime, str, str]]] = {}
    for rm in all_raw:
        if rm.get("status_short") != "NS" or not rm.get("kickoff"):
            continue
        try:
            u_dt = datetime.fromisoformat(str(rm.get("kickoff")).replace("Z", "+00:00"))
            if u_dt.tzinfo is None:
                u_dt = u_dt.replace(tzinfo=timezone.utc)
        except Exception:
            continue
        rm_slug = str(rm.get("espn_slug") or "")
        rm_league = str(rm.get("league") or "")
        for tn in (rm.get("home_team") or "", rm.get("away_team") or ""):
            nk = _norm_team(tn)
            if nk:
                upcoming_by_team.setdefault(nk, []).append((u_dt, rm_slug, rm_league))

    for m_item in ordered:
        if m_item.get("status_short") != "NS":
            continue
        try:
            ko_dt = datetime.fromisoformat(str(m_item.get("kickoff") or "").replace("Z", "+00:00"))
            if ko_dt.tzinfo is None:
                ko_dt = ko_dt.replace(tzinfo=timezone.utc)
        except Exception:
            continue
        cur_slug = str(m_item.get("espn_slug") or "")
        is_cur_euro = cur_slug.startswith("uefa.")
        for side_k, la_k, t_key in (
            ("home_rest_days", "home_lookahead", "home_team"),
            ("away_rest_days", "away_lookahead", "away_team"),
        ):
            nk = _norm_team(m_item.get(t_key) or "")
            prev_dates = [d for d in last_match_by_team.get(nk, []) if 0.5 < (ko_dt - d).total_seconds() / 86400.0 <= 14.0]
            if prev_dates:
                most_recent = max(prev_dates)
                m_item[side_k] = round((ko_dt - most_recent).total_seconds() / 86400.0, 1)

            # Look-Ahead : match européen ou match officiel dans les 1.5 à 4.2 jours suivants
            next_matches = [
                (d, sl, lg) for (d, sl, lg) in upcoming_by_team.get(nk, [])
                if 1.5 <= (d - ko_dt).total_seconds() / 86400.0 <= 4.2
            ]
            if next_matches:
                next_matches.sort(key=lambda x: x[0])
                nd, n_slug, n_league = next_matches[0]
                days_to_next = round((nd - ko_dt).total_seconds() / 86400.0, 1)
                if (not is_cur_euro) and n_slug.startswith("uefa."):
                    m_item[la_k] = {"days": days_to_next, "league": n_league, "severity": "high"}
                elif days_to_next <= 3.2:
                    m_item[la_k] = {"days": days_to_next, "league": n_league, "severity": "medium"}

            # Historique sur/sous-performance xG (jusqu'aux 5 derniers matchs FT en base)
            xg_diffs = xg_diff_history_by_team.get(nk, [])[-5:]
            if len(xg_diffs) >= 2:
                xg_key = "home_xg_overperf" if t_key == "home_team" else "away_xg_overperf"
                m_item[xg_key] = round(sum(xg_diffs), 2)

    with ThreadPoolExecutor(max_workers=10) as pool:
        ordered = list(pool.map(_attach_details, ordered))

    quota_row_prev = existing_map.get(QUOTA_STATUS_FIXTURE_ID) or {}
    force_refresh_until = str(quota_row_prev.get("force_odds_refresh_until") or "").strip()
    force_odds_now = False
    if force_refresh_until:
        try:
            exp_dt = datetime.fromisoformat(force_refresh_until.replace("Z", "+00:00"))
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=timezone.utc)
            force_odds_now = exp_dt >= now_utc
        except Exception:
            force_odds_now = False
    if force_odds_now:
        print("[Odds API] ⚡ Rafraîchissement forcé demandé depuis le panel Admin (cache 3600s ignoré pour ce run).", flush=True)

    prematch_matches = sorted(
        [m for m in ordered if m.get("status_short") == "NS"],
        key=_kickoff_delta_seconds,
    )
    real_odds_applied = 0
    totals_applied = 0
    if ODDS_API_KEY and prematch_matches:
        sports_needing_fetch = set()
        for m in prematch_matches:
            fid = int(m["fixture_id"])
            prev_pl = existing_map.get(fid) or {}
            if prev_pl.get("refined_locked"):
                continue
            cached_odds = prev_pl.get("odds_cache") if isinstance(prev_pl.get("odds_cache"), dict) else None
            # Cache des cotes sur 2h (7200s) pour limiter la conso The Odds API, sauf si force_odds_now
            # ou si les compos viennent d'être confirmées dans les 90 min avant le coup d'envoi
            has_usable_odds = bool(cached_odds and cached_odds.get("home") and cached_odds.get("away"))
            if (not force_odds_now) and (not m.get("lineup_just_confirmed")) and has_usable_odds and _is_iso_recent(cached_odds.get("cached_at"), 7200):
                m["bookmaker_odds_real"] = {
                    "home": float(cached_odds["home"]),
                    "draw": float(cached_odds.get("draw") or 3.50),
                    "away": float(cached_odds["away"]),
                }
                if isinstance(cached_odds.get("totals"), dict):
                    m["bookmaker_totals_real"] = cached_odds["totals"]
                    if cached_odds["totals"]:
                        totals_applied += 1
                if cached_odds.get("dispersion_pct") is not None:
                    m["bookmaker_dispersion_pct"] = float(cached_odds["dispersion_pct"])
                if cached_odds.get("bookmaker_count") is not None:
                    m["bookmaker_count"] = int(cached_odds["bookmaker_count"])
                if isinstance(cached_odds.get("sharp_odds"), dict) and cached_odds["sharp_odds"].get("home"):
                    m["sharp_odds_real"] = cached_odds["sharp_odds"]
                if isinstance(cached_odds.get("btts"), dict) and cached_odds["btts"]:
                    m["bookmaker_btts_real"] = cached_odds["btts"]
                if isinstance(cached_odds.get("best_bookmakers"), dict):
                    m["best_bookmakers_real"] = cached_odds["best_bookmakers"]
                m["odds_cache"] = cached_odds
                API_USAGE_STATS["odds_cache_hits"] += 1
                real_odds_applied += 1
            elif m.get("espn_slug") in ESPN_TO_ODDS_SPORT_KEY:
                sports_needing_fetch.add(ESPN_TO_ODDS_SPORT_KEY[m["espn_slug"]])

        for sp_key in sorted(sports_needing_fetch)[:15]:
            try:
                if sp_key not in _ODDS_API_CACHE:
                    r_odds = requests.get(
                        f"https://api.the-odds-api.com/v4/sports/{sp_key}/odds",
                        params={
                            "apiKey": ODDS_API_KEY,
                            "regions": "fr,eu",
                            "markets": "h2h,totals",
                            "oddsFormat": "decimal",
                        },
                        timeout=6,
                    )
                    API_USAGE_STATS["odds_api_calls"] += 1
                    rem_hdr = r_odds.headers.get("x-requests-remaining")
                    used_hdr = r_odds.headers.get("x-requests-used")
                    if rem_hdr is not None:
                        API_USAGE_STATS["odds_requests_remaining"] = str(rem_hdr)
                    if used_hdr is not None:
                        API_USAGE_STATS["odds_requests_used"] = str(used_hdr)
                    if r_odds.status_code == 200:
                        _ODDS_API_CACHE[sp_key] = r_odds.json() or []
                    else:
                        print(f"[Odds API Info:{sp_key}] HTTP {r_odds.status_code}", flush=True)
                        _ODDS_API_CACHE[sp_key] = []
            except Exception as exc:
                print(f"[Odds API Err:{sp_key}] {str(exc)[:100]}", flush=True)
                continue

        alt_calls_used = 0
        max_alt_calls_per_run = 30
        for m in prematch_matches:
            if m.get("odds_cache"):
                continue
            sp_key = ESPN_TO_ODDS_SPORT_KEY.get(m.get("espn_slug") or "")
            events_odds = _ODDS_API_CACHE.get(sp_key) or []
            h_full = (m.get("home_team") or "").lower().strip()
            a_full = (m.get("away_team") or "").lower().strip()
            h_n = _norm_team(m.get("home_team") or "")
            a_n = _norm_team(m.get("away_team") or "")
            for ev_o in events_odds:
                o_h_full = (ev_o.get("home_team") or "").lower().strip()
                o_a_full = (ev_o.get("away_team") or "").lower().strip()
                o_h = _norm_team(ev_o.get("home_team") or "")
                o_a = _norm_team(ev_o.get("away_team") or "")
                match_h = (h_full and o_h_full and (h_full in o_h_full or o_h_full in h_full)) or (len(h_n) >= 3 and (h_n in o_h or o_h in h_n))
                match_a = (a_full and o_a_full and (a_full in o_a_full or o_a_full in a_full)) or (len(a_n) >= 3 and (a_n in o_a or o_a in a_n))
                if match_h and match_a:
                    all_bms = ev_o.get("bookmakers") or []
                    fr_bms = [bm for bm in all_bms if (bm.get("key") or "").lower() in FRENCH_BOOKMAKER_KEYS]
                    sharp_bms = [bm for bm in all_bms if (bm.get("key") or "").lower() in SHARP_BOOKMAKER_KEYS]
                    selected_bms = fr_bms if fr_bms else all_bms
                    if not selected_bms:
                        break

                    # Extraction des cotes Sharp (Pinnacle / Betfair) uniquement pour le benchmark de probabilité réelle
                    sh_h, sh_d, sh_a = [], [], []
                    for sbm in sharp_bms:
                        for smkt in sbm.get("markets") or []:
                            if smkt.get("key") != "h2h":
                                continue
                            for oc in smkt.get("outcomes") or []:
                                oc_raw = (oc.get("name") or "").lower().strip()
                                oc_norm = _norm_team(oc.get("name") or "")
                                price = oc.get("price")
                                if not isinstance(price, (int, float)) or price <= 1.01:
                                    continue
                                if oc_norm == "draw" or "nul" in oc_raw or "draw" in oc_raw:
                                    sh_d.append(float(price))
                                elif (h_full and (h_full in oc_raw or oc_raw in h_full)) or (len(h_n) >= 3 and (oc_norm in h_n or h_n in oc_norm)):
                                    sh_h.append(float(price))
                                elif (a_full and (a_full in oc_raw or oc_raw in a_full)) or (len(a_n) >= 3 and (oc_norm in a_n or a_n in oc_norm)):
                                    sh_a.append(float(price))
                    sharp_odds_obj = (
                        {
                            "home": round(sum(sh_h) / len(sh_h), 3),
                            "draw": round(sum(sh_d) / len(sh_d), 3) if sh_d else 3.50,
                            "away": round(sum(sh_a) / len(sh_a), 3),
                        }
                        if (sh_h and sh_a)
                        else None
                    )

                    h_list, d_list, a_list = [], [], []
                    totals_buckets: Dict[str, Dict[str, List[float]]] = {}
                    best_bms: Dict[str, Dict] = {}

                    def _track_best(k_slot: str, pr_val: float, bm_lbl: str):
                        cur_b = best_bms.get(k_slot)
                        if not cur_b or pr_val > float(cur_b.get("odd") or 0.0):
                            best_bms[k_slot] = {"odd": round(pr_val, 2), "bookmaker": bm_lbl}

                    for bm in selected_bms:
                        bm_lbl = _format_bookmaker_label(bm)
                        for mkt in bm.get("markets") or []:
                            m_key = mkt.get("key")
                            if m_key == "h2h":
                                for oc in mkt.get("outcomes") or []:
                                    oc_raw = (oc.get("name") or "").lower().strip()
                                    oc_norm = _norm_team(oc.get("name") or "")
                                    price = oc.get("price")
                                    if not isinstance(price, (int, float)) or price <= 1.01:
                                        continue
                                    pf = float(price)
                                    if oc_norm == "draw" or "nul" in oc_raw or "draw" in oc_raw:
                                        d_list.append(pf)
                                        _track_best("draw", pf, bm_lbl)
                                    elif (h_full and (h_full in oc_raw or oc_raw in h_full)) or (len(h_n) >= 3 and (oc_norm in h_n or h_n in oc_norm)):
                                        h_list.append(pf)
                                        _track_best("home", pf, bm_lbl)
                                    elif (a_full and (a_full in oc_raw or oc_raw in a_full)) or (len(a_n) >= 3 and (oc_norm in a_n or a_n in oc_norm)):
                                        a_list.append(pf)
                                        _track_best("away", pf, bm_lbl)
                            elif m_key == "totals":
                                for oc in mkt.get("outcomes") or []:
                                    pt = oc.get("point")
                                    price = oc.get("price")
                                    if pt is None or not isinstance(price, (int, float)) or price <= 1.01:
                                        continue
                                    pt_key = f"{float(pt):.1f}"
                                    if pt_key not in ALLOWED_GOAL_LINES:
                                        continue
                                    side = (oc.get("name") or "").strip().lower()
                                    slot = totals_buckets.setdefault(pt_key, {"over": [], "under": []})
                                    pf = float(price)
                                    if side == "over":
                                        slot["over"].append(pf)
                                        _track_best(f"over_{pt_key}", pf, bm_lbl)
                                    elif side == "under":
                                        slot["under"].append(pf)
                                        _track_best(f"under_{pt_key}", pf, bm_lbl)

                    totals_real: Dict[str, Dict[str, float]] = {}
                    for pt_key, sides in totals_buckets.items():
                        entry_t: Dict[str, float] = {}
                        if sides["over"]:
                            entry_t["over"] = round(sum(sides["over"]) / len(sides["over"]), 2)
                        if sides["under"]:
                            entry_t["under"] = round(sum(sides["under"]) / len(sides["under"]), 2)
                        if entry_t:
                            totals_real[pt_key] = entry_t

                    ev_odd_id = str(ev_o.get("id") or "")
                    is_soon = True
                    try:
                        ko_dt = datetime.fromisoformat(str(m.get("kickoff") or "").replace("Z", "+00:00"))
                        is_soon = (ko_dt - datetime.now(timezone.utc)).total_seconds() <= 24 * 3600
                    except Exception:
                        pass

                    btts_real: Dict[str, float] = {}
                    if ev_odd_id and is_soon and alt_calls_used < max_alt_calls_per_run:
                        alt_calls_used += 1
                        alt_lines, btts_real = _fetch_fr_event_markets(sp_key, ev_odd_id)
                        for pt_k, slot_v in alt_lines.items():
                            totals_real[pt_k] = slot_v

                    totals_real = _maybe_apply_apifootball_fallback(m, totals_real)

                    if h_list and a_list:
                        avg_h = sum(h_list) / len(h_list)
                        avg_d = (sum(d_list) / len(d_list)) if d_list else 3.50
                        avg_a = sum(a_list) / len(a_list)
                        # Dispersion des cotes entre bookmakers FR (indice de désaccord du marché)
                        spread_h = (max(h_list) - min(h_list)) / avg_h if len(h_list) >= 2 and avg_h > 0 else 0.0
                        spread_a = (max(a_list) - min(a_list)) / avg_a if len(a_list) >= 2 and avg_a > 0 else 0.0
                        dispersion_pct = round(max(spread_h, spread_a) * 100.0, 1)

                        odds_obj = {
                            "home": round(avg_h, 2),
                            "draw": round(avg_d, 2),
                            "away": round(avg_a, 2),
                        }
                        m["bookmaker_odds_real"] = odds_obj
                        if sharp_odds_obj:
                            m["sharp_odds_real"] = sharp_odds_obj
                        m["bookmaker_dispersion_pct"] = dispersion_pct
                        m["bookmaker_count"] = len(selected_bms)
                        m["bookmaker_totals_real"] = totals_real
                        if btts_real:
                            m["bookmaker_btts_real"] = btts_real
                        if best_bms:
                            m["best_bookmakers_real"] = best_bms
                        if totals_real:
                            totals_applied += 1
                        m["odds_cache"] = {
                            "cached_at": datetime.now(timezone.utc).isoformat(),
                            "source_region": "fr_alt",
                            **odds_obj,
                            "sharp_odds": sharp_odds_obj,
                            "dispersion_pct": dispersion_pct,
                            "bookmaker_count": len(selected_bms),
                            "totals": totals_real,
                            "btts": btts_real,
                            "best_bookmakers": best_bms,
                        }
                        real_odds_applied += 1
                    break

    for m in prematch_matches:
        if m.get("odds_cache"):
            continue
        cur_totals = dict(m.get("bookmaker_totals_real") or {})
        updated_totals = _maybe_apply_apifootball_fallback(m, cur_totals)
        if updated_totals != cur_totals:
            m["bookmaker_totals_real"] = updated_totals
            if not m.get("bookmaker_odds_real"):
                m["bookmaker_odds_real"] = {"home": 2.10, "draw": 3.40, "away": 3.30}
            m["odds_cache"] = {
                "cached_at": datetime.now(timezone.utc).isoformat(),
                "source_region": "fr_alt",
                **m["bookmaker_odds_real"],
                "totals": updated_totals,
            }
            totals_applied += 1

    print(
        f"[Odds API Résumé] {real_odds_applied} match(s) avec cotes FR (totals: {totals_applied} | cache hits: {API_USAGE_STATS['odds_cache_hits']}) | "
        f"Requêtes utilisées ce run: {API_USAGE_STATS['odds_api_calls']} | Restantes: {API_USAGE_STATS['odds_requests_remaining']} | "
        f"API-Football fallback: {API_FOOTBALL_QUOTA['used_this_run']} req (+{API_FOOTBALL_QUOTA['matches_enriched']} matchs 2.5)",
        flush=True,
    )
    return ordered


def _poisson_pmf(k: int, lam: float) -> float:
    lam_safe = max(0.01, float(lam))
    return math.exp(-lam_safe) * (lam_safe ** k) / math.factorial(k)


def _dixon_coles_tau(i: int, j: int, lam_h: float, lam_a: float, rho: float = -0.10) -> float:
    """Facteur de correction Dixon-Coles pour les scores faibles (0-0, 1-0, 0-1, 1-1)."""
    if i == 0 and j == 0:
        return max(0.05, 1.0 - lam_h * lam_a * rho)
    if i == 0 and j == 1:
        return max(0.05, 1.0 + lam_h * rho)
    if i == 1 and j == 0:
        return max(0.05, 1.0 + lam_a * rho)
    if i == 1 and j == 1:
        return max(0.05, 1.0 - rho)
    return 1.0


def _devig_power(odds_list: List[float]) -> List[float]:
    """
    Dé-margination méthode Power (corrige le favorite-longshot bias).
    Résout sum((1 / o_i)^k) = 1 par dichotomie pour obtenir les probabilités réelles.
    """
    raw_inv = [1.0 / max(1.01, float(o)) for o in odds_list]
    s_raw = sum(raw_inv)
    if s_raw <= 1.0:
        return [p / s_raw for p in raw_inv]

    lo, hi = 1.0, 3.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        val = sum(p ** mid for p in raw_inv)
        if val > 1.0:
            lo = mid
        else:
            hi = mid
    k_opt = 0.5 * (lo + hi)
    probs = [p ** k_opt for p in raw_inv]
    s_p = sum(probs)
    return [p / s_p for p in probs]


def _bivariate_poisson_matrix(
    lam_h: float,
    lam_a: float,
    lam_shared: float = 0.08,
    rho: float = -0.10,
    max_g: int = 10,
) -> List[List[float]]:
    """
    Calcule la matrice jointe de scores (i, j) par modèle Poisson bivarié
    (composante commune lam_shared capturant l'ouverture du jeu) combiné
    au raffinement Dixon-Coles sur les petits scores.
    """
    l3 = max(0.0, min(0.22, float(lam_shared), 0.35 * lam_h, 0.35 * lam_a))
    l1 = max(0.05, lam_h - l3)
    l2 = max(0.05, lam_a - l3)

    pmf1 = [_poisson_pmf(k, l1) for k in range(max_g + 1)]
    pmf2 = [_poisson_pmf(k, l2) for k in range(max_g + 1)]
    pmf3 = [_poisson_pmf(k, l3) for k in range(max_g + 1)] if l3 > 0 else [1.0] + [0.0] * max_g

    mat = [[0.0] * (max_g + 1) for _ in range(max_g + 1)]
    total = 0.0
    for i in range(max_g + 1):
        for j in range(max_g + 1):
            p_ij = 0.0
            lim_k = min(i, j)
            for k in range(lim_k + 1):
                p_ij += pmf1[i - k] * pmf2[j - k] * pmf3[k]
            p_ij *= _dixon_coles_tau(i, j, lam_h, lam_a, rho=rho)
            mat[i][j] = p_ij
            total += p_ij

    if total > 0:
        inv_tot = 1.0 / total
        for i in range(max_g + 1):
            for j in range(max_g + 1):
                mat[i][j] *= inv_tot
    return mat


def _compute_team_elo_ratings(existing_predictions: Dict[int, Dict]) -> Dict[str, Dict[str, float]]:
    """
    Calcule un classement Elo dynamique (base 1500) + indices attaque/défense relatifs
    à partir de l'historique chronologique des matchs FT dans Supabase (force du calendrier).
    """
    ft_rows = []
    for fid, pl in (existing_predictions or {}).items():
        if fid in (QUOTA_STATUS_FIXTURE_ID, DAILY_COMBOS_FIXTURE_ID) or not isinstance(pl, dict):
            continue
        if pl.get("status_short") != "FT":
            continue
        h_n = _norm_team(pl.get("home_team") or "")
        a_n = _norm_team(pl.get("away_team") or "")
        if not h_n or not a_n:
            continue
        ft_rows.append((str(pl.get("kickoff") or ""), h_n, a_n, int(pl.get("goals_home") or 0), int(pl.get("goals_away") or 0)))

    ft_rows.sort(key=lambda x: x[0])
    ratings: Dict[str, Dict[str, float]] = {}

    for _, h_n, a_n, gh, ga in ft_rows:
        rh = ratings.setdefault(h_n, {"elo": 1500.0, "att": 1.0, "def": 1.0, "matches": 0})
        ra = ratings.setdefault(a_n, {"elo": 1500.0, "att": 1.0, "def": 1.0, "matches": 0})

        exp_h = 1.0 / (1.0 + 10.0 ** ((ra["elo"] - (rh["elo"] + 55.0)) / 400.0))
        score_h = 1.0 if gh > ga else (0.5 if gh == ga else 0.0)
        goal_diff = abs(gh - ga)
        k_val = 22.0 * (1.0 + 0.25 * min(3, max(0, goal_diff - 1)))

        rh["elo"] = round(rh["elo"] + k_val * (score_h - exp_h), 1)
        ra["elo"] = round(ra["elo"] + k_val * ((1.0 - score_h) - (1.0 - exp_h)), 1)

        # Mise à jour douce de l'indice attaque/défense pondéré par la force adverse
        opp_a_strength = max(0.75, min(1.30, ra["elo"] / 1500.0))
        opp_h_strength = max(0.75, min(1.30, rh["elo"] / 1500.0))
        rh["att"] = round(0.85 * rh["att"] + 0.15 * max(0.5, min(1.8, (gh / 1.35) * opp_a_strength)), 3)
        rh["def"] = round(0.85 * rh["def"] + 0.15 * max(0.5, min(1.8, (ga / 1.15) / opp_a_strength)), 3)
        ra["att"] = round(0.85 * ra["att"] + 0.15 * max(0.5, min(1.8, (ga / 1.15) * opp_h_strength)), 3)
        ra["def"] = round(0.85 * ra["def"] + 0.15 * max(0.5, min(1.8, (gh / 1.35) / opp_h_strength)), 3)
        rh["matches"] += 1
        ra["matches"] += 1

    return ratings


def _compute_adaptive_market_biases(existing_predictions: Dict[int, Dict]) -> Dict[str, float]:
    """
    Auto-optimise MARKET_BIAS_OVERRIDES à partir des performances réelles FT en base Supabase
    dès qu'un marché dépasse 12 pronostics clôturés (borné dans [-6.0, +6.0]).
    """
    biases = dict(MARKET_BIAS_OVERRIDES)
    ft_payloads = [
        pl for fid, pl in (existing_predictions or {}).items()
        if fid not in (QUOTA_STATUS_FIXTURE_ID, DAILY_COMBOS_FIXTURE_ID) and isinstance(pl, dict) and pl.get("status_short") == "FT"
    ]
    perf = _compute_market_performance_summary(ft_payloads)
    mkt_map = {
        "Issue du match (1N2)": "Issue du match (1N2)",
        "Double Chance": "Double Chance",
        "Nombre de buts (FT)": "Nombre de buts (FT)",
        "BTTS": "Les 2 équipes marquent (BTTS)",
        "Mi-Temps (HT)": "Résultat Mi-Temps (HT)",
    }
    for p_key, b_key in mkt_map.items():
        st = perf.get(p_key)
        if not st:
            continue
        n_tot = int(st.get("won", 0)) + int(st.get("lost", 0))
        if n_tot < 12:
            continue
        roi = float(st.get("profit_units", 0.0)) / n_tot
        win_rate = float(st.get("won", 0)) / n_tot
        adj = max(-2.5, min(2.5, roi * 12.0 + (win_rate - 0.58) * 5.0))
        biases[b_key] = round(max(-6.0, min(6.0, biases.get(b_key, 0.0) + adj)), 2)
    return biases


def _compute_absent_penalty(
    absents: List[str],
    scorers: List[Dict],
    lineup: List[str],
    goalkeepers: Optional[List[str]] = None,
    defenders: Optional[List[str]] = None,
) -> Tuple[float, float, List[str], List[str]]:
    """
    Calcule l'impact offensif (malus attaque de l'équipe) ET défensif (hausse xG adverse
    en cas d'absence du gardien n°1 ou de défenseurs clés), en distinguant forfaits confirmés
    et simples incertitudes.
    Retourne (off_mult, def_leak_mult, flagged_stars, flagged_defenders).
    """
    if not absents:
        return 1.0, 1.0, [], []

    star_norms = {_norm_player(s.get("player")) for s in (scorers or []) if s.get("player")}
    star_norms.discard("")
    top_star_norms = {_norm_player((scorers[0] or {}).get("player"))} if scorers else set()
    top_star_norms.discard("")
    starter_norms = {_norm_player(p) for p in (lineup or []) if p}
    starter_norms.discard("")
    gk_norms = {_norm_player(p) for p in (goalkeepers or []) if p}
    gk_norms.discard("")
    def_norms = {_norm_player(p) for p in (defenders or []) if p}
    def_norms.discard("")

    star_keywords = (
        "haaland", "mbappe", "mbappé", "salah", "bellingham", "vinicius", "vinícius",
        "lewandowski", "kane", "saka", "palmer", "yamal", "foden", "odegaard", "ødegård",
        "dembele", "dembélé", "barcola", "martinez", "lautaro", "osimhen", "gyokeres",
        "gyökeres", "wirtz", "musiala", "isak", "rodri", "valverde", "griezmann",
    )
    gk_keywords = ("gardien", "goalkeeper", "keeper", "courtois", "alisson", "donnarumma", "maignan", "neuer", "ederson", "oblak", "terstegen", "chevalier")
    def_keywords = ("défenseur", "defenseur", "defender", "saliba", "vandijk", "rudiger", "rüdiger", "marquinhos", "hakimi", "bastoni", "araujo", "gabriel", "dias")

    doubt_keywords = ("incertain", "doubt", "questionable", "reprise", "ménagé", "rotation")
    confirmed_keywords = ("blessé", "forfait", "suspendu", "carton rouge", "out", "injured", "suspended", "absent")

    total_off_drop = 0.0
    total_def_leak = 0.0
    flagged_stars: List[str] = []
    flagged_defenders: List[str] = []

    for raw_abs in absents[:8]:
        txt = str(raw_abs or "").strip()
        if not txt:
            continue
        low_txt = txt.lower()
        p_norm = _norm_player(txt)
        is_top_star = bool(p_norm and (p_norm in top_star_norms or any(sk in p_norm for sk in star_keywords)))
        is_key_scorer = bool(p_norm and p_norm in star_norms)
        is_gk = bool((p_norm and p_norm in gk_norms) or any(gk in low_txt or gk in p_norm for gk in gk_keywords))
        is_def = bool((p_norm and p_norm in def_norms) or any(dk in low_txt or dk in p_norm for dk in def_keywords))
        is_starter = bool(p_norm and p_norm in starter_norms)

        is_doubt_only = any(dk in low_txt for dk in doubt_keywords) and not any(ck in low_txt for ck in confirmed_keywords)
        certainty_weight = 0.45 if is_doubt_only else 1.0

        if is_top_star:
            total_off_drop += 0.13 * certainty_weight
            if not is_doubt_only:
                flagged_stars.append(f"{txt} [Star/Buteur clé]")
        elif is_key_scorer:
            total_off_drop += 0.08 * certainty_weight
            if not is_doubt_only:
                flagged_stars.append(f"{txt} [Attaquant/Buteur]")
        elif is_gk:
            total_def_leak += 0.10 * certainty_weight
            if not is_doubt_only:
                flagged_defenders.append(f"{txt} [Gardien]")
        elif is_def:
            total_def_leak += 0.055 * certainty_weight
            if not is_doubt_only:
                flagged_defenders.append(f"{txt} [Défenseur clé]")
        elif is_starter:
            total_off_drop += 0.035 * certainty_weight
            total_def_leak += 0.02 * certainty_weight
        else:
            total_off_drop += 0.015 * certainty_weight

    capped_off_drop = min(0.30, total_off_drop)
    capped_def_leak = min(0.20, total_def_leak)
    return round(1.0 - capped_off_drop, 4), round(1.0 + capped_def_leak, 4), flagged_stars, flagged_defenders


def _compute_motivation_multiplier(standing: Dict, is_cup: bool) -> Tuple[float, str]:
    """Estime le niveau d'enjeu (course au titre, Europe, maintien ou ventre mou en fin de saison)."""
    if is_cup:
        return 1.0, ""
    rank = int(standing.get("rank") or 0)
    total = int(standing.get("total_teams") or 0)
    gp = int(standing.get("games_played") or 0)
    if rank <= 0 or total < 10 or gp < 20:
        return 1.0, ""
    if rank <= 2:
        return 1.03, "Course au titre"
    if rank >= total - 3:
        return 1.035, "Lutte pour le maintien"
    if rank <= 5:
        return 1.015, "Course à l'Europe"
    if gp >= 26 and 7 <= rank <= total - 6:
        return 0.97, "Ventre mou (enjeu limité)"
    return 1.0, ""


def _compute_brier_calibration(existing_predictions: Dict[int, Dict]) -> Dict:
    """
    Calcule le Brier Score multi-classes (1N2) sur l'historique FT de Supabase
    et ajuste automatiquement le poids Modèle / Marché dans une plage sécurisée [0.30, 0.45].
    """
    brier_sum = 0.0
    sample_count = 0
    for fid, pl in (existing_predictions or {}).items():
        if fid in (QUOTA_STATUS_FIXTURE_ID, DAILY_COMBOS_FIXTURE_ID) or not isinstance(pl, dict):
            continue
        if pl.get("status_short") != "FT":
            continue
        fp = pl.get("final_probabilities")
        if not isinstance(fp, dict):
            continue
        try:
            p1 = float(str(fp.get("1") or "0").replace("%", "")) / 100.0
            pn = float(str(fp.get("N") or "0").replace("%", "")) / 100.0
            p2 = float(str(fp.get("2") or "0").replace("%", "")) / 100.0
            if (p1 + pn + p2) < 0.5:
                continue
            gh = int(pl.get("goals_home") or 0)
            ga = int(pl.get("goals_away") or 0)
            y1 = 1.0 if gh > ga else 0.0
            yn = 1.0 if gh == ga else 0.0
            y2 = 1.0 if ga > gh else 0.0
            brier_sum += (p1 - y1) ** 2 + (pn - yn) ** 2 + (p2 - y2) ** 2
            sample_count += 1
        except Exception:
            continue

    if sample_count < 10:
        return {"brier_score": None, "sample_size": sample_count, "active_model_weight": 0.38}

    brier_avg = round(brier_sum / sample_count, 4)
    if brier_avg <= 0.55:
        weight = 0.43
    elif brier_avg <= 0.60:
        weight = 0.38
    elif brier_avg <= 0.65:
        weight = 0.34
    else:
        weight = 0.30
    return {"brier_score": brier_avg, "sample_size": sample_count, "active_model_weight": weight}

def _compute_ml_logloss_calibration(existing_predictions: Dict[int, Dict]) -> Dict:
    """
    Auto-calibration légère (régression logistique L2 sur Log-Loss, pure Python) :
    dès que la base atteint >= 300 matchs FT, optimise automatiquement la température de
    calibration et le poids Modèle / Marché pour minimiser la Log-Loss multi-classes.
    """
    samples = []
    for fid, pl in (existing_predictions or {}).items():
        if fid in (QUOTA_STATUS_FIXTURE_ID, DAILY_COMBOS_FIXTURE_ID) or not isinstance(pl, dict):
            continue
        if pl.get("status_short") != "FT":
            continue
        fp = pl.get("final_probabilities")
        if not isinstance(fp, dict):
            continue
        try:
            p1 = max(0.02, min(0.96, float(str(fp.get("1") or "0").replace("%", "")) / 100.0))
            pn = max(0.02, min(0.96, float(str(fp.get("N") or "0").replace("%", "")) / 100.0))
            p2 = max(0.02, min(0.96, float(str(fp.get("2") or "0").replace("%", "")) / 100.0))
            s = p1 + pn + p2
            if s < 0.5:
                continue
            p1, pn, p2 = p1 / s, pn / s, p2 / s
            gh = int(pl.get("goals_home") or 0)
            ga = int(pl.get("goals_away") or 0)
            y_idx = 0 if gh > ga else (1 if gh == ga else 2)
            samples.append(((p1, pn, p2), y_idx))
        except Exception:
            continue

    n = len(samples)
    if n < 30:
        return {"log_loss": None, "ml_active": False, "optimal_gamma": 1.03, "ml_sample_size": n}

    def _eval_gamma(gamma_val: float) -> float:
        ll = 0.0
        for (p1, pn, p2), y_idx in samples:
            q1, qn, q2 = p1 ** gamma_val, pn ** gamma_val, p2 ** gamma_val
            qs = q1 + qn + q2
            prob_y = [q1 / qs, qn / qs, q2 / qs][y_idx]
            ll -= math.log(max(1e-6, prob_y))
        return ll / n

    base_ll = _eval_gamma(1.03)
    if n < 300:
        return {"log_loss": round(base_ll, 4), "ml_active": False, "optimal_gamma": 1.03, "ml_sample_size": n}

    # Recherche par grille fine + régularisation L2 autour de 1.03 pour éviter tout sur-apprentissage
    best_gamma = 1.03
    best_obj = base_ll
    for step in range(85, 126, 2):
        g = step / 100.0
        obj = _eval_gamma(g) + 0.015 * ((g - 1.03) ** 2)
        if obj < best_obj:
            best_obj = obj
            best_gamma = g

    return {
        "log_loss": round(_eval_gamma(best_gamma), 4),
        "ml_active": True,
        "optimal_gamma": round(best_gamma, 2),
        "ml_sample_size": n,
    }


def _compute_fractional_kelly_units(prob_pct: float, odd_val: float, fraction: float = 0.25) -> float:
    """
    Calcule la mise conseillée en Critère de Kelly fractionné (1/4 Kelly) bornée entre 0.5 U et 2.0 U.
    f* = fraction * ((p * o - 1) / (o - 1))
    """
    p = max(0.05, min(0.95, float(prob_pct or 0.0) / 100.0))
    o = float(odd_val or 0.0)
    if o <= 1.05:
        return 0.5
    ev = p * o - 1.0
    if ev <= 0.0:
        return 0.5
    kelly_f = fraction * (ev / (o - 1.0))
    # Conversion en unités (1 U = 1% bankroll -> 100 * kelly_f), borné [0.5 U, 2.0 U]
    units = kelly_f * 25.0
    return round(max(0.5, min(2.0, units)), 2)



def _calibrate_totals_scale_from_market(lam_h: float, lam_a: float, real_totals: Dict[str, Dict[str, float]], max_g: int = 12) -> float:
    """
    Ajuste le facteur d'échelle des buts (lam_h + lam_a) par dichotomie afin que
    la probabilité Poisson du seuil fourni par le bookmaker corresponde à sa cote réelle.
    """
    if not real_totals:
        return 1.0

    chosen_pt: Optional[float] = None
    chosen_ov_odd: Optional[float] = None
    for pref_key in ("2.5", "3.5", "1.5", "4.5", "3.0", "5.5"):
        slot = real_totals.get(pref_key) or {}
        if slot.get("over"):
            chosen_pt = float(pref_key)
            chosen_ov_odd = float(slot["over"])
            break
    if chosen_pt is None:
        for k_str in sorted(real_totals.keys(), key=lambda x: float(x)):
            slot = real_totals.get(k_str) or {}
            if isinstance(slot, dict) and slot.get("over"):
                try:
                    chosen_pt = float(k_str)
                    chosen_ov_odd = float(slot["over"])
                    break
                except Exception:
                    continue

    if chosen_pt is None or not chosen_ov_odd or chosen_ov_odd <= 1.01:
        return 1.0

    target_prob = max(0.05, min(0.96, 0.945 / chosen_ov_odd))

    def _prob_over_threshold(scale: float) -> float:
        lh = max(0.05, lam_h * scale)
        la = max(0.05, lam_a * scale)
        ph = [_poisson_pmf(i, lh) for i in range(max_g + 1)]
        pa = [_poisson_pmf(j, la) for j in range(max_g + 1)]
        p_strict_gt = 0.0
        p_eq = 0.0
        is_half = abs((chosen_pt * 2) % 2 - 1) < 1e-6
        int_pt = int(round(chosen_pt))
        for i in range(max_g + 1):
            for j in range(max_g + 1):
                g = i + j
                pr = ph[i] * pa[j]
                if g > chosen_pt:
                    p_strict_gt += pr
                elif not is_half and g == int_pt:
                    p_eq += pr
        if not is_half and p_eq < 0.95:
            return p_strict_gt / max(0.05, 1.0 - p_eq)
        return p_strict_gt

    lo, hi = 0.45, 2.50
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if _prob_over_threshold(mid) < target_prob:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 4)

def _build_bettor_summary(
    home: str,
    away: str,
    h_st: Dict,
    a_st: Dict,
    lam_h_goals: float,
    lam_a_goals: float,
    pick: str,
    odd: float,
    conf_grade: str,
    is_no_bet_trap: bool,
    h_xg_ov,
    a_xg_ov,
    h_rest,
    a_rest,
) -> str:
    """Synthèse courte orientée décision pour guider les parieurs."""
    if is_no_bet_trap:
        return f"Prudence recommandée : match piégeux ou manque de lisibilité, privilégiez une mise réduite ou l'abstention sur {home} - {away}."

    parts: List[str] = []
    if lam_h_goals - lam_a_goals >= 0.45:
        parts.append(f"{home} domine nettement le volume offensif attendu ({lam_h_goals:.2f} vs {lam_a_goals:.2f} xG)")
    elif lam_a_goals - lam_h_goals >= 0.45:
        parts.append(f"{away} prend l'ascendant offensif attendu ({lam_a_goals:.2f} vs {lam_h_goals:.2f} xG)")
    else:
        parts.append(f"Duel équilibré sur le papier ({lam_h_goals:.2f} vs {lam_a_goals:.2f} xG)")

    h_form = float(h_st.get("form_delta") or 0.0)
    a_form = float(a_st.get("form_delta") or 0.0)
    if h_form >= 0.06:
        parts.append(f"{home} en dynamique positive")
    elif h_form <= -0.06:
        parts.append(f"{home} en perte de vitesse")
    if a_form >= 0.06:
        parts.append(f"{away} en bonne dynamique")
    elif a_form <= -0.06:
        parts.append(f"{away} en difficulté")

    if h_xg_ov is not None and float(h_xg_ov) >= 2.0:
        parts.append(f"attention à une régression de {home} (sur-régime xG)")
    elif a_xg_ov is not None and float(a_xg_ov) >= 2.0:
        parts.append(f"attention à une régression de {away} (sur-régime xG)")

    if h_rest is not None and float(h_rest) <= 3.2:
        parts.append(f"repos court pour {home} ({h_rest}j)")
    if a_rest is not None and float(a_rest) <= 3.2:
        parts.append(f"repos court pour {away} ({a_rest}j)")

    core = " ; ".join(parts[:3])
    return f"En résumé ({conf_grade}) : {core}. Angle retenu : {pick} (@{odd:.2f})."
def compute_basic_payload(m: Dict, model_weight: float = 0.38, elo_ratings: Optional[Dict[str, Dict[str, float]]] = None, market_biases: Optional[Dict[str, float]] = None, calibration_gamma: float = 1.03) -> Dict:
    """
    Calcule les espérances de buts (lambda_home, lambda_away), les probabilités FT/HT/Buts/BTTS/Double Chance,
    intègre les vraies cotes bookmakers français ('h2h', 'totals' et 'alternate_totals' + fallback API-Football)
    lorsqu'elles sont disponibles, et n'expose dans goals_lines que les seuils réellement ouverts, triés croissant.
    """
    home = m["home_team"]
    away = m["away_team"]
    h_st = m.get("home_standing") or {}
    a_st = m.get("away_standing") or {}
    h_rank = int(h_st.get("rank") or 10)
    a_rank = int(a_st.get("rank") or 10)
    is_cup = any(k in (m.get("espn_slug") or "").lower() for k in ("coupe", "cup", "pokal", "copa", "coppa"))

    real_odds = m.get("bookmaker_odds_real")
    has_real_odds = bool(real_odds and real_odds.get("home") and real_odds.get("away"))

    league_prof = LEAGUE_PROFILES.get(m.get("espn_slug") or "", DEFAULT_LEAGUE_PROFILE)
    league_avg_goals = float(league_prof["avg_goals"])
    league_rho = float(league_prof["rho"])
    league_home_adv = float(league_prof["home_adv"])

    # Splits Domicile / Extérieur (réels si fournis par ESPN, sinon ajustés domicile/extérieur)
    gf_h = h_st.get("home_gf_per_game") if h_st.get("home_gf_per_game") is not None else h_st.get("gf_per_game")
    ga_h = h_st.get("home_ga_per_game") if h_st.get("home_ga_per_game") is not None else h_st.get("ga_per_game")
    gf_a = a_st.get("away_gf_per_game") if a_st.get("away_gf_per_game") is not None else a_st.get("gf_per_game")
    ga_a = a_st.get("away_ga_per_game") if a_st.get("away_ga_per_game") is not None else a_st.get("ga_per_game")

    avg_goals_pool = [v for v in (gf_h, ga_h, gf_a, ga_a) if v is not None]
    mean_scoring_rate = (sum(float(x) for x in avg_goals_pool) / len(avg_goals_pool)) if avg_goals_pool else (league_avg_goals / 2.0)
    is_low_scoring_tie = mean_scoring_rate < 1.05

    sharp_odds = m.get("sharp_odds_real") if isinstance(m.get("sharp_odds_real"), dict) else None
    has_sharp_odds = bool(sharp_odds and sharp_odds.get("home") and sharp_odds.get("away"))

    # 1) Probabilités de référence Marché (Sharp Pinnacle/Betfair prioritaire, sinon FR) — calculées séparément
    base_p1, base_pn, base_p2 = 0.40, 0.28, 0.32
    if has_real_odds:
        if has_sharp_odds:
            ref_h = float(sharp_odds["home"])
            ref_d = float(sharp_odds.get("draw") or 3.50)
            ref_a = float(sharp_odds["away"])
        else:
            ref_h = float(real_odds["home"])
            ref_d = float(real_odds.get("draw") or 3.50)
            ref_a = float(real_odds["away"])
        base_p1, base_pn, base_p2 = _devig_power([ref_h, ref_d, ref_a])

    # 2) Modèle Statistique Pur (strictement indépendant des cotes pour éviter tout double comptage)
    rank_diff = (a_rank - h_rank) * 0.042
    gd_h = int(h_st.get("gd") or 0)
    gd_a = int(a_st.get("gd") or 0)
    gd_diff = max(-0.55, min(0.55, (gd_h - gd_a) * 0.018))
    base_h = (league_avg_goals * 0.52) * (league_home_adv / 1.12)
    base_a = league_avg_goals - base_h
    lam_h = max(0.42, min(3.40, base_h + rank_diff + gd_diff))
    lam_a = max(0.32, min(3.10, base_a - rank_diff - gd_diff))

    if gf_h is not None and ga_a is not None:
        att_def_h = max(0.42, min(3.45, (float(gf_h) + float(ga_a)) * 0.52))
        lam_h = 0.45 * lam_h + 0.55 * att_def_h
    if gf_a is not None and ga_h is not None:
        att_def_a = max(0.38, min(3.20, (float(gf_a) + float(ga_h)) * 0.52))
        lam_a = 0.45 * lam_a + 0.55 * att_def_a

    # Intégration douce des confrontations directes H2H (API-Football) dans le modèle statistique pur
    apifb_h2h = m.get("apifb_h2h") if isinstance(m.get("apifb_h2h"), dict) else {}
    h2h_note = ""
    if apifb_h2h and int(apifb_h2h.get("sample") or 0) >= 3:
        h2h_avg_g = float(apifb_h2h.get("avg_goals") or league_avg_goals)
        h2h_h_wr = float(apifb_h2h.get("home_win_rate") or 0.4)
        h2h_a_wr = float(apifb_h2h.get("away_win_rate") or 0.3)
        h2h_scale = max(0.90, min(1.10, (h2h_avg_g / max(1.5, lam_h + lam_a)) ** 0.25))
        lam_h *= h2h_scale * (1.0 + max(-0.06, min(0.06, (h2h_h_wr - h2h_a_wr) * 0.12)))
        lam_a *= h2h_scale * (1.0 + max(-0.06, min(0.06, (h2h_a_wr - h2h_h_wr) * 0.12)))
        h2h_note = f" H2H ({apifb_h2h['sample']} matchs) : moy. {h2h_avg_g:.1f} buts/m."

    # Intégration des statistiques de domination réelle API-Football (Clean Sheets & Failed-to-Score)
    h_dom = m.get("home_domination_stats") if isinstance(m.get("home_domination_stats"), dict) else {}
    a_dom = m.get("away_domination_stats") if isinstance(m.get("away_domination_stats"), dict) else {}
    if h_dom and a_dom:
        h_cs = float(h_dom.get("clean_sheet_rate") or 0.25)
        a_cs = float(a_dom.get("clean_sheet_rate") or 0.25)
        h_fts = float(h_dom.get("failed_to_score_rate") or 0.25)
        a_fts = float(a_dom.get("failed_to_score_rate") or 0.25)
        # Défense solide adverse (CS élevé) ou attaque muette (FTS élevé) réduit l'espérance de buts
        lam_h *= max(0.90, min(1.08, 1.0 - (a_cs - 0.28) * 0.18 - (h_fts - 0.25) * 0.16))
        lam_a *= max(0.90, min(1.08, 1.0 - (h_cs - 0.28) * 0.18 - (a_fts - 0.25) * 0.16))

    # Pondération par récence (forme sur les 5 derniers matchs)
    h_form = float(h_st.get("form_delta") or 0.0)
    a_form = float(a_st.get("form_delta") or 0.0)
    form_scale = 0.65 if has_real_odds else 0.95
    lam_h *= max(0.84, min(1.16, 1.0 + h_form * form_scale))
    lam_a *= max(0.84, min(1.16, 1.0 + a_form * form_scale))

    # Ajustement Elo dynamique (Force du calendrier : attaque/défense pondérées par les adversaires)
    elo_map = elo_ratings or {}
    h_elo_obj = elo_map.get(_norm_team(home))
    a_elo_obj = elo_map.get(_norm_team(away))
    elo_diff_val = None
    if h_elo_obj and a_elo_obj and h_elo_obj.get("matches", 0) >= 2 and a_elo_obj.get("matches", 0) >= 2:
        elo_diff_val = round(float(h_elo_obj["elo"]) - float(a_elo_obj["elo"]), 1)
        elo_mult_h = max(0.90, min(1.10, 1.0 + (elo_diff_val / 1000.0) * 0.25))
        elo_mult_a = max(0.90, min(1.10, 1.0 - (elo_diff_val / 1000.0) * 0.25))
        lam_h *= elo_mult_h
        lam_a *= elo_mult_a

    # Impact des absences offensives (stars/buteurs) ET défensives (gardien/défenseurs)
    h_abs = m.get("home_absents") or []
    a_abs = m.get("away_absents") or []
    home_scorers = m.get("home_scorers") or []
    away_scorers = m.get("away_scorers") or []

    h_abs_mult, h_def_leak, h_star_flags, h_def_flags = _compute_absent_penalty(
        h_abs, home_scorers, m.get("home_lineup") or [],
        m.get("home_goalkeepers"), m.get("home_defenders"),
    )
    a_abs_mult, a_def_leak, a_star_flags, a_def_flags = _compute_absent_penalty(
        a_abs, away_scorers, m.get("away_lineup") or [],
        m.get("away_goalkeepers"), m.get("away_defenders"),
    )

    if a_star_flags:
        lam_h *= 1.03
    if h_star_flags:
        lam_a *= 1.03

    lam_h *= h_abs_mult * a_def_leak
    lam_a *= a_abs_mult * h_def_leak

    # Fatigue & jours de repos (calendrier)
    h_rest = m.get("home_rest_days")
    a_rest = m.get("away_rest_days")
    fatigue_notes: List[str] = []
    if h_rest is not None and float(h_rest) <= 3.2:
        penalty_f = 0.94 if (a_rest is not None and float(a_rest) >= 6.0) else 0.97
        lam_h *= penalty_f
        lam_a *= 1.03
        fatigue_notes.append(f"{home} en enchaînement court ({h_rest}j de repos)")
    if a_rest is not None and float(a_rest) <= 3.2:
        penalty_f = 0.94 if (h_rest is not None and float(h_rest) >= 6.0) else 0.97
        lam_a *= penalty_f
        lam_h *= 1.03
        fatigue_notes.append(f"{away} en enchaînement court ({a_rest}j de repos)")

    # Effet "Match d'après" (Look-Ahead Spot : match européen ou enchaînement proche à venir)
    h_la = m.get("home_lookahead") if isinstance(m.get("home_lookahead"), dict) else None
    a_la = m.get("away_lookahead") if isinstance(m.get("away_lookahead"), dict) else None
    lookahead_notes: List[str] = []
    if h_la:
        la_pen = 0.93 if h_la.get("severity") == "high" else 0.97
        lam_h *= la_pen
        lookahead_notes.append(f"{home} joue {h_la.get('league', 'un match')} dans {h_la.get('days')}j (rotation possible)")
    if a_la:
        la_pen = 0.93 if a_la.get("severity") == "high" else 0.97
        lam_a *= la_pen
        lookahead_notes.append(f"{away} joue {a_la.get('league', 'un match')} dans {a_la.get('days')}j (rotation possible)")

    # Spécificité Stade : Altitude extrême ou Pelouse synthétique
    venue_search_txt = f"{m.get('venue', '')} {m.get('city', '')} {home}".lower()
    venue_special_label = ""
    for v_key, v_cfg in SPECIAL_VENUES.items():
        if v_key in venue_search_txt:
            lam_h *= float(v_cfg["home_mult"])
            lam_a *= float(v_cfg["away_mult"])
            venue_special_label = str(v_cfg["label"])
            break

    # Enjeu du match (motivation classement)
    h_mot_mult, h_mot_label = _compute_motivation_multiplier(h_st, is_cup)
    a_mot_mult, a_mot_label = _compute_motivation_multiplier(a_st, is_cup)
    lam_h *= h_mot_mult
    lam_a *= a_mot_mult

    # Profil de l'arbitre (strict/haché vs fluide/ouvert)
    referee_name = str(m.get("referee") or "").strip()
    referee_profile_info = None
    if referee_name:
        ref_low = referee_name.lower()
        for rk, rcfg in REFEREE_PROFILES.items():
            if rk in ref_low or ref_low in rk:
                r_mult = float(rcfg["goals_mult"])
                lam_h *= r_mult
                lam_a *= r_mult
                referee_profile_info = {"name": referee_name, "style": rcfg["style"], "label": rcfg["label"]}
                break
        if not referee_profile_info:
            referee_profile_info = {"name": referee_name, "style": "neutral", "label": "Profil arbitre standard"}

    # Effet "Nouvel entraîneur" (New Manager Bounce : choc psychologique & discipline défensive)
    press_and_tact_low = f"{m.get('press_tension_summary', '')} {m.get('gemini_tactical_note', '')}".lower()
    nm_keywords = ("nouvel entraîneur", "nouvel entraineur", "nouveau coach", "intérimaire", "interim", "new manager", "nommé sur le banc")
    h_new_mgr = bool(m.get("home_new_manager")) or (home.lower() in press_and_tact_low and any(k in press_and_tact_low for k in nm_keywords))
    a_new_mgr = bool(m.get("away_new_manager")) or (away.lower() in press_and_tact_low and any(k in press_and_tact_low for k in nm_keywords))
    new_mgr_notes: List[str] = []
    if h_new_mgr:
        lam_a *= 0.92
        lam_h *= 1.03
        new_mgr_notes.append(f"{home} (effet nouvel entraîneur : discipline défensive accrue)")
    if a_new_mgr:
        lam_h *= 0.92
        lam_a *= 1.03
        new_mgr_notes.append(f"{away} (effet nouvel entraîneur : discipline défensive accrue)")

    # Clash de styles (Double bloc bas vs Duel ouvert + Coups de pied arrêtés)
    style_clash_label = ""
    rho_style_adj = 0.0
    h_gf_v = float(gf_h) if gf_h is not None else 1.35
    h_ga_v = float(ga_h) if ga_h is not None else 1.25
    a_gf_v = float(gf_a) if gf_a is not None else 1.25
    a_ga_v = float(ga_a) if ga_a is not None else 1.35

    if h_gf_v <= 1.15 and h_ga_v <= 1.10 and a_gf_v <= 1.15 and a_ga_v <= 1.15:
        lam_h *= 0.94
        lam_a *= 0.94
        rho_style_adj = -0.04
        style_clash_label = "Double bloc bas (match fermé, forte probabilité de petits scores)"
    elif h_gf_v >= 1.65 and h_ga_v >= 1.30 and a_gf_v >= 1.50 and a_ga_v >= 1.35:
        lam_h *= 1.04
        lam_a *= 1.04
        rho_style_adj = 0.02
        style_clash_label = "Duel ouvert / transitions rapides (favorable buts & BTTS)"

    sp_keywords = ("coup de pied arrêté", "coups de pied arrêtés", "corner", "jeu aérien", "set piece", "set-piece")
    if any(k in press_and_tact_low for k in sp_keywords):
        if h_gf_v >= a_gf_v:
            lam_h *= 1.03
        else:
            lam_a *= 1.03
        style_clash_label = (style_clash_label + " • " if style_clash_label else "") + "Facteur coups de pied arrêtés / jeu aérien détecté"

    # Régression à la moyenne (Sur/Sous-performance xG récente pour éviter les faux favoris)
    h_xg_ov = m.get("home_xg_overperf")
    a_xg_ov = m.get("away_xg_overperf")
    regression_notes: List[str] = []
    if h_xg_ov is not None:
        if float(h_xg_ov) >= 2.2:
            lam_h *= 0.95
            regression_notes.append(f"{home} en sur-régime xG (+{h_xg_ov} buts vs xG -> régression attendue)")
        elif float(h_xg_ov) <= -2.2:
            lam_h *= 1.04
            regression_notes.append(f"{home} en sous-régime xG ({h_xg_ov} buts vs xG -> rebond attendu)")
    elif h_form >= 0.10 and h_gf_v < 1.25:
        lam_h *= 0.96
        regression_notes.append(f"{home} sur-performe ses stats offensives (régression prudente)")

    if a_xg_ov is not None:
        if float(a_xg_ov) >= 2.2:
            lam_a *= 0.95
            regression_notes.append(f"{away} en sur-régime xG (+{a_xg_ov} buts vs xG -> régression attendue)")
        elif float(a_xg_ov) <= -2.2:
            lam_a *= 1.04
            regression_notes.append(f"{away} en sous-régime xG ({a_xg_ov} buts vs xG -> rebond attendu)")
    elif a_form >= 0.10 and a_gf_v < 1.15:
        lam_a *= 0.96
        regression_notes.append(f"{away} sur-performe ses stats offensives (régression prudente)")

    # Suivi cote d'ouverture (Opening Odds) & détection de chute de cote (Steam >= 8%)
    opening_odds = m.get("opening_odds") if isinstance(m.get("opening_odds"), dict) else None
    if not opening_odds and has_real_odds:
        opening_odds = {
            "home": round(float(real_odds["home"]), 2),
            "draw": round(float(real_odds.get("draw") or 3.50), 2),
            "away": round(float(real_odds["away"]), 2),
        }
    opening_sharp_odds = m.get("opening_sharp_odds") if isinstance(m.get("opening_sharp_odds"), dict) else None
    if not opening_sharp_odds and has_sharp_odds:
        opening_sharp_odds = {
            "home": round(float(sharp_odds["home"]), 3),
            "draw": round(float(sharp_odds.get("draw") or 3.50), 3),
            "away": round(float(sharp_odds["away"]), 3),
        }

    steam_side = None
    steam_drop_pct = 0.0
    steam_source = None
    # Priorité au Steam Sharp (Pinnacle/Betfair >= 5% : argent professionnel en avance sur les bookmakers FR)
    if has_sharp_odds and opening_sharp_odds and opening_sharp_odds.get("home") and opening_sharp_odds.get("away"):
        sh_op_h = float(opening_sharp_odds["home"])
        sh_op_a = float(opening_sharp_odds["away"])
        sh_cur_h = float(sharp_odds["home"])
        sh_cur_a = float(sharp_odds["away"])
        sh_drop_h = ((sh_op_h - sh_cur_h) / sh_op_h) * 100.0 if sh_op_h > 1.01 else 0.0
        sh_drop_a = ((sh_op_a - sh_cur_a) / sh_op_a) * 100.0 if sh_op_a > 1.01 else 0.0
        if sh_drop_h >= 5.0 and sh_drop_h >= sh_drop_a:
            steam_side = "home"
            steam_drop_pct = round(sh_drop_h, 1)
            steam_source = "Pinnacle/Sharp"
            lam_h *= 1.04
        elif sh_drop_a >= 5.0 and sh_drop_a > sh_drop_h:
            steam_side = "away"
            steam_drop_pct = round(sh_drop_a, 1)
            steam_source = "Pinnacle/Sharp"
            lam_a *= 1.04

    if not steam_side and has_real_odds and opening_odds and opening_odds.get("home") and opening_odds.get("away"):
        op_h = float(opening_odds["home"])
        op_a = float(opening_odds["away"])
        cur_h = float(real_odds["home"])
        cur_a = float(real_odds["away"])
        drop_h = ((op_h - cur_h) / op_h) * 100.0 if op_h > 1.01 else 0.0
        drop_a = ((op_a - cur_a) / op_a) * 100.0 if op_a > 1.01 else 0.0
        if drop_h >= 8.0 and drop_h >= drop_a:
            steam_side = "home"
            steam_drop_pct = round(drop_h, 1)
            steam_source = "FR"
            lam_h *= 1.03
        elif drop_a >= 8.0 and drop_a > drop_h:
            steam_side = "away"
            steam_drop_pct = round(drop_a, 1)
            steam_source = "FR"
            lam_a *= 1.03

    h_morale = int(m.get("home_morale_delta") or 0)
    a_morale = int(m.get("away_morale_delta") or 0)
    morale_scale = 0.022 if has_real_odds else 0.040
    lam_h *= max(0.82, min(1.18, 1.0 + h_morale * morale_scale))
    lam_a *= max(0.82, min(1.18, 1.0 + a_morale * morale_scale))

    weather_details = m.get("weather_details") or {}
    precip_mm = float(weather_details.get("precip_mm") or 0.0)
    wind_kmh = float(weather_details.get("wind_kmh") or 0.0)
    weather_mult = 1.0
    if precip_mm > 2.5 or wind_kmh > 32.0:
        weather_mult = 0.94
    elif precip_mm > 0.8 or wind_kmh > 25.0:
        weather_mult = 0.97

    travel_km = int(m.get("travel_distance_km") or 0)
    away_travel_mult = 1.0
    if travel_km >= 800:
        away_travel_mult = 0.94
    elif travel_km >= 450:
        away_travel_mult = 0.97

    lam_h = max(0.25, min(3.40, lam_h * weather_mult))
    lam_a = max(0.20, min(3.20, lam_a * weather_mult * away_travel_mult))

    max_g = 10
    eff_rho = max(-0.18, min(-0.04, league_rho + rho_style_adj))
    # Composante de corrélation bivariée (plus forte sur matchs ouverts, plus faible sur doubles blocs bas)
    lam_shared_corr = 0.11 if rho_style_adj > 0 else (0.04 if rho_style_adj < 0 else 0.075)
    joint_mat = _bivariate_poisson_matrix(lam_h, lam_a, lam_shared=lam_shared_corr, rho=eff_rho, max_g=max_g)

    p1 = 0.0
    pn = 0.0
    p2 = 0.0
    for i in range(max_g + 1):
        for j in range(max_g + 1):
            prob_ij = joint_mat[i][j]
            if i > j:
                p1 += prob_ij
            elif i == j:
                pn += prob_ij
            else:
                p2 += prob_ij

    if has_real_odds:
        # Fusion calibrée : 20-30% Modèle Pur + 70-80% Sharp (évite le double comptage)
        if has_sharp_odds:
            w_mod = max(0.20, min(0.30, float(model_weight) * 0.65))
        else:
            w_mod = max(0.28, min(0.42, float(model_weight)))
        w_mkt = 1.0 - w_mod
        p1 = w_mod * p1 + w_mkt * base_p1
        pn = w_mod * pn + w_mkt * base_pn
        p2 = w_mod * p2 + w_mkt * base_p2

    p1, pn, p2 = sharpen_three_way(p1, pn, p2, gamma=float(calibration_gamma or 1.03))

    real_totals = m.get("bookmaker_totals_real") or {}
    market_goals_scale = _calibrate_totals_scale_from_market(lam_h, lam_a, real_totals, max_g=max_g)
    # Calibration pondérée (55% marché / 45% modèle pur) afin de préserver la détection de Value sur les buts
    blended_goals_scale = 0.55 * market_goals_scale + 0.45 * 1.0
    lam_h_goals = lam_h * blended_goals_scale
    lam_a_goals = lam_a * blended_goals_scale
    joint_mat_goals = _bivariate_poisson_matrix(lam_h_goals, lam_a_goals, lam_shared=lam_shared_corr, rho=eff_rho, max_g=max_g)
    pmf_h_goals = [_poisson_pmf(i, lam_h_goals) for i in range(max_g + 1)]
    pmf_a_goals = [_poisson_pmf(j, lam_a_goals) for j in range(max_g + 1)]

    p_btts_model = 0.0
    for i in range(max_g + 1):
        for j in range(max_g + 1):
            if i >= 1 and j >= 1:
                p_btts_model += joint_mat_goals[i][j]
    p_btts_model = max(0.06, min(0.94, p_btts_model))

    real_btts = m.get("bookmaker_btts_real") if isinstance(m.get("bookmaker_btts_real"), dict) else {}
    has_real_btts_pair = bool(real_btts.get("yes") and real_btts.get("no"))
    if has_real_btts_pair:
        p_yes_mkt, p_no_mkt = _devig_power([float(real_btts["yes"]), float(real_btts["no"])])
        p_btts_yes = max(0.06, min(0.94, 0.35 * p_btts_model + 0.65 * p_yes_mkt))
        p_btts_no = 1.0 - p_btts_yes
    elif real_btts.get("yes"):
        p_yes_mkt = max(0.06, min(0.94, 0.925 / float(real_btts["yes"])))
        p_btts_yes = max(0.06, min(0.94, 0.35 * p_btts_model + 0.65 * p_yes_mkt))
        p_btts_no = 1.0 - p_btts_yes
    elif real_btts.get("no"):
        p_no_mkt = max(0.06, min(0.94, 0.925 / float(real_btts["no"])))
        p_btts_no = max(0.06, min(0.94, 0.35 * p_btts_model + 0.65 * p_no_mkt))
        p_btts_yes = 1.0 - p_btts_no
    else:
        p_btts_yes = p_btts_model
        p_btts_no = 1.0 - p_btts_yes

    comb_xg = lam_h_goals + lam_a_goals
    ht_ratio = 0.45 + max(-0.04, min(0.04, (comb_xg - 2.65) * 0.025)) - (0.015 if is_cup else 0.0)
    ht_shares = [x for x in (h_dom.get("ht_goal_share"), a_dom.get("ht_goal_share")) if x is not None]
    if ht_shares:
        avg_ht_share = sum(float(x) for x in ht_shares) / len(ht_shares)
        ht_ratio = 0.60 * ht_ratio + 0.40 * avg_ht_share
    ht_ratio = max(0.38, min(0.52, ht_ratio))
    lam_h_ht = max(0.10, lam_h_goals * ht_ratio)
    lam_a_ht = max(0.08, lam_a_goals * ht_ratio)
    pmf_h_ht = [_poisson_pmf(i, lam_h_ht) for i in range(6)]
    pmf_a_ht = [_poisson_pmf(j, lam_a_ht) for j in range(6)]

    ht_p1 = 0.0
    ht_pn = 0.0
    ht_p2 = 0.0
    ht_over_05 = 0.0
    ht_over_15 = 0.0

    for i in range(6):
        for j in range(6):
            pr = pmf_h_ht[i] * pmf_a_ht[j]
            if i > j:
                ht_p1 += pr
            elif i == j:
                ht_pn += pr
            else:
                ht_p2 += pr
            if (i + j) > 0.5:
                ht_over_05 += pr
            if (i + j) > 1.5:
                ht_over_15 += pr

    ht_p1, ht_pn, ht_p2 = sharpen_three_way(ht_p1, ht_pn, ht_p2, gamma=1.16)
    ht_over_05 = max(0.08, min(0.95, ht_over_05))
    ht_over_15 = max(0.03, min(0.85, ht_over_15))

    if ht_p1 >= ht_p2 and ht_p1 >= ht_pn:
        ht_pick, ht_best_prob = f"MT : {home}", ht_p1
    elif ht_p2 > ht_p1 and ht_p2 >= ht_pn:
        ht_pick, ht_best_prob = f"MT : {away}", ht_p2
    else:
        ht_pick, ht_best_prob = "MT : Nul", ht_pn

    if has_real_odds:
        oh = round(float(real_odds["home"]), 2)
        od = round(float(real_odds.get("draw") or 3.50), 2)
        oa = round(float(real_odds["away"]), 2)
    else:
        oh = round(max(1.15, min(8.50, 0.94 / max(0.08, p1))), 2)
        od = round(max(2.50, min(7.00, 0.94 / max(0.08, pn))), 2)
        oa = round(max(1.15, min(9.50, 0.94 / max(0.08, p2))), 2)

    if p1 >= p2 and p1 >= pn:
        pick_1n2, odd_1n2, prob_1n2, side_1n2 = f"Victoire {home}", oh, p1, "home"
    elif p2 > p1 and p2 >= pn:
        pick_1n2, odd_1n2, prob_1n2, side_1n2 = f"Victoire {away}", oa, p2, "away"
    else:
        pick_1n2, odd_1n2, prob_1n2, side_1n2 = "Match Nul", od, pn, "draw"

    dc_1x_prob = round(min(95.5, (p1 + pn) * 100), 1)
    dc_x2_prob = round(min(95.5, (pn + p2) * 100), 1)
    dc_12_prob = round(min(95.5, (p1 + p2) * 100), 1)

    goals_lines_payload: Dict[str, Dict] = {}
    if real_totals:
        sorted_real_pts = sorted(
            [k for k in real_totals.keys() if str(k) in ALLOWED_GOAL_LINES],
            key=lambda x: float(x),
        )
        for pt_str in sorted_real_pts:
            real_line = real_totals.get(pt_str) or {}
            pt_val = float(pt_str)
            p_ov_est = 0.0
            for i in range(max_g + 1):
                for j in range(max_g + 1):
                    if (i + j) > pt_val:
                        p_ov_est += pmf_h_goals[i] * pmf_a_goals[j]

            line_entry: Dict = {}
            if real_line.get("over") and real_line.get("under"):
                ov_odd = round(float(real_line["over"]), 2)
                un_odd = round(float(real_line["under"]), 2)
                p_ov_pw, p_un_pw = _devig_power([ov_odd, un_odd])
                # Fusion Modèle Poisson bivarié (45%) + Marché dé-marginé (55%) pour préserver la détection de Value
                p_ov_blend = max(0.02, min(0.98, 0.45 * p_ov_est + 0.55 * p_ov_pw))
                p_un_blend = max(0.02, min(0.98, 1.0 - p_ov_blend))
                line_entry["over"] = ov_odd
                line_entry["over_prob"] = round(p_ov_blend * 100, 1)
                line_entry["under"] = un_odd
                line_entry["under_prob"] = round(p_un_blend * 100, 1)
            else:
                if real_line.get("over"):
                    ov_odd = round(float(real_line["over"]), 2)
                    pov_clamped = max(0.02, min(0.99, round(0.945 / ov_odd, 3)))
                    line_entry["over"] = ov_odd
                    line_entry["over_prob"] = round(pov_clamped * 100, 1)
                else:
                    line_entry["over_prob"] = round(max(0.02, min(0.99, p_ov_est)) * 100, 1)

                if real_line.get("under"):
                    un_odd = round(float(real_line["under"]), 2)
                    pun_clamped = max(0.02, min(0.99, round(0.945 / un_odd, 3)))
                    line_entry["under"] = un_odd
                    line_entry["under_prob"] = round(pun_clamped * 100, 1)
                else:
                    line_entry["under_prob"] = round(max(0.01, 1.0 - p_ov_est) * 100, 1)

            goals_lines_payload[pt_str] = line_entry
    elif not has_real_odds:
        p_over_all = {line: 0.0 for line in (0.5, 1.5, 2.5, 3.5, 4.5)}
        for i in range(max_g + 1):
            for j in range(max_g + 1):
                pr_g = pmf_h_goals[i] * pmf_a_goals[j]
                tot_g = i + j
                for line in p_over_all:
                    if tot_g > line:
                        p_over_all[line] += pr_g
        for line, p_ov in p_over_all.items():
            pov_clamped = max(0.03, min(0.985, p_ov))
            pun_clamped = max(0.015, 1.0 - pov_clamped)
            goals_lines_payload[str(line)] = {
                "over_prob": round(pov_clamped * 100, 1),
                "under_prob": round(pun_clamped * 100, 1),
                "over": round(max(1.01, 0.945 / pov_clamped), 2),
                "under": round(max(1.03, 0.945 / pun_clamped), 2),
            }

    btts_odd_yes = round(float(real_btts["yes"]), 2) if real_btts.get("yes") else round(max(1.10, 0.925 / p_btts_yes), 2)
    btts_odd_no = round(float(real_btts["no"]), 2) if real_btts.get("no") else round(max(1.10, 0.925 / p_btts_no), 2)

    real_dc = m.get("bookmaker_dc_real") if isinstance(m.get("bookmaker_dc_real"), dict) else {}
    dc_best_prob = max(dc_1x_prob, dc_x2_prob)
    dc_best_key = "1X" if dc_1x_prob >= dc_x2_prob else "X2"
    dc_best_sel = f"Double Chance {home} ou Nul (1X)" if dc_best_key == "1X" else f"Double Chance Nul ou {away} (X2)"
    dc_is_estimated = not bool(real_dc.get(dc_best_key))
    dc_best_odd = round(float(real_dc[dc_best_key]), 2) if real_dc.get(dc_best_key) else round(max(1.05, 0.91 / max(0.10, dc_best_prob / 100.0)), 2)

    min_odd_floor = 1.35
    goals_candidate: Optional[Dict] = None
    if goals_lines_payload:
        eligible_goal_opts = []
        fallback_goal_opts = []
        for pt_str, entry in goals_lines_payload.items():
            if entry.get("over"):
                opt_ov = {
                    "selection": f"Plus de {pt_str} buts",
                    "probability_pct": float(entry.get("over_prob", 50.0)),
                    "odd": float(entry["over"]),
                    "is_estimated_odd": not bool(real_totals),
                }
                opt_ov["ev"] = (opt_ov["probability_pct"] / 100.0) * opt_ov["odd"] - 1.0
                fallback_goal_opts.append(opt_ov)
                if opt_ov["odd"] >= min_odd_floor:
                    eligible_goal_opts.append(opt_ov)
            if entry.get("under"):
                opt_un = {
                    "selection": f"Moins de {pt_str} buts",
                    "probability_pct": float(entry.get("under_prob", 50.0)),
                    "odd": float(entry["under"]),
                    "is_estimated_odd": not bool(real_totals),
                }
                opt_un["ev"] = (opt_un["probability_pct"] / 100.0) * opt_un["odd"] - 1.0
                fallback_goal_opts.append(opt_un)
                if opt_un["odd"] >= min_odd_floor:
                    eligible_goal_opts.append(opt_un)

        pool_goals = eligible_goal_opts if eligible_goal_opts else fallback_goal_opts
        if pool_goals:
            # Privilégie le meilleur compromis EV + probabilité dans la zone rentable
            best_goal_opt = max(pool_goals, key=lambda x: (x["ev"] * 100.0) * 1.3 + x["probability_pct"] * 0.65)
            # Évite de sur-sélectionner l'Over 2.5 sans avantage statistique net
            if "plus de 2.5" in best_goal_opt["selection"].lower() and best_goal_opt["ev"] < 0.04:
                alt_pool = [g for g in pool_goals if "plus de 2.5" not in g["selection"].lower()]
                if alt_pool:
                    best_goal_opt = max(alt_pool, key=lambda x: (x["ev"] * 100.0) * 1.3 + x["probability_pct"] * 0.65)
            goals_candidate = {
                "market": "Nombre de buts (FT)",
                "selection": best_goal_opt["selection"],
                "probability_pct": best_goal_opt["probability_pct"],
                "odd": best_goal_opt["odd"],
                "is_estimated_odd": best_goal_opt["is_estimated_odd"],
                "context_bias": (2.0 if is_low_scoring_tie else 0.5),
            }

    btts_best_prob = round(max(p_btts_yes, p_btts_no) * 100, 1)
    btts_best_sel = "Les 2 équipes marquent : Oui" if p_btts_yes >= p_btts_no else "Les 2 équipes marquent : Non"
    btts_best_odd = btts_odd_yes if p_btts_yes >= p_btts_no else btts_odd_no
    btts_is_estimated = not bool((p_btts_yes >= p_btts_no and real_btts.get("yes")) or (p_btts_no > p_btts_yes and real_btts.get("no")))

    ht_best_pct = round(ht_best_prob * 100, 1)
    ht_best_odd = round(max(1.25, 0.90 / max(0.12, ht_best_prob)), 2)

    sorted_1n2 = sorted([p1, pn, p2], reverse=True)
    is_tight_match = (sorted_1n2[0] - sorted_1n2[1]) < 0.11

    has_elo_pair = bool(elo_diff_val is not None)
    data_completeness_factor = 1.0 if (m.get("lineups_confirmed") and has_elo_pair) else (0.85 if (m.get("lineups_confirmed") or has_elo_pair) else 0.72)

    def _value_evaluation(prob_pct: float, odd_val: float, is_estimated: bool = False) -> Tuple[float, float, float]:
        if not has_real_odds or is_estimated or odd_val <= 1.05:
            return 0.0, 0.0, 0.0
        implied_pct = (1.0 / odd_val) * 100.0
        edge = round(prob_pct - implied_pct, 1)
        ev_pct = round(((prob_pct / 100.0) * odd_val - 1.0) * 100.0, 2)
        if ev_pct < 1.0:
            return edge, ev_pct, 0.0
        odd_sweet_spot = 1.5 if (1.45 <= odd_val <= 2.35) else 0.0
        raw_b = min(8.0, ev_pct * 0.75) + odd_sweet_spot
        return edge, ev_pct, round(raw_b * data_completeness_factor, 1)

    raw_candidates = [
        {
            "market": "Issue du match (1N2)",
            "selection": pick_1n2,
            "probability_pct": round(prob_1n2 * 100, 1),
            "odd": odd_1n2,
            "is_estimated_odd": not has_real_odds,
            "context_bias": (3.0 if (prob_1n2 >= 0.65 and not is_tight_match) else (-3.5 if is_tight_match else 0.0)),
        },
        {
            "market": "Double Chance",
            "selection": dc_best_sel,
            "probability_pct": dc_best_prob,
            "odd": dc_best_odd,
            "is_estimated_odd": dc_is_estimated,
            "context_bias": (1.0 if is_tight_match else 0.0),
        },
    ]
    if goals_candidate:
        if is_tight_match:
            goals_candidate["context_bias"] += 1.5
        raw_candidates.append(goals_candidate)

    raw_candidates.extend([
        {
            "market": "Les 2 équipes marquent (BTTS)",
            "selection": btts_best_sel,
            "probability_pct": btts_best_prob,
            "odd": btts_best_odd,
            "is_estimated_odd": btts_is_estimated,
            "context_bias": (1.0 if is_tight_match else 0.0),
        },
        {
            "market": "Résultat Mi-Temps (HT)",
            "selection": ht_pick,
            "probability_pct": ht_best_pct,
            "odd": ht_best_odd,
            "is_estimated_odd": True,
            "context_bias": 0.0,
        },
    ])

    all_prono_candidates = []
    for c in raw_candidates:
        odd_f = float(c.get("odd") or 0.0)
        is_est = bool(c.get("is_estimated_odd"))
        edge_pct, ev_pct, v_bon = _value_evaluation(c["probability_pct"], odd_f, is_est)
        active_biases = market_biases or MARKET_BIAS_OVERRIDES
        m_bias = float(active_biases.get(c["market"], 0.0))
        # Bonus zone de cotes rentables (@1.45 - @2.35), malus sur cotes trop basses (<1.38)
        if 1.45 <= odd_f <= 2.35:
            odd_zone_adj = 4.0
        elif 1.38 <= odd_f < 1.45:
            odd_zone_adj = 1.0
        elif odd_f < 1.38:
            odd_zone_adj = -4.5
        else:
            odd_zone_adj = -2.0
        ev_score = max(-6.0, min(14.0, ev_pct * 1.4)) if not is_est else -3.0
        prob_floor_pen = -5.0 if c["probability_pct"] < 50.0 else 0.0
        trust_score = round(
            (c["probability_pct"] * 0.65) + ev_score + c["context_bias"] + m_bias + v_bon + odd_zone_adj + prob_floor_pen,
            1,
        )
        bet_profile = "Value" if (ev_pct >= 2.0 and odd_f >= 1.70) else "Sécurité"
        all_prono_candidates.append({
            **c,
            "edge_pct": edge_pct,
            "ev_pct": ev_pct,
            "value_bonus": v_bon,
            "trust_score": trust_score,
            "bet_profile": bet_profile,
        })
    eligible_main = [c for c in all_prono_candidates if float(c.get("odd") or 0.0) >= min_odd_floor]
    pool_main = eligible_main if eligible_main else all_prono_candidates

    best_prono = max(pool_main, key=lambda x: x["trust_score"])
    pick = best_prono["selection"]
    odd = best_prono["odd"]
    best_raw_prob_pct = best_prono["probability_pct"]
    best_edge_pct = best_prono["edge_pct"]
    best_ev_pct = best_prono["ev_pct"]
    best_is_estimated = bool(best_prono.get("is_estimated_odd"))
    kelly_stake_units = _compute_fractional_kelly_units(best_raw_prob_pct, odd, fraction=0.25)

    signal_bonus = 0.0
    if has_real_odds:
        signal_bonus += 1.5
        if best_edge_pct >= 6.0:
            signal_bonus += 2.0
        elif best_edge_pct >= 3.0:
            signal_bonus += 1.0
    else:
        signal_bonus -= 4.5

    if (h_star_flags and side_1n2 == "away") or (a_star_flags and side_1n2 == "home"):
        signal_bonus += 2.5
    if (h_def_flags and side_1n2 == "away") or (a_def_flags and side_1n2 == "home"):
        signal_bonus += 2.0
    if steam_side and steam_side == side_1n2:
        signal_bonus += 2.0
    if m.get("lineups_confirmed"):
        signal_bonus += 1.5
    if (h_morale <= -1 and side_1n2 == "away") or (a_morale <= -1 and side_1n2 == "home"):
        signal_bonus += 2.0
    if is_tight_match:
        signal_bonus -= 3.5
    if is_cup:
        signal_bonus -= 5.0

    # Indice de dispersion entre bookmakers FR (consensus fort vs incertitude marché)
    dispersion_pct = float(m.get("bookmaker_dispersion_pct") or 0.0)
    bookmaker_count = int(m.get("bookmaker_count") or 0)
    if has_real_odds and bookmaker_count >= 2:
        if dispersion_pct <= 3.0:
            signal_bonus += 1.5
        elif dispersion_pct >= 10.0:
            signal_bonus -= 4.0
        elif dispersion_pct >= 7.0:
            signal_bonus -= 2.0

    signal_bonus = max(-12.0, min(8.0, signal_bonus))
    confidence_score = int(max(42, min(92, round(best_raw_prob_pct + signal_bonus))))

    if is_cup and confidence_score > 74:
        confidence_score = 74
    if not has_real_odds and confidence_score > 72:
        confidence_score = 72
    if not m.get("lineups_confirmed") and not has_elo_pair and confidence_score > 76:
        confidence_score = 76

    # Détection "Match Piège / No-Bet" (forte entropie, désaccord bookmakers, ou écart extrême modèle/marché)
    trap_reasons: List[str] = []
    if is_tight_match and best_raw_prob_pct < 62.0:
        trap_reasons.append("Issue très indécise (forte entropie)")
    if dispersion_pct >= 9.0:
        trap_reasons.append(f"Fort désaccord entre bookmakers FR ({dispersion_pct}%)")
    if has_real_odds and abs(best_edge_pct) >= 16.0:
        trap_reasons.append(f"Écart extrême modèle/marché ({best_edge_pct:+.1f}%)")
    if is_cup and not m.get("lineups_confirmed") and confidence_score < 64:
        trap_reasons.append("Coupe nationale sans compositions confirmées")
    is_no_bet_trap = len(trap_reasons) >= 2 or (confidence_score < 52)
    if is_no_bet_trap and confidence_score > 56:
        confidence_score = 56

    match_stars = stars_from_confidence(confidence_score)

    if is_no_bet_trap:
        conf_grade = "C"
    elif confidence_score >= 70 and not is_cup and has_real_odds:
        conf_grade = "A+"
    elif confidence_score >= 58:
        conf_grade = "A"
    else:
        conf_grade = "B"

    candidate_bets_for_top3 = [
        {
            "market": c["market"],
            "selection": c["selection"],
            "probability_pct": c["probability_pct"],
            "odd": c["odd"],
            "edge_pct": c["edge_pct"],
            "confidence_score": int(max(42, min(95, round(c["probability_pct"])))),
            "stars": stars_from_confidence(c["probability_pct"]),
        }
        for c in all_prono_candidates
    ]

    seen_sels = set()
    unique_bets = []
    for cb in sorted(candidate_bets_for_top3, key=lambda x: x["probability_pct"], reverse=True):
        key_s = cb["selection"].lower()
        if key_s not in seen_sels:
            seen_sels.add(key_s)
            unique_bets.append(cb)
    top_3_safe_bets = unique_bets[:3]

    h_div = f" [{h_st['division']}]" if h_st.get("division") else ""
    a_div = f" [{a_st['division']}]" if a_st.get("division") else ""
    h_rank_txt = f"{h_rank}e{h_div} ({h_st.get('points', '--')} pts)" if h_st.get("rank") else ("coupe nationale" if is_cup else "classement intermédiaire")
    a_rank_txt = f"{a_rank}e{a_div} ({a_st.get('points', '--')} pts)" if a_st.get("rank") else ("coupe nationale" if is_cup else "classement intermédiaire")
    weather_txt = weather_details.get("summary") or "Conditions standards prévues au coup d’envoi."
    travel_txt = f" Déplacement visiteur estimé à ~{travel_km} km." if travel_km >= 150 else ""
    cup_note = " Compétition à élimination directe (rotations et scénario ouvert possibles)." if is_cup else ""
    tempo_note = " Rythme bas/fermé anticipé." if is_low_scoring_tie else (" Rencontre équilibrée." if is_tight_match else "")
    if has_real_odds:
        edge_sign = "+" if best_edge_pct >= 0 else ""
        sharp_tag = " + benchmark Sharp Pinnacle/Betfair" if has_sharp_odds else ""
        odds_mode_note = f" Cotes réelles FR intégrées{sharp_tag} (value estimée : {edge_sign}{best_edge_pct}%)."
    else:
        odds_mode_note = " Cotes estimées (sans flux bookmaker FR)."
    press_txt = str(m.get("press_tension_summary") or "").strip()
    press_note = f" Actualité / vestiaire : {press_txt}" if press_txt and press_txt.lower() != "ras" else ""
    stars_note = ""
    all_key_abs = h_star_flags + a_star_flags + h_def_flags + a_def_flags
    if all_key_abs:
        stars_note = f" Absences majeures détectées : {', '.join(all_key_abs)}."
    if fatigue_notes:
        stars_note += f" Fatigue calendrier : {' ; '.join(fatigue_notes)}."
    if lookahead_notes:
        stars_note += f" Match à venir (Look-Ahead) : {' ; '.join(lookahead_notes)}."
    if venue_special_label:
        stars_note += f" Facteur stade : {venue_special_label}."
    if referee_profile_info and referee_profile_info.get("style") != "neutral":
        stars_note += f" Arbitre ({referee_profile_info['name']}) : {referee_profile_info['label']}."
    if new_mgr_notes:
        stars_note += f" Banc : {' ; '.join(new_mgr_notes)}."
    if style_clash_label:
        stars_note += f" Profil tactique : {style_clash_label}."
    if regression_notes:
        stars_note += f" Régression xG : {' ; '.join(regression_notes)}."
    if steam_side:
        steam_team = home if steam_side == "home" else away
        stars_note += f" Chute de cote détectée sur {steam_team} (-{steam_drop_pct}%)."
    if h2h_note:
        stars_note += h2h_note
    if is_no_bet_trap:
        stars_note += f" ⚠️ Match à risque élevé (No-Bet conseillé) : {' ; '.join(trap_reasons) or 'confiance faible'}."
    gemini_note = f" {m['gemini_tactical_note']}" if m.get("gemini_tactical_note") else ""
    lineup_note = f" {m['gemini_lineup_note']}" if m.get("gemini_lineup_note") else ""

    first_gl_key = next(iter(goals_lines_payload.keys()), None)
    first_gl_entry = goals_lines_payload.get(first_gl_key) if first_gl_key else None
    goals_summary_txt = (
        f"Buts FT (ligne {first_gl_key}) : Over à {first_gl_entry.get('over_prob', '--')}% (@{first_gl_entry.get('over', '--')}) et BTTS Oui à {round(p_btts_yes*100, 1)}%."
        if (first_gl_entry and first_gl_entry.get("over"))
        else f"BTTS Oui estimé à {round(p_btts_yes*100, 1)}%."
    )

    detailed_reasoning = (
        f"En {m['league']}, {home} ({h_rank_txt}) reçoit {away} ({a_rank_txt}) au {m['venue']}. "
        f"L'espérance de buts ajustée est de {lam_h_goals:.2f} pour {home} et {lam_a_goals:.2f} pour {away}, "
        f"soit {round(p1*100, 1)}% (1), {round(pn*100, 1)}% (N) et {round(p2*100, 1)}% (2). "
        f"Pronostic principal sélectionné (meilleur taux de confiance : {best_raw_prob_pct}%) : {pick} (@{odd}, confiance {match_stars}/5 étoiles [{confidence_score}/100], note {conf_grade}).{odds_mode_note}{tempo_note}{stars_note}{press_note}"
    )
    tactical_txt = (
        f"Mi-temps (HT, ratio {ht_ratio:.2f}) : {ht_pick} ({round(ht_best_prob*100, 1)}%), +0.5 but MT à {round(ht_over_05*100, 1)}%. "
        f"{goals_summary_txt} "
        f"{weather_txt}{travel_txt}{cup_note}{gemini_note}{lineup_note}"
    )

    secondary_mkts: Dict = {
        "double_chance": {
            "1X": {"prob": dc_1x_prob, "odd": round(float(real_dc["1X"]), 2) if real_dc.get("1X") else round(max(1.05, 0.91 / max(0.10, dc_1x_prob / 100.0)), 2)},
            "12": {"prob": dc_12_prob, "odd": round(float(real_dc["12"]), 2) if real_dc.get("12") else round(max(1.05, 0.91 / max(0.10, dc_12_prob / 100.0)), 2)},
            "X2": {"prob": dc_x2_prob, "odd": round(float(real_dc["X2"]), 2) if real_dc.get("X2") else round(max(1.05, 0.91 / max(0.10, dc_x2_prob / 100.0)), 2)},
        },
        "goals_lines": goals_lines_payload,
        "btts": {
            "yes": {"prob": round(p_btts_yes * 100, 1), "odd": btts_odd_yes},
            "no": {"prob": round(p_btts_no * 100, 1), "odd": btts_odd_no},
        },
    }
    if "2.5" in goals_lines_payload:
        secondary_mkts["goals_25"] = {
            "over": {"prob": goals_lines_payload["2.5"].get("over_prob", 50.0), "odd": goals_lines_payload["2.5"].get("over")},
            "under": {"prob": goals_lines_payload["2.5"].get("under_prob", 50.0), "odd": goals_lines_payload["2.5"].get("under")},
        }

    out = {
        "engine_v4": True,
        "stage_info": m.get("stage_info") or "",
        "prematch_locked": False,
        "prediction_frozen": False,
        "league": m["league"],
        "home_team": home,
        "away_team": away,
        "kickoff": m["kickoff"],
        "venue": m["venue"],
        "status_short": m["status_short"],
        "elapsed": m.get("elapsed", 0),
        "goals_home": m.get("goals_home", 0),
        "goals_away": m.get("goals_away", 0),
        "expected_goals": {
            "home": round(lam_h_goals, 2),
            "away": round(lam_a_goals, 2),
            "total": round(lam_h_goals + lam_a_goals, 2),
        },
        "half_time": {
            "ratio": round(ht_ratio, 3),
            "expected_goals": {"home": round(lam_h_ht, 2), "away": round(lam_a_ht, 2)},
            "probabilities": {
                "1": f"{round(ht_p1*100, 1)}%",
                "N": f"{round(ht_pn*100, 1)}%",
                "2": f"{round(ht_p2*100, 1)}%",
            },
            "over_05_prob": round(ht_over_05 * 100, 1),
            "over_15_prob": round(ht_over_15 * 100, 1),
            "recommended_ht_pick": ht_pick,
        },
        "final_probabilities": {
            "1": f"{round(p1*100, 1)}%",
            "N": f"{round(pn*100, 1)}%",
            "2": f"{round(p2*100, 1)}%",
        },
        "confidence_score": confidence_score,
        "stars": match_stars,
        "confidence_grade": conf_grade,
        "value_edge_pct": best_edge_pct,
        "expected_value_pct": best_ev_pct,
        "is_estimated_odd": best_is_estimated,
        "official_selection_eligible": bool(
            conf_grade in ("A+", "A")
            and not is_no_bet_trap
            and has_real_odds
            and not best_is_estimated
            and 1.45 <= float(odd or 0.0) <= 2.35
            and best_ev_pct >= -1.0
            and best_raw_prob_pct >= 50.0
            and bool(m.get("lineups_confirmed"))
            and not (is_cup and not m.get("lineups_confirmed"))
        ),
        "is_official_selection": bool(m.get("is_official_selection")),
        "official_selection_rank": m.get("official_selection_rank"),
        "top_3_safe_bets": top_3_safe_bets,
        "detailed_breakdown": {
            "main_analysis": detailed_reasoning,
            "tactical_and_ht": tactical_txt,
            "key_absents_impact": h_star_flags + a_star_flags,
            "press_and_morale": {
                "home_delta": h_morale,
                "away_delta": a_morale,
                "summary": press_txt or "Aucune tension majeure signalée dans la presse récente.",
            },
        },
        "bookmaker_odds": {"home": oh, "draw": od, "away": oa},
        "opening_odds": opening_odds or {"home": oh, "draw": od, "away": oa},
        "opening_sharp_odds": opening_sharp_odds,
        "steam_signal": {"side": steam_side, "drop_pct": steam_drop_pct, "source": steam_source} if steam_side else None,
        "recommended_stake_units": kelly_stake_units,
        "rest_days": {"home": h_rest, "away": a_rest},
        "motivation": {"home": h_mot_label or "Standard", "away": a_mot_label or "Standard"},
        "recalculated_on_lineup": bool(m.get("lineup_just_confirmed")),
        "bookmaker_dispersion_pct": dispersion_pct if has_real_odds else None,
        "venue_special": venue_special_label or None,
        "lookahead": {"home": h_la, "away": a_la} if (h_la or a_la) else None,
        "no_bet_warning": {"is_trap": is_no_bet_trap, "reasons": trap_reasons},
        "referee": referee_profile_info,
        "new_manager_bounce": {"home": h_new_mgr, "away": a_new_mgr} if (h_new_mgr or a_new_mgr) else None,
        "style_clash": style_clash_label or None,
        "xg_regression": {"home_overperf": h_xg_ov, "away_overperf": a_xg_ov} if (h_xg_ov is not None or a_xg_ov is not None) else None,
        "sharp_benchmark": sharp_odds if has_sharp_odds else None,
        "elo_diff": elo_diff_val,
        "initial_pick": m.get("initial_pick") or pick,
        "initial_pick_odd": float(m.get("initial_pick_odd") or odd),
        "closing_odd": float(odd),
        "clv_pct": round(((float(m.get("initial_pick_odd") or odd) / max(1.01, float(odd))) - 1.0) * 100.0, 2) if (m.get("initial_pick") == pick and m.get("initial_pick_odd")) else 0.0,
        "secondary_markets": secondary_mkts,
        "bet_profile": best_prono.get("bet_profile") or "Sécurité",
        "data_completeness": round(data_completeness_factor, 2),
        "recommended_pick": pick,
        "bookmaker_odd": odd,
        "best_bookmakers": m.get("best_bookmakers_real") or {},
        "best_bookmaker_name": _resolve_best_bookmaker_for_pick(m.get("best_bookmakers_real") or {}, str(pick or ""), home, away)[0],
        "best_bookmaker_odd": _resolve_best_bookmaker_for_pick(m.get("best_bookmakers_real") or {}, str(pick or ""), home, away)[1],
        "bettor_summary": _build_bettor_summary(
            home, away, h_st, a_st, lam_h_goals, lam_a_goals,
            pick, float(odd or 1.65), conf_grade, is_no_bet_trap,
            h_xg_ov, a_xg_ov, h_rest, a_rest,
        ),
        "ai_reasoning": detailed_reasoning,
        "tactical_context": tactical_txt,
        "weather_details": weather_details,
        "travel_distance_km": travel_km,
        "home_standing": h_st,
        "away_standing": a_st,
        "home_absents": h_abs,
        "away_absents": a_abs,
        "home_lineup": m.get("home_lineup") or [],
        "away_lineup": m.get("away_lineup") or [],
        "lineups_confirmed": bool(m.get("lineups_confirmed")),
    }
    if m.get("gemini_cache"):
        out["gemini_cache"] = m["gemini_cache"]
    if m.get("odds_cache"):
        out["odds_cache"] = m["odds_cache"]
    if m.get("apifb_h2h_cache"):
        out["apifb_h2h_cache"] = m["apifb_h2h_cache"]
    if m.get("apifb_team_stats_cache"):
        out["apifb_team_stats_cache"] = m["apifb_team_stats_cache"]
    if m.get("apifb_extra_odds_cache"):
        out["apifb_extra_odds_cache"] = m["apifb_extra_odds_cache"]
    if m.get("apifb_lineups_cache"):
        out["apifb_lineups_cache"] = m["apifb_lineups_cache"]

    # Verrouillage conditionnel à l'affinage (sans changer le cron) :
    # - Priorité : dès que les compos officielles sont confirmées dans la fenêtre <= 75 min
    # - Filet de sécurité : à <= 15 min du coup d'envoi même si la compo est absente
    mins_to_ko = 9999.0
    try:
        ko_dt_lock = datetime.fromisoformat(str(m.get("kickoff") or "").replace("Z", "+00:00"))
        if ko_dt_lock.tzinfo is None:
            ko_dt_lock = ko_dt_lock.replace(tzinfo=timezone.utc)
        mins_to_ko = (ko_dt_lock - datetime.now(timezone.utc)).total_seconds() / 60.0
    except Exception:
        mins_to_ko = 9999.0

    has_lineups_now = bool(m.get("lineups_confirmed"))
    lock_by_lineup = bool(has_lineups_now and mins_to_ko <= 75.0)
    lock_by_timeout = bool(mins_to_ko <= 15.0)
    should_lock_refinement = bool(lock_by_lineup or lock_by_timeout)

out["lineup_source"] = m.get("lineup_source") or ("espn" if has_lineups_now else "none")
prev_summary_candidate = m.get("_prev_bettor_summary") or ""
if should_lock_refinement:
        out["pre_refinement_summary"] = prev_summary_candidate or (out.get("bettor_summary") or "")
        out["refined_locked"] = True
        out["refined_at_utc"] = datetime.now(timezone.utc).isoformat()
        out["lock_reason"] = "lineups_confirmed" if lock_by_lineup else "timeout_15m"
        out["lineup_missing_at_lock"] = not has_lineups_now
        out["prematch_locked"] = True
        out["prediction_frozen"] = True
else:
        out["lineup_missing_at_lock"] = not has_lineups_now
        out["pre_refinement_summary"] = prev_summary_candidate or (out.get("bettor_summary") or "")
        out["lineup_missing_at_lock"] = not has_lineups_now
        out["pre_refinement_summary"] = prev_summary_candidate or (out.get("bettor_summary") or "")
    return out


def evaluate_pick_against_score(
    pick_str: str,
    home_team: str,
    away_team: str,
    gh: int,
    ga: int,
    ht_gh: Optional[int] = None,
    ht_ga: Optional[int] = None,
) -> str:
    """Évalue un pronostic FT ou Mi-Temps (HT) à partir du score final/mi-temps (WON / LOST / PENDING)."""
    pick = str(pick_str or "").lower().strip()
    if not pick:
        return "PENDING"
    h_low = str(home_team or "").lower().strip()
    a_low = str(away_team or "").lower().strip()
    tot = int(gh) + int(ga)

    # Évaluation des pronostics Mi-Temps (HT)
    if pick.startswith("mt") or "mi-temps" in pick:
        if ht_gh is None or ht_ga is None:
            return "PENDING"
        h_ht, a_ht = int(ht_gh), int(ht_ga)
        if "nul" in pick:
            return "WON" if h_ht == a_ht else "LOST"
        if h_low and h_low in pick:
            return "WON" if h_ht > a_ht else "LOST"
        if a_low and a_low in pick:
            return "WON" if a_ht > h_ht else "LOST"
        return "PENDING"

    m_ov = re.search(r"(?:plus de|over)\s*(\d+(?:[.,]\d+)?)", pick)
    if m_ov:
        return "WON" if tot > float(m_ov.group(1).replace(",", ".")) else "LOST"
    m_un = re.search(r"(?:moins de|under)\s*(\d+(?:[.,]\d+)?)", pick)
    if m_un:
        return "WON" if tot < float(m_un.group(1).replace(",", ".")) else "LOST"

    if "les 2 équipes marquent" in pick or "btts" in pick:
        if "non" in pick or pick.endswith(": no"):
            return "WON" if (gh == 0 or ga == 0) else "LOST"
        return "WON" if (gh > 0 and ga > 0) else "LOST"

    if "double chance" in pick or " ou nul" in pick:
        if re.search(r"\b1x\b", pick):
            return "WON" if gh >= ga else "LOST"
        if re.search(r"\bx2\b", pick):
            return "WON" if ga >= gh else "LOST"
        if re.search(r"\b12\b", pick):
            return "WON" if gh != ga else "LOST"
        if h_low and h_low in pick and "nul" in pick:
            return "WON" if gh >= ga else "LOST"
        if a_low and a_low in pick and "nul" in pick:
            return "WON" if ga >= gh else "LOST"

    if "match nul" in pick:
        return "WON" if gh == ga else "LOST"
    if h_low and h_low in pick:
        return "WON" if gh > ga else "LOST"
    if a_low and a_low in pick:
        return "WON" if ga > gh else "LOST"

    return "PENDING"


def build_frozen_live_or_ft_payload(m: Dict, prev_payload: Optional[Dict]) -> Dict:
    if prev_payload and isinstance(prev_payload, dict):
        frozen = dict(prev_payload)
        frozen["status_short"] = m["status_short"]
        frozen["elapsed"] = m.get("elapsed", frozen.get("elapsed", 0))
        gh = int(m.get("goals_home", frozen.get("goals_home", 0)) or 0)
        ga = int(m.get("goals_away", frozen.get("goals_away", 0)) or 0)
        frozen["goals_home"] = gh
        frozen["goals_away"] = ga
        ht_gh = m.get("ht_goals_home") if m.get("ht_goals_home") is not None else frozen.get("ht_goals_home")
        ht_ga = m.get("ht_goals_away") if m.get("ht_goals_away") is not None else frozen.get("ht_goals_away")
        if ht_gh is not None and ht_ga is not None:
            frozen["ht_goals_home"] = int(ht_gh)
            frozen["ht_goals_away"] = int(ht_ga)
        frozen["prematch_locked"] = True
        frozen["prediction_frozen"] = True
        if m.get("status_short") == "FT" and frozen.get("recommended_pick"):
            res_eval = evaluate_pick_against_score(
                frozen.get("recommended_pick"),
                frozen.get("home_team") or m.get("home_team"),
                frozen.get("away_team") or m.get("away_team"),
                gh,
                ga,
                ht_gh=ht_gh,
                ht_ga=ht_ga,
            )
            if res_eval in ("WON", "LOST"):
                frozen["pick_result"] = res_eval
                odd_v = float(frozen.get("bookmaker_odd") or 1.65)
                stake_u = float(frozen.get("recommended_stake_units") or 1.0)
                frozen["profit_units"] = round(stake_u * (odd_v - 1.0), 2) if res_eval == "WON" else round(-stake_u, 2)
        return frozen

    return {
        "engine_v4": True,
        "prematch_locked": True,
        "prediction_frozen": True,
        "no_prematch_prediction_recorded": True,
        "league": m["league"],
        "home_team": m["home_team"],
        "away_team": m["away_team"],
        "kickoff": m["kickoff"],
        "venue": m["venue"],
        "status_short": m["status_short"],
        "elapsed": m.get("elapsed", 0),
        "goals_home": m.get("goals_home", 0),
        "goals_away": m.get("goals_away", 0),
        "recommended_pick": None,
        "bookmaker_odd": None,
        "confidence_score": None,
        "stars": None,
        "top_3_safe_bets": [],
        "final_probabilities": None,
        "confidence_grade": None,
        "ai_reasoning": "Aucun pronostic d'avant-match n'avait été enregistré avant le coup d'envoi ; aucun pronostic n'est généré en cours de match.",
        "tactical_context": "",
        "home_absents": [],
        "away_absents": [],
        "home_lineup": [],
        "away_lineup": [],
    }


def _get_daily_11am_cycle_info(now_utc: datetime) -> Tuple[str, str]:
    """Retourne (cycle_key, cycle_date_iso) aligné sur 11h00 Europe/Paris (été/hiver automatique)."""
    paris_dt = now_utc.astimezone(PARIS_TZ)
    cycle_dt = paris_dt if paris_dt.hour >= 11 else (paris_dt - timedelta(days=1))
    date_iso = cycle_dt.strftime("%Y-%m-%d")
    return f"{date_iso}_11h00", date_iso


def _select_official_top_10(ns_payloads: List[Dict], max_picks: int = 10) -> List[Dict]:
    """
    Sélectionne jusqu'à 10 pronostics officiels du jour (mix Sécurité @1.45-1.70 et Value @1.71-2.35),
    puis complète automatiquement par paliers dégressifs si les matchs haute confiance manquent,
    afin d'éviter une liste Top 10 incomplète.
    """
    def _rank_key(p: Dict) -> float:
        grade_map = {"A+": 20.0, "A": 10.0, "B": 2.0, "C": -10.0}
        grade_b = grade_map.get(p.get("confidence_grade") or "", 0.0)
        ev_v = float(p.get("expected_value_pct") or 0.0)
        conf_v = float(p.get("confidence_score") or 50.0)
        lineup_b = 4.0 if p.get("lineups_confirmed") else 0.0
        est_pen = -3.0 if p.get("is_estimated_odd") else 0.0
        return grade_b + ev_v * 2.5 + conf_v * 0.6 + lineup_b + est_pen

    tier_1 = [p for p in ns_payloads if p.get("official_selection_eligible")]
    tier_2 = [
        p for p in ns_payloads
        if p.get("confidence_grade") in ("A+", "A")
        and not ((p.get("no_bet_warning") or {}).get("is_trap"))
        and not p.get("is_estimated_odd")
        and 1.35 <= float(p.get("bookmaker_odd") or 0.0) <= 2.60
    ]
    tier_3 = [
        p for p in ns_payloads
        if not ((p.get("no_bet_warning") or {}).get("is_trap"))
        and float(p.get("bookmaker_odd") or 0.0) >= 1.30
    ]
    tier_4 = [p for p in ns_payloads if p.get("recommended_pick")]

    chosen_ids = set()
    chosen: List[Dict] = []

    for pool in (tier_1, tier_2, tier_3, tier_4):
        ranked = sorted(pool, key=_rank_key, reverse=True)
        if pool is tier_1 and len(ranked) >= 4:
            safe_bucket = [p for p in ranked if float(p.get("bookmaker_odd") or 0.0) <= 1.70][:5]
            value_bucket = [p for p in ranked if float(p.get("bookmaker_odd") or 0.0) > 1.70][:5]
            ordered_pool = safe_bucket + value_bucket + ranked
        else:
            ordered_pool = ranked
        for p in ordered_pool:
            if len(chosen) >= max_picks:
                break
            fid = p.get("fixture_id")
            if fid not in chosen_ids:
                chosen_ids.add(fid)
                chosen.append(p)
        if len(chosen) >= max_picks:
            break

    return chosen[:max_picks]


def _compute_combos_for_legs(ns_payloads: List[Dict], legs_count: int) -> Dict[str, List[Dict]]:
    """
    Construit jusqu'à 3 combinés dynamiques & viables (ouverts au multi-marchés : 1N2, Double Chance, Buts O/U, BTTS) :
    - 'conf' : Combiné Safe #1 — sélectionne les jambes les plus sûres TOUS marchés confondus (1 seule jambe max par match).
               Si seuls les BTTS sont fiables ce jour-là, ce combiné sera naturellement 100% BTTS ; sinon il mixe au mieux.
    - 'safe' : Combiné Double Chance uniquement (1X / X2 les plus probables, ≥ 66%).
    - 'goals': Combiné BTTS uniquement (Oui / Non les plus fiables, ≥ 62%).
    - 'mix'  : Combiné Safe #2 (Multi-marchés alternatif sur d'autres matchs distincts si disponibles).
    """
    def _best_1n2_info(pl: Dict) -> Tuple[str, float, float]:
        fp = pl.get("final_probabilities") or {}
        odds = pl.get("bookmaker_odds") or {}
        opts = [
            (f"Victoire {pl.get('home_team')}", float(str(fp.get("1") or "0").replace("%", "") or 0.0), float(odds.get("home") or 0.0)),
            ("Match Nul", float(str(fp.get("N") or "0").replace("%", "") or 0.0), float(odds.get("draw") or 0.0)),
            (f"Victoire {pl.get('away_team')}", float(str(fp.get("2") or "0").replace("%", "") or 0.0), float(odds.get("away") or 0.0)),
        ]
        opts.sort(key=lambda x: x[1], reverse=True)
        return opts[0]

    def _safe_score(prob_pct: float, odd_val: float, pl: Dict) -> float:
        g_bon = 6.0 if pl.get("confidence_grade") == "A+" else (3.0 if pl.get("confidence_grade") == "A" else 0.0)
        lineup_bon = 4.0 if pl.get("lineups_confirmed") else 0.0
        est_pen = -6.0 if pl.get("is_estimated_odd") else 0.0
        return prob_pct + g_bon + lineup_bon + est_pen + (1.5 if 1.25 <= odd_val <= 1.75 else 0.0)

    # Pool propre : exclut les matchs sans compo au verrouillage et les pièges No-Bet si assez d'options
    clean_pool = [
        pl for pl in ns_payloads
        if not pl.get("lineup_missing_at_lock")
        and not ((pl.get("no_bet_warning") or {}).get("is_trap"))
    ]
    pool = clean_pool if len(clean_pool) >= legs_count else ns_payloads

    # 1. Pour chaque match, on extrait la meilleure option SAFE de chaque marché (1N2, DC, O/U, BTTS)
    all_safe_legs_best_per_match: List[Dict] = []
    dc_cands: List[Dict] = []
    btts_cands: List[Dict] = []

    for pl in pool:
        fid = pl.get("fixture_id")
        match_lbl = f"{pl.get('home_team')} - {pl.get('away_team')}"
        ko_str = pl.get("kickoff") or ""
        grade = pl.get("confidence_grade") or "B"
        sec = pl.get("secondary_markets") or {}
        per_match_options: List[Dict] = []

        # a) 1N2 (ou recommended_pick si fiable)
        rec_p_lbl, rec_p_prob, rec_p_odd = _best_1n2_info(pl)
        if 1.18 <= rec_p_odd <= 1.85 and rec_p_prob >= 56.0:
            per_match_options.append({
                "fixture_id": fid,
                "kickoff": ko_str,
                "match": match_lbl,
                "pick": rec_p_lbl,
                "odd": round(rec_p_odd, 2),
                "grade": grade,
                "market": "1N2",
                "prob": round(rec_p_prob, 1),
                "score": _safe_score(rec_p_prob, rec_p_odd, pl),
            })

        # b) Double Chance (1X / X2)
        dc = sec.get("double_chance") or {}
        dc1x_obj = dc.get("1X") or {}
        dcx2_obj = dc.get("X2") or {}
        p1x = float(dc1x_obj.get("prob") or 0.0)
        px2 = float(dcx2_obj.get("prob") or 0.0)
        dc1x_o = float(dc1x_obj.get("odd") or 0.0)
        dcx2_o = float(dcx2_obj.get("odd") or 0.0)
        if p1x >= px2 and p1x >= 66.0 and 1.15 <= dc1x_o <= 1.65:
            dc_item = {
                "fixture_id": fid,
                "kickoff": ko_str,
                "match": match_lbl,
                "pick": f"Double Chance {pl.get('home_team')} ou Nul",
                "odd": round(dc1x_o, 2),
                "grade": grade,
                "market": "DC",
                "prob": round(p1x, 1),
                "score": _safe_score(p1x, dc1x_o, pl),
            }
            per_match_options.append(dc_item)
            dc_cands.append(dc_item)
        elif px2 > p1x and px2 >= 66.0 and 1.15 <= dcx2_o <= 1.65:
            dc_item = {
                "fixture_id": fid,
                "kickoff": ko_str,
                "match": match_lbl,
                "pick": f"Double Chance Nul ou {pl.get('away_team')}",
                "odd": round(dcx2_o, 2),
                "grade": grade,
                "market": "DC",
                "prob": round(px2, 1),
                "score": _safe_score(px2, dcx2_o, pl),
            }
            per_match_options.append(dc_item)
            dc_cands.append(dc_item)

        # c) Buts Over / Under (privilégie ligne 1.5, 2.5 ou 3.5 la plus safe)
        g_lines = sec.get("goals_lines") or {}
        for pt_k in ("1.5", "3.5", "2.5"):
            g_entry = g_lines.get(pt_k) or {}
            if g_entry.get("over"):
                ov_p = float(g_entry.get("over_prob") or 0.0)
                ov_o = float(g_entry["over"])
                if ov_p >= 63.0 and 1.18 <= ov_o <= 1.80:
                    per_match_options.append({
                        "fixture_id": fid,
                        "kickoff": ko_str,
                        "match": match_lbl,
                        "pick": f"Plus de {pt_k} buts",
                        "odd": round(ov_o, 2),
                        "grade": grade,
                        "market": "GOALS",
                        "prob": round(ov_p, 1),
                        "score": _safe_score(ov_p, ov_o, pl),
                    })
            if g_entry.get("under"):
                un_p = float(g_entry.get("under_prob") or 0.0)
                un_o = float(g_entry["under"])
                if un_p >= 64.0 and 1.18 <= un_o <= 1.80:
                    per_match_options.append({
                        "fixture_id": fid,
                        "kickoff": ko_str,
                        "match": match_lbl,
                        "pick": f"Moins de {pt_k} buts",
                        "odd": round(un_o, 2),
                        "grade": grade,
                        "market": "GOALS",
                        "prob": round(un_p, 1),
                        "score": _safe_score(un_p, un_o, pl),
                    })

        # d) BTTS (Oui / Non)
        btts_obj = sec.get("btts") or {}
        b_yes = btts_obj.get("yes") or {}
        b_no = btts_obj.get("no") or {}
        by_p = float(b_yes.get("prob") or 0.0)
        bn_p = float(b_no.get("prob") or 0.0)
        by_o = float(b_yes.get("odd") or 0.0)
        bn_o = float(b_no.get("odd") or 0.0)
        if by_p >= bn_p and by_p >= 62.0 and 1.30 <= by_o <= 1.90:
            b_item = {
                "fixture_id": fid,
                "kickoff": ko_str,
                "match": match_lbl,
                "pick": "Les 2 équipes marquent : Oui",
                "odd": round(by_o, 2),
                "grade": grade,
                "market": "BTTS",
                "prob": round(by_p, 1),
                "score": _safe_score(by_p, by_o, pl),
            }
            per_match_options.append(b_item)
            btts_cands.append(b_item)
        elif bn_p > by_p and bn_p >= 62.0 and 1.30 <= bn_o <= 1.90:
            b_item = {
                "fixture_id": fid,
                "kickoff": ko_str,
                "match": match_lbl,
                "pick": "Les 2 équipes marquent : Non",
                "odd": round(bn_o, 2),
                "grade": grade,
                "market": "BTTS",
                "prob": round(bn_p, 1),
                "score": _safe_score(bn_p, bn_o, pl),
            }
            per_match_options.append(b_item)
            btts_cands.append(b_item)

        if per_match_options:
            best_for_match = max(per_match_options, key=lambda x: x["score"])
            all_safe_legs_best_per_match.append(best_for_match)

    def _clean_legs(items: List[Dict]) -> List[Dict]:
        return [{k: v for k, v in x.items() if k not in ("score", "prob")} for x in items]

    # Combiné #1 ('conf') : Les jambes les plus SAFE tous marchés confondus (multi-marchés ou pur si 1 seul marché domine)
    all_safe_legs_best_per_match.sort(key=lambda x: x["score"], reverse=True)
    conf_raw = all_safe_legs_best_per_match[:legs_count]
    used_conf_ids = {x["fixture_id"] for x in conf_raw}

    # Combiné #2 ('safe') : Spécial Double Chance uniquement (si suffisamment de jambes)
    dc_cands.sort(key=lambda x: x["score"], reverse=True)
    safe_raw = dc_cands[:legs_count] if len(dc_cands) >= min(2, legs_count) else []

    # Combiné #3 ('goals') : Spécial BTTS uniquement (Oui / Non les plus sûrs)
    btts_cands.sort(key=lambda x: x["score"], reverse=True)
    goals_raw = btts_cands[:legs_count] if len(btts_cands) >= min(2, legs_count) else []

    # Combiné #4 ('mix') : Multi-marchés Safe #2 (matchs distincts non utilisés dans le Combiné #1)
    remaining_safe = [x for x in all_safe_legs_best_per_match if x["fixture_id"] not in used_conf_ids]
    mix_raw = remaining_safe[:legs_count] if len(remaining_safe) >= min(2, legs_count) else []

    # Combiné 'sec_1n2' : 100% 1N2 sec (sans attendre les compos officielles, basé sur absences connues & cotes/probabilités)
    sec_1n2_cands: List[Dict] = []
    seen_1n2_fids = set()
    for pl in ns_payloads:
        if (pl.get("no_bet_warning") or {}).get("is_trap"):
            continue
        fid = pl.get("fixture_id")
        if fid in seen_1n2_fids:
            continue
        rec_p_lbl, rec_p_prob, rec_p_odd = _best_1n2_info(pl)
        if rec_p_prob >= 58.0 and 1.25 <= rec_p_odd <= 2.10 and not pl.get("is_estimated_odd"):
            seen_1n2_fids.add(fid)
            sec_1n2_cands.append({
                "fixture_id": fid,
                "kickoff": pl.get("kickoff") or "",
                "match": f"{pl.get('home_team')} - {pl.get('away_team')}",
                "pick": rec_p_lbl,
                "odd": round(rec_p_odd, 2),
                "grade": pl.get("confidence_grade") or "B",
                "market": "1N2_SEC",
                "score": _safe_score(rec_p_prob, rec_p_odd, pl),
            })
    sec_1n2_cands.sort(key=lambda x: x["score"], reverse=True)
    sec_1n2_legs = _clean_legs(sec_1n2_cands[:legs_count]) if len(sec_1n2_cands) >= min(2, legs_count) else []

    return {
        "conf": _clean_legs(conf_raw),
        "safe": _clean_legs(safe_raw),
        "goals": _clean_legs(goals_raw),
        "mix": _clean_legs(mix_raw),
        "sec_1n2": sec_1n2_legs,
    }

def _build_daily_big_odds(ns_items: List[Dict], existing_combos_payload: Dict, cycle_date: str) -> Dict:
    """
    Génère une Grosse Cote du Jour cohérente (1 pari simple osé + 1 combiné grosse cote)
    sans contredire les matchs pièges (No-Bet) ni les absences majeures, et conserve
    un historique glissant sur 30 jours (hors bilan officiel).
    """
    prev_big = existing_combos_payload.get("big_odds") if isinstance(existing_combos_payload.get("big_odds"), dict) else {}
    prev_hist = prev_big.get("history") if isinstance(prev_big.get("history"), list) else []

    if prev_big.get("cycle_date") == cycle_date and prev_big.get("single_bold") and prev_big.get("combo_bold"):
        return prev_big

    # 1. Pari simple osé (cote >= 2.60, sans piège No-Bet)
    bold_single_candidates = []
    for p in ns_items:
        odd = float(p.get("bookmaker_odd") or 0.0)
        odds_1n2 = p.get("bookmaker_odds") or {}
        away_odd = float(odds_1n2.get("away") or 0.0)
        draw_odd = float(odds_1n2.get("draw") or 0.0)
        home_odd = float(odds_1n2.get("home") or 0.0)

        options = []
        if odd >= 2.60:
            options.append((p.get("recommended_pick") or f"Victoire {p.get('home_team')}", odd))
        if away_odd >= 2.80:
            options.append((f"Victoire {p.get('away_team')}", away_odd))
        if draw_odd >= 3.20:
            options.append(("Match Nul", draw_odd))
        if home_odd >= 2.70:
            options.append((f"Victoire {p.get('home_team')}", home_odd))

        if not options:
            continue
        best_pick, best_odd = max(options, key=lambda x: x[1])
        if best_odd > 7.50:
            continue
        bold_single_candidates.append({
            "fixture_id": p.get("fixture_id"),
            "match": f"{p.get('home_team')} - {p.get('away_team')}",
            "league": p.get("league"),
            "kickoff": p.get("kickoff"),
            "pick": best_pick,
            "odd": round(best_odd, 2),
            "grade": p.get("confidence_grade") or "B",
        })

    bold_single_candidates.sort(key=lambda x: abs(x["odd"] - 3.60))
    single_bold = bold_single_candidates[0] if bold_single_candidates else None

    # 2. Combiné grosse cote (2 à 3 matchs distincts, cotes cohérentes >= 1.55)
    used_fids = {single_bold.get("fixture_id")} if single_bold else set()
    combo_legs = []
    for p in sorted(ns_items, key=lambda x: float(x.get("bookmaker_odd") or 0.0), reverse=True):
        fid = p.get("fixture_id")
        if fid in used_fids:
            continue
        odd = float(p.get("bookmaker_odd") or 0.0)
        if 1.55 <= odd <= 4.20:
            combo_legs.append({
                "fixture_id": fid,
                "match": f"{p.get('home_team')} - {p.get('away_team')}",
                "league": p.get("league"),
                "kickoff": p.get("kickoff"),
                "pick": p.get("recommended_pick") or f"Victoire {p.get('home_team')}",
                "odd": round(odd, 2),
            })
            used_fids.add(fid)
        if len(combo_legs) >= 3:
            break

    combo_total_odd = round(
        sum(1.0 for _ in []) or (1.0 if not combo_legs else __import__("functools").reduce(lambda a, b: a * b["odd"], combo_legs, 1.0)),
        2
    )
    combo_bold = {
        "legs": combo_legs,
        "total_odd": combo_total_odd,
    } if len(combo_legs) >= 2 else None

    new_hist = [h for h in prev_hist if isinstance(h, dict) and h.get("cycle_date") != prev_big.get("cycle_date")]
    if prev_big.get("cycle_date") and (prev_big.get("single_bold") or prev_big.get("combo_bold")):
        new_hist.insert(0, {
            "cycle_date": prev_big.get("cycle_date"),
            "single_bold": prev_big.get("single_bold"),
            "combo_bold": prev_big.get("combo_bold"),
        })
    new_hist = new_hist[:30]

    return {
        "cycle_date": cycle_date,
        "single_bold": single_bold,
        "combo_bold": combo_bold,
        "history": new_hist,
    }


def _build_euro_special_combos(ns_payloads: List[Dict], now_utc: datetime, prev_combos: Dict) -> Dict:
    """
    Construit :
    - 't45_combos' : combinés spéciaux Coupes d'Europe (uefa.*) dans la fenêtre 30 à 60 min avant le 1er match.
    - 'tue_thu_mix' : combiné spécial du mardi mixant LDC / Europa / Conference sur la fenêtre mardi–jeudi (Europe/Paris).
    """
    prev_euro = prev_combos.get("euro_specials") if isinstance(prev_combos.get("euro_specials"), dict) else {}
    euro_matches = [
        p for p in ns_payloads
        if "uefa" in str(p.get("league") or "").lower()
        and not ((p.get("no_bet_warning") or {}).get("is_trap"))
    ]

    # Fenêtre T-45 min (30 à 60 min avant le coup d'envoi le plus proche)
    t45_legs: List[Dict] = []
    if euro_matches:
        dated_euro = []
        for p in euro_matches:
            try:
                ko_dt = datetime.fromisoformat(str(p.get("kickoff") or "").replace("Z", "+00:00"))
                if ko_dt.tzinfo is None:
                    ko_dt = ko_dt.replace(tzinfo=timezone.utc)
                mins_to_ko = (ko_dt - now_utc).total_seconds() / 60.0
                dated_euro.append((mins_to_ko, p))
            except Exception:
                continue
        if dated_euro:
            min_mins = min(x[0] for x in dated_euro)
            if 25.0 <= min_mins <= 65.0:
                combos_t45 = _compute_combos_for_legs(euro_matches, 3)
                t45_legs = combos_t45.get("conf") or combos_t45.get("mix") or []

    # Fenêtre Mardi–Jeudi (Europe/Paris) pour le combiné mix européen
    paris_now = now_utc.astimezone(PARIS_TZ)
    tue_thu_legs: List[Dict] = []
    week_key = f"{paris_now.isocalendar().year}-W{paris_now.isocalendar().week:02d}_tue_thu"
    if paris_now.weekday() in (1, 2, 3) and len(euro_matches) >= 2:
        # Garde les matchs européens de la semaine calendaire courante (mardi=1 à jeudi=3)
        wk_euro = []
        for p in euro_matches:
            try:
                ko_p = datetime.fromisoformat(str(p.get("kickoff") or "").replace("Z", "+00:00")).astimezone(PARIS_TZ)
                if ko_p.isocalendar()[:2] == paris_now.isocalendar()[:2] and ko_p.weekday() in (1, 2, 3):
                    wk_euro.append(p)
            except Exception:
                continue
        if len(wk_euro) >= 2:
            c_wk = _compute_combos_for_legs(wk_euro, 3)
            tue_thu_legs = c_wk.get("conf") or c_wk.get("mix") or []

    out_t45 = prev_euro.get("t45_combos") if (not t45_legs and isinstance(prev_euro.get("t45_combos"), dict)) else (
        {"updated_at_utc": now_utc.isoformat(), "legs": t45_legs} if len(t45_legs) >= 2 else prev_euro.get("t45_combos")
    )
    out_tue_thu = prev_euro.get("tue_thu_mix") if (not tue_thu_legs and isinstance(prev_euro.get("tue_thu_mix"), dict)) else (
        {"week_key": week_key, "updated_at_utc": now_utc.isoformat(), "legs": tue_thu_legs} if len(tue_thu_legs) >= 2 else prev_euro.get("tue_thu_mix")
    )
    return {
        "t45_combos": out_t45,
        "tue_thu_mix": out_tue_thu,
    }


def sync_daily_combos_to_supabase(existing_predictions: Dict[int, Dict], synced_payloads: List[Dict]) -> None:
    """
    Fige les 4 combinés quotidiens ET le Top 10 des Sélections Officielles du Jour dans Supabase (-999998)
    une fois par cycle de 11h00 (Europe/Paris), tout en conservant un historique glissant sur 30 jours.
    """
    now_utc = datetime.now(timezone.utc)
    cycle_key, cycle_date = _get_daily_11am_cycle_info(now_utc)
    prev_combos = existing_predictions.get(DAILY_COMBOS_FIXTURE_ID) or {}

    if prev_combos.get("cycle_key") == cycle_key and isinstance(prev_combos.get("by_legs"), dict):
        return

    ns_items = [
        p for p in synced_payloads
        if p.get("status_short") == "NS"
        and p.get("recommended_pick")
        and not ((p.get("no_bet_warning") or {}).get("is_trap"))
    ]
    if not ns_items:
        return

    # Sélection et verrouillage des 10 pronostics officiels du jour
    top_10_picks = _select_official_top_10(ns_items, max_picks=10)
    official_top_10_meta: List[Dict] = []
    for idx_rank, pl in enumerate(top_10_picks, start=1):
        pl["is_official_selection"] = True
        pl["official_selection_rank"] = idx_rank
        fid = pl.get("fixture_id")
        if fid is not None:
            label = f"{pl.get('home_team')} vs {pl.get('away_team')}"
            upsert_prediction_to_supabase(int(fid), label, pl)
        official_top_10_meta.append({
            "rank": idx_rank,
            "fixture_id": fid,
            "match": f"{pl.get('home_team')} - {pl.get('away_team')}",
            "league": pl.get("league"),
            "kickoff": pl.get("kickoff"),
            "pick": pl.get("recommended_pick"),
            "odd": pl.get("bookmaker_odd"),
            "grade": pl.get("confidence_grade"),
            "ev_pct": pl.get("expected_value_pct"),
            "bet_profile": pl.get("bet_profile"),
        })

    by_legs = {str(n): _compute_combos_for_legs(ns_items, n) for n in (2, 3, 4)}

    # Historique serveur glissant (30 derniers jours) pour le Bilan
    prev_history = prev_combos.get("history") if isinstance(prev_combos.get("history"), list) else []
    new_history = [h for h in prev_history if isinstance(h, dict) and h.get("cycle_date") != prev_combos.get("cycle_date")]
    if prev_combos.get("cycle_date") and isinstance(prev_combos.get("by_legs"), dict):
        new_history.insert(0, {
            "cycle_key": prev_combos.get("cycle_key"),
            "cycle_date": prev_combos.get("cycle_date"),
            "by_legs_3": (prev_combos.get("by_legs") or {}).get("3") or {},
            "official_top_10_ids": [x.get("fixture_id") for x in (prev_combos.get("official_top_10") or []) if x.get("fixture_id")],
        })
    new_history = new_history[:30]

    big_odds_obj = _build_daily_big_odds(ns_items, prev_combos, cycle_date)

    payload = {
        "system_combos": True,
        "league": "__SYSTEM_COMBOS__",
        "status_short": "SYS",
        "cycle_key": cycle_key,
        "cycle_date": cycle_date,
        "published_at_utc": now_utc.isoformat(),
        "by_legs": by_legs,
        "official_top_10": official_top_10_meta,
        "big_odds": big_odds_obj,
        "euro_specials": _build_euro_special_combos(ns_items, now_utc, prev_combos),
        "history": new_history,
    }
    upsert_prediction_to_supabase(DAILY_COMBOS_FIXTURE_ID, "SYSTEM_DAILY_COMBOS", payload)


def fetch_existing_predictions_map() -> Dict[int, Dict]:
    existing: Dict[int, Dict] = {}
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return existing
    endpoint = f"{SUPABASE_URL}/rest/v1/predictions"
    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "Content-Type": "application/json",
    }
    try:
        r = requests.get(endpoint, headers=headers, params={"select": "fixture_id,payload"}, timeout=10)
        if r.status_code == 200:
            for row in r.json() or []:
                fid = row.get("fixture_id")
                payload = row.get("payload")
                if fid is not None and isinstance(payload, dict):
                    existing[int(fid)] = payload
    except Exception:
        pass
    return existing


def upsert_prediction_to_supabase(fixture_id: int, match_label: str, payload: Dict) -> bool:
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return False
    endpoint = f"{SUPABASE_URL}/rest/v1/predictions"
    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates",
    }
    body = {
        "fixture_id": fixture_id,
        "match_label": match_label,
        "payload": payload,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        res = requests.post(endpoint, headers=headers, json=body, timeout=10)
        return res.status_code in (200, 201, 204)
    except Exception:
        return False


def _compute_market_performance_summary(all_payloads: List[Dict]) -> Dict[str, Dict]:
    """Calcule la réussite et le profit net par marché à partir des matchs FT évalués."""
    stats: Dict[str, Dict] = {}
    for pl in all_payloads:
        if pl.get("status_short") != "FT":
            continue
        res = pl.get("pick_result")
        if res not in ("WON", "LOST"):
            continue
        pick_low = str(pl.get("recommended_pick") or "").lower()
        if "double chance" in pick_low or " ou nul" in pick_low:
            mkt = "Double Chance"
        elif "buts" in pick_low or "over" in pick_low or "under" in pick_low:
            mkt = "Nombre de buts (FT)"
        elif "btts" in pick_low or "équipes marquent" in pick_low:
            mkt = "BTTS"
        elif pick_low.startswith("mt "):
            mkt = "Mi-Temps (HT)"
        else:
            mkt = "Issue du match (1N2)"

        entry = stats.setdefault(mkt, {"won": 0, "lost": 0, "profit_units": 0.0})
        odd = float(pl.get("bookmaker_odd") or 1.65)
        if res == "WON":
            entry["won"] += 1
            entry["profit_units"] = round(entry["profit_units"] + (odd - 1.0), 2)
        else:
            entry["lost"] += 1
            entry["profit_units"] = round(entry["profit_units"] - 1.0, 2)
    return stats


def _compute_14d_performance_summary(existing_predictions: Dict[int, Dict], reset_iso: Optional[str] = None) -> Dict:
    """Agrège les performances des 14 derniers jours (grades, marchés, ROI & CLV par tranche de cote), en respectant bilan_reset_at."""
    now_utc = datetime.now(timezone.utc)
    cutoff = now_utc - timedelta(days=14)
    if reset_iso:
        try:
            reset_dt = datetime.fromisoformat(str(reset_iso).replace("Z", "+00:00"))
            if reset_dt.tzinfo is None:
                reset_dt = reset_dt.replace(tzinfo=timezone.utc)
            if reset_dt > cutoff:
                cutoff = reset_dt
        except Exception:
            pass
    buckets = {
        "1.35-1.44": {"n": 0, "won": 0, "profit": 0.0, "clv": []},
        "1.45-1.85": {"n": 0, "won": 0, "profit": 0.0, "clv": []},
        ">1.85":     {"n": 0, "won": 0, "profit": 0.0, "clv": []},
    }
    markets: Dict[str, int] = {}
    grades: Dict[str, int] = {}
    total_ft = 0

    for fid, pl in (existing_predictions or {}).items():
        if fid in (QUOTA_STATUS_FIXTURE_ID, DAILY_COMBOS_FIXTURE_ID) or not isinstance(pl, dict):
            continue
        if pl.get("status_short") != "FT" or not pl.get("recommended_pick"):
            continue
        ko_raw = str(pl.get("kickoff") or "").replace("Z", "+00:00")
        try:
            ko_dt = datetime.fromisoformat(ko_raw)
            if ko_dt.tzinfo is None:
                ko_dt = ko_dt.replace(tzinfo=timezone.utc)
            if ko_dt < cutoff:
                continue
        except Exception:
            continue

        total_ft += 1
        g = str(pl.get("confidence_grade") or "?")
        grades[g] = grades.get(g, 0) + 1

        pick = str(pl.get("recommended_pick") or "").lower()
        m_key = "Double Chance" if ("double chance" in pick or " ou nul" in pick) else (
            "Buts" if ("buts" in pick or "over" in pick or "under" in pick) else (
                "BTTS" if ("btts" in pick or "équipes marquent" in pick) else (
                    "HT" if pick.startswith("mt ") else "1N2"
                )
            )
        )
        markets[m_key] = markets.get(m_key, 0) + 1

        odd = float(pl.get("bookmaker_odd") or 0.0)
        b_key = "1.35-1.44" if 1.35 <= odd < 1.45 else ("1.45-1.85" if 1.45 <= odd <= 1.85 else (">1.85" if odd > 1.85 else None))
        if b_key:
            b = buckets[b_key]
            b["n"] += 1
            res = pl.get("pick_result")
            stake = float(pl.get("recommended_stake_units") or 1.0)
            if res == "WON":
                b["won"] += 1
                b["profit"] += stake * (odd - 1.0)
            elif res == "LOST":
                b["profit"] -= stake
            if pl.get("clv_pct") is not None:
                b["clv"].append(float(pl["clv_pct"]))

    summary_buckets = {}
    for k, b in buckets.items():
        n = max(1, b["n"])
        summary_buckets[k] = {
            "n": b["n"],
            "win_rate_pct": round((b["won"] / n) * 100.0, 1) if b["n"] else 0.0,
            "roi_pct": round((b["profit"] / n) * 100.0, 1) if b["n"] else 0.0,
            "avg_clv_pct": round(sum(b["clv"]) / len(b["clv"]), 2) if b["clv"] else 0.0,
        }

    return {
        "total_ft": total_ft,
        "grades": grades,
        "markets": markets,
        "odds_buckets": summary_buckets,
    }


def save_api_quota_telemetry(existing_predictions: Dict[int, Dict], synced_count: int, all_payloads: Optional[List[Dict]] = None, calibration_metrics: Optional[Dict] = None) -> None:
    now_utc = datetime.now(timezone.utc)
    month_key = now_utc.strftime("%Y-%m")
    day_key = now_utc.strftime("%Y-%m-%d")
    prev_quota = existing_predictions.get(QUOTA_STATUS_FIXTURE_ID) or {}
    prev_month = prev_quota.get("month_key")
    prev_day = prev_quota.get("apifootball_day_key")

    prev_gemini_month = int(prev_quota.get("gemini_calls_month") or 0) if prev_month == month_key else 0
    prev_odds_month = int(prev_quota.get("odds_calls_month") or 0) if prev_month == month_key else 0
    prev_apifb_day = int(prev_quota.get("apifootball_calls_day") or 0) if prev_day == day_key else 0

    gemini_calls_month = prev_gemini_month + int(API_USAGE_STATS["gemini_calls"])
    odds_calls_month = prev_odds_month + int(API_USAGE_STATS["odds_api_calls"])
    apifb_calls_day = prev_apifb_day + int(API_FOOTBALL_QUOTA["used_this_run"])

    rem_raw = str(API_USAGE_STATS.get("odds_requests_remaining") or prev_quota.get("odds_requests_remaining") or "N/A")
    rem_int: Optional[int] = None
    try:
        if rem_raw.isdigit():
            rem_int = int(rem_raw)
    except Exception:
        rem_int = None

    apifb_rem_day = API_FOOTBALL_QUOTA["remaining_daily"]
    if apifb_rem_day is None and prev_day == day_key and prev_quota.get("apifootball_remaining_daily") is not None:
        apifb_rem_day = prev_quota.get("apifootball_remaining_daily")

    alerts: List[str] = []
    if GEMINI_QUOTA_EXHAUSTED:
        alerts.append("Quota Gemini épuisé (erreur 429 détectée)")
    elif gemini_calls_month >= 4500:
        alerts.append(f"Gemini : {gemini_calls_month}/5000 recherches gratuites consommées ce mois")

    if rem_int is not None and rem_int <= 2000:
        alerts.append(f"The Odds API : seulement {rem_int} crédits restants sur 20 000")
    elif odds_calls_month >= 18000:
        alerts.append(f"The Odds API : {odds_calls_month}/20 000 crédits estimés consommés")

    if API_FOOTBALL_KEY and apifb_rem_day is not None and int(apifb_rem_day) <= 500:
        alerts.append(f"API-Football : seulement {apifb_rem_day} requêtes restantes aujourd'hui sur 7 500")
    if API_FOOTBALL_QUOTA["last_error"]:
        alerts.append(f"API-Football : {API_FOOTBALL_QUOTA['last_error']}")

    prev_history = prev_quota.get("daily_history") if isinstance(prev_quota.get("daily_history"), list) else []
    history_map = {
        str(item.get("date")): dict(item)
        for item in prev_history
        if isinstance(item, dict) and item.get("date")
    }
    cur_day = history_map.setdefault(day_key, {
        "date": day_key,
        "odds_calls": 0,
        "gemini_calls": 0,
        "apifootball_calls": 0,
    })
    cur_day["odds_calls"] = int(cur_day.get("odds_calls") or 0) + int(API_USAGE_STATS["odds_api_calls"])
    cur_day["gemini_calls"] = int(cur_day.get("gemini_calls") or 0) + int(API_USAGE_STATS["gemini_calls"])
    cur_day["apifootball_calls"] = int(cur_day.get("apifootball_calls") or 0) + int(API_FOOTBALL_QUOTA["used_this_run"])
    daily_history = sorted(history_map.values(), key=lambda x: x["date"])[-30:]

    telemetry_payload = {
        "system_telemetry": True,
        "league": "__SYSTEM_QUOTA__",
        "status_short": "SYS",
        "month_key": month_key,
        "last_run_utc": now_utc.isoformat(),
        "synced_matches": synced_count,
        "odds_monthly_limit": 20000,
        "odds_requests_remaining": rem_raw,
        "odds_calls_last_run": int(API_USAGE_STATS["odds_api_calls"]),
        "odds_calls_month": odds_calls_month,
        "odds_cache_hits": int(API_USAGE_STATS["odds_cache_hits"]),
        "gemini_monthly_budget_eur": 15,
        "gemini_free_search_limit": 5000,
        "gemini_calls_last_run": int(API_USAGE_STATS["gemini_calls"]),
        "gemini_calls_month": gemini_calls_month,
        "gemini_cache_hits": int(API_USAGE_STATS["gemini_cache_hits"]),
        "gemini_quota_exhausted": bool(GEMINI_QUOTA_EXHAUSTED),
        "apifootball_enabled": bool(API_FOOTBALL_KEY),
        "apifootball_day_key": day_key,
        "apifootball_daily_limit": 7500,
        "apifootball_used_this_run": int(API_FOOTBALL_QUOTA["used_this_run"]),
        "apifootball_calls_day": apifb_calls_day,
        "apifootball_remaining_daily": apifb_rem_day,
        "apifootball_limit_per_minute": API_FOOTBALL_QUOTA["limit_per_minute"],
        "apifootball_remaining_per_minute": API_FOOTBALL_QUOTA["remaining_per_minute"],
        "apifootball_matches_enriched": int(API_FOOTBALL_QUOTA["matches_enriched"]),
        "apifootball_last_error": API_FOOTBALL_QUOTA["last_error"],
        "alerts": alerts,
        "market_performance": _compute_market_performance_summary(all_payloads or []),
        "performance_14d": _compute_14d_performance_summary(existing_predictions, prev_quota.get("bilan_reset_at")),
        "calibration_metrics": calibration_metrics or {},
        "clv_summary": (lambda pls: (lambda moved: {
            "tracked_matches": len(moved),
            "avg_clv_pct": round(sum(float(x.get("clv_pct") or 0.0) for x in moved) / max(1, len(moved)), 2),
        })([x for x in pls if x.get("clv_pct") is not None and abs(float(x.get("clv_pct") or 0.0)) > 0.001]))(all_payloads or []),
        "daily_history": daily_history,
        "force_odds_refresh_until": None,
    }
    if prev_quota.get("bilan_reset_at"):
        telemetry_payload["bilan_reset_at"] = prev_quota["bilan_reset_at"]
    upsert_prediction_to_supabase(QUOTA_STATUS_FIXTURE_ID, "SYSTEM_API_QUOTA", telemetry_payload)


def cleanup_unsupported_leagues_from_supabase() -> int:
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return 0
    allowed_labels = {label.strip().lower() for _, label in ESPN_LEAGUES}
    endpoint = f"{SUPABASE_URL}/rest/v1/predictions"
    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "Content-Type": "application/json",
    }
    try:
        r = requests.get(endpoint, headers=headers, params={"select": "fixture_id,payload"}, timeout=10)
        if r.status_code != 200:
            return 0
        to_delete: List[int] = []
        for row in r.json() or []:
            fid = row.get("fixture_id")
            if fid is None or int(fid) in (QUOTA_STATUS_FIXTURE_ID, DAILY_COMBOS_FIXTURE_ID):
                continue
            pl = row.get("payload") or {}
            league_name = str(pl.get("league") or "").strip().lower()
            if not league_name:
                continue
            if league_name not in allowed_labels:
                to_delete.append(int(fid))
            elif "copa del rey" in league_name:
                stage_txt = str(pl.get("stage_info") or "").strip()
                if stage_txt and not is_bettable_in_france("esp.copa_del_rey", league_name, stage_txt, stage_txt):
                    to_delete.append(int(fid))
        deleted = 0
        for fid in set(to_delete):
            dr = requests.delete(endpoint, headers=headers, params={"fixture_id": f"eq.{fid}"}, timeout=8)
            if dr.status_code in (200, 204):
                deleted += 1
        return deleted
    except Exception:
        return 0


def main():
    t0 = time.time()
    detected_model = resolve_available_gemini_model()
    print(
        f"[Démarrage] GEMINI_API_KEY={'OK' if GEMINI_API_KEY else 'ABSENTE'} | "
        f"ODDS_API_KEY={'OK' if ODDS_API_KEY else 'ABSENTE'} | "
        f"API_FOOTBALL_KEY={'OK' if API_FOOTBALL_KEY else 'ABSENTE'} | "
        f"MODEL={detected_model} | HAS_GENAI_SDK={HAS_GENAI_SDK} | SUPABASE={'OK' if SUPABASE_URL else 'ABSENT'}",
        flush=True,
    )
    removed = cleanup_unsupported_leagues_from_supabase()
    if removed:
        print(f"[Nettoyage] {removed} ancien(s) match(s) hors compétitions officielles supprimé(s).", flush=True)

    existing_predictions = fetch_existing_predictions_map()
    calibration_metrics = _compute_brier_calibration(existing_predictions)
    ml_cal = _compute_ml_logloss_calibration(existing_predictions)
    calibration_metrics.update(ml_cal)
    active_model_weight = float(calibration_metrics.get("active_model_weight") or 0.38)
    active_gamma = float(ml_cal.get("optimal_gamma") or 1.03)
    elo_ratings = _compute_team_elo_ratings(existing_predictions)
    adaptive_biases = _compute_adaptive_market_biases(existing_predictions)
    calibration_metrics["adaptive_market_biases"] = adaptive_biases
    calibration_metrics["elo_teams_tracked"] = len(elo_ratings)
    print(
        f"[Calibration Pro] Brier={calibration_metrics.get('brier_score')} "
        f"(n={calibration_metrics.get('sample_size')}) | poids modèle={active_model_weight} | "
        f"Elo équipes={len(elo_ratings)} | Biais actifs={adaptive_biases}",
        flush=True,
    )

    try:
        matches = fetch_all_matches(max_matches=400, existing_predictions=existing_predictions)
    except Exception as exc:
        print(f"[Erreur fetch_all_matches] {exc}", flush=True)
        return

    if not matches:
        print("[Info] Aucun match récupéré sur 48h.", flush=True)
        save_api_quota_telemetry(existing_predictions, 0, [], calibration_metrics)
        return

    synced = 0
    locked_live_or_ft = 0
    synced_payloads: List[Dict] = []
    for m in matches:
        try:
            fid = int(m["fixture_id"])
            label = f"{m['home_team']} vs {m['away_team']}"
            prev_payload = existing_predictions.get(fid)

            if m.get("status_short") in ("LIVE", "FT"):
                payload = build_frozen_live_or_ft_payload(m, prev_payload)
                locked_live_or_ft += 1
elif isinstance(prev_payload, dict) and prev_payload.get("refined_locked"):
                # Pronostic déjà affiné et figé : on ne recalcule plus rien avant le coup d'envoi
                payload = dict(prev_payload)
                payload["status_short"] = m.get("status_short", "NS")
                if not payload.get("pre_refinement_summary") and payload.get("bettor_summary"):
                    payload["pre_refinement_summary"] = payload.get("bettor_summary")
                locked_live_or_ft += 1
            else:
                if isinstance(prev_payload, dict) and prev_payload.get("bettor_summary"):
                    m["_prev_bettor_summary"] = prev_payload.get("pre_refinement_summary") or prev_payload.get("bettor_summary")
                payload = compute_basic_payload(m, model_weight=active_model_weight, elo_ratings=elo_ratings, market_biases=adaptive_biases, calibration_gamma=active_gamma)

            payload["fixture_id"] = fid
            if upsert_prediction_to_supabase(fid, label, payload):
                synced += 1
                synced_payloads.append(payload)
        except Exception as exc:
            print(f"[Erreur match {m.get('fixture_id')}] {exc}", flush=True)

    sync_daily_combos_to_supabase(existing_predictions, synced_payloads)
    save_api_quota_telemetry(existing_predictions, synced, synced_payloads, calibration_metrics)

    print(
        f"[Terminé] {synced}/{len(matches)} match(s) synchronisés en {round(time.time() - t0, 1)}s "
        f"({locked_live_or_ft} pronostic(s) d'avant-match figés LIVE/FT | "
        f"Gemini calls: {API_USAGE_STATS['gemini_calls']} [cache: {API_USAGE_STATS['gemini_cache_hits']}] | "
        f"Odds calls: {API_USAGE_STATS['odds_api_calls']} [cache: {API_USAGE_STATS['odds_cache_hits']}] | "
        f"API-Football calls: {API_FOOTBALL_QUOTA['used_this_run']} [+{API_FOOTBALL_QUOTA['matches_enriched']} 2.5])",
        flush=True,
    )


if __name__ == "__main__":
    main()
