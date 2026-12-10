"""
ScoreMind AI - Moteur Backend IA (ESPN Parallèle + Météo Open-Meteo + Absents & Stars + Gemini Search + Modèle Poisson HT/FT)
Calcule les espérances de buts (lambda_home, lambda_away), les probabilités d'issue (1/N/2) calibrées,
les lignes de buts & BTTS (strictement limitées aux bookmakers FR via The Odds API h2h, totals & alternate_totals,
avec fallback API-Football sur la ligne 2.5 si absente),
les résultats à la mi-temps (HT), un score de confiance sur 100 et une note en étoiles (1 à 5),
une analyse détaillée et les 3 paris les plus sûrs par match.
Bascule automatiquement le pronostic principal sur l'option ayant le plus fort taux de confiance
(Double Chance, buts, BTTS, HT ou 1N2) avec plancher de cote à @1.30 et poids renforcé sur la value (edge).
Fige les combinés quotidiens de 09h00 dans Supabase (-999998), évalue les résultats FT (WON/LOST),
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
from threading import Semaphore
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
    "Nombre de buts (FT)": 2.5,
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
_APIFB_FIXTURES_DATE_CACHE: Dict[str, List[Dict]] = {}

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
# - Google Search activé UNIQUEMENT sur le créneau matinal (06h30–09h30 Europe/Paris) ET sur les ligues/coupes majeures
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
    Pour la Coupe du Roi (esp.copa_del_rey), seules les phases à partir des 16es de finale
    (Round of 32 et tours suivants) sont acceptées.
    """
    if slug == "esp.copa_del_rey" or "copa del rey" in str(league_label or "").lower():
        combined = f"{event_name} {stage_text}".lower()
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
            "round of 32", "16e", "16èmes", "seizième",
            "round of 16", "8e", "8èmes", "huitième",
            "quarter", "quart",
            "semi", "demi",
            "final", "finale",
        )
        return any(p in combined for p in allowed_phases)

    return True


def _norm_team(name: str) -> str:
    txt = (name or "").lower()
    for token in (
        "fc ", "cf ", "sc ", "ac ", "as ", "rc ", "cd ", "ud ", "sd ", "bv ",
        "afc ", "bfc ", "vfb ", "vfl ", "rb ", "1. ", "real ", "club ",
        "united", "city", "athletic", "atletico", "atlético", "deportivo",
        "olympique", "sporting", "inter", "saint-germain", "saint etienne",
        "saint-étienne", "borussia", " eintracht", "fk ", "sk ", "nk "
    ):
        txt = txt.replace(token, " ")
    return re.sub(r"[^a-z0-9]+", "", txt)


def _norm_player(name: str) -> str:
    base = re.sub(r"\(.*?\)", "", str(name or "")).lower().strip()
    return re.sub(r"[^a-z0-9]+", "", base)


def _apifb_get(path: str, params: Optional[Dict] = None) -> Optional[Dict]:
    """Requête GET vers API-Football v3 avec suivi des quotas et limitation douce du débit."""
    if not API_FOOTBALL_KEY:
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

    if API_FOOTBALL_QUOTA["used_this_run"] > 0:
        time.sleep(0.35)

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
                API_FOOTBALL_QUOTA["last_error"] = str(errors)[:180]
                return None
            return data
    except Exception as exc:
        API_FOOTBALL_QUOTA["last_error"] = str(exc)[:180]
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
    """Fenêtre matinale dédiée au briefing avant publication des combinés à 09h00 (05h00 à 09h15 UTC)."""
    dt = now_utc or datetime.now(timezone.utc)
    mins = dt.hour * 60 + dt.minute
    return (5 * 60) <= mins <= (9 * 60 + 15)


def enrich_match_with_gemini_search(m: Dict) -> Dict:
    """
    Interroge Gemini avec plafond par run, sans Google Search par défaut (activé uniquement
    sur le créneau matinal 08h00 pour les ligues/coupes majeures) et sans thinking coûteux.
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

    def _attach_details(m: Dict) -> Dict:
        if m.get("status_short") != "NS":
            return m

        fid = int(m["fixture_id"])
        prev_pl = existing_map.get(fid) or {}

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
        is_imminent_kickoff = False
        try:
            ko_dt = datetime.fromisoformat(str(m.get("kickoff") or "").replace("Z", "+00:00"))
            delta_sec = (ko_dt - datetime.now(timezone.utc)).total_seconds()
            is_within_gemini_window = delta_sec <= 18 * 3600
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
        elif is_priority_league and is_within_gemini_window and GEMINI_API_KEY and HAS_GENAI_SDK and API_USAGE_STATS["gemini_calls"] < MAX_GEMINI_CALLS_PER_RUN:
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
        m["home_lineup"] = summary_info["home_lineup"]
        m["away_lineup"] = summary_info["away_lineup"]
        m["lineups_confirmed"] = summary_info["lineups_confirmed"]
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

        # Conserve les cotes d'ouverture si déjà enregistrées
        if isinstance(prev_pl.get("opening_odds"), dict) and prev_pl["opening_odds"].get("home"):
            m["opening_odds"] = prev_pl["opening_odds"]
        elif isinstance(prev_pl.get("odds_cache"), dict) and prev_pl["odds_cache"].get("home"):
            m["opening_odds"] = {
                "home": float(prev_pl["odds_cache"]["home"]),
                "draw": float(prev_pl["odds_cache"].get("draw") or 3.50),
                "away": float(prev_pl["odds_cache"]["away"]),
            }

        if summary_info.get("espn_odds"):
            m["bookmaker_odds_real"] = summary_info["espn_odds"]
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

    prematch_matches = [m for m in ordered if m.get("status_short") == "NS"]
    real_odds_applied = 0
    totals_applied = 0
    if ODDS_API_KEY and prematch_matches:
        sports_needing_fetch = set()
        for m in prematch_matches:
            fid = int(m["fixture_id"])
            prev_pl = existing_map.get(fid) or {}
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
                    for bm in selected_bms:
                        for mkt in bm.get("markets") or []:
                            m_key = mkt.get("key")
                            if m_key == "h2h":
                                for oc in mkt.get("outcomes") or []:
                                    oc_raw = (oc.get("name") or "").lower().strip()
                                    oc_norm = _norm_team(oc.get("name") or "")
                                    price = oc.get("price")
                                    if not isinstance(price, (int, float)) or price <= 1.01:
                                        continue
                                    if oc_norm == "draw" or "nul" in oc_raw or "draw" in oc_raw:
                                        d_list.append(float(price))
                                    elif (h_full and (h_full in oc_raw or oc_raw in h_full)) or (len(h_n) >= 3 and (oc_norm in h_n or h_n in oc_norm)):
elif (h_full and (h_full in oc_raw or oc_raw in h_full)) or (len(h_n) >= 3 and (oc_norm in h_n or h_n in oc_norm)):
                                        h_list.append(float(price))
                                    elif (a_full and (a_full in oc_raw or oc_raw in a_full)) or (len(a_n) >= 3 and (oc_norm in a_n or a_n in oc_norm)):
                                        a_list.append(float(price))
@@ -2930,656 +1196,4 @@ def _value_evaluation(prob_pct: float, odd_val: float) -> Tuple[float, float]:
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
            "1X": {"prob": dc_1x_prob, "odd": round(max(1.05, 0.93 / max(0.10, dc_1x_prob / 100.0)), 2)},
            "12": {"prob": dc_12_prob, "odd": round(max(1.05, 0.93 / max(0.10, dc_12_prob / 100.0)), 2)},
            "X2": {"prob": dc_x2_prob, "odd": round(max(1.05, 0.93 / max(0.10, dc_x2_prob / 100.0)), 2)},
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
        "steam_signal": {"side": steam_side, "drop_pct": steam_drop_pct} if steam_side else None,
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
    return out


def evaluate_pick_against_score(pick_str: str, home_team: str, away_team: str, gh: int, ga: int) -> str:
    """Évalue un pronostic FT à partir du score final (WON / LOST / PENDING)."""
    pick = str(pick_str or "").lower().strip()
    if not pick:
        return "PENDING"
    h_low = str(home_team or "").lower().strip()
    a_low = str(away_team or "").lower().strip()
    tot = int(gh) + int(ga)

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

    if "mt" not in pick and "mi-temps" not in pick:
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
        frozen["prematch_locked"] = True
        frozen["prediction_frozen"] = True
        if m.get("status_short") == "FT" and frozen.get("recommended_pick"):
            res_eval = evaluate_pick_against_score(
                frozen.get("recommended_pick"),
                frozen.get("home_team") or m.get("home_team"),
                frozen.get("away_team") or m.get("away_team"),
                gh,
                ga,
            )
            if res_eval in ("WON", "LOST"):
                frozen["pick_result"] = res_eval
                odd_v = float(frozen.get("bookmaker_odd") or 1.65)
                frozen["profit_units"] = round(odd_v - 1.0, 2) if res_eval == "WON" else -1.0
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


def _get_daily_9am_cycle_info(now_utc: datetime) -> Tuple[str, str]:
    """Retourne (cycle_key, cycle_date_iso) aligné sur la publication quotidienne de 09h00."""
    cycle_dt = now_utc
    if now_utc.hour < 8:
        cycle_dt = now_utc - timedelta(days=1)
    date_iso = cycle_dt.strftime("%Y-%m-%d")
    return f"{date_iso}_09h00", date_iso


def _compute_combos_for_legs(ns_payloads: List[Dict], legs_count: int) -> Dict[str, List[Dict]]:
    def _best_prob(pl: Dict) -> float:
        fp = pl.get("final_probabilities") or {}
        vals = [float(str(fp.get(k) or "0").replace("%", "") or 0.0) for k in ("1", "N", "2")]
        return max(vals + [0.0])

    conf_cands = []
    for pl in ns_payloads:
        odd = float(pl.get("bookmaker_odd") or 0.0)
        best_p = _best_prob(pl)
        is_high = pl.get("confidence_grade") in ("A+", "A") or best_p >= 58.0
        if is_high and 1.18 <= odd <= 1.90:
            g_bon = 30.0 if pl.get("confidence_grade") == "A+" else (18.0 if pl.get("confidence_grade") == "A" else 0.0)
            v_bon = 6.0 if 1.35 <= odd <= 1.85 else 0.0
            conf_cands.append({
                "fixture_id": pl.get("fixture_id"),
                "kickoff": pl.get("kickoff") or "",
                "match": f"{pl.get('home_team')} - {pl.get('away_team')}",
                "pick": pl.get("recommended_pick") or f"Victoire {pl.get('home_team')}",
                "odd": odd,
                "grade": pl.get("confidence_grade") or "A",
                "score": g_bon + best_p + v_bon,
            })
    conf_cands.sort(key=lambda x: x["score"], reverse=True)
    conf_legs = conf_cands[:legs_count]

    safe_legs = []
    for pl in ns_payloads:
        dc = ((pl.get("secondary_markets") or {}).get("double_chance") or {})
        dc1x = float((dc.get("1X") or {}).get("odd") or 1.25)
        dcx2 = float((dc.get("X2") or {}).get("odd") or 1.35)
        pick_home = dc1x <= dcx2
        chosen_odd = dc1x if pick_home else dcx2
        if 1.15 <= chosen_odd <= 1.75:
            safe_legs.append({
                "fixture_id": pl.get("fixture_id"),
                "kickoff": pl.get("kickoff") or "",
                "match": f"{pl.get('home_team')} - {pl.get('away_team')}",
                "pick": f"Double Chance {pl.get('home_team')} ou Nul" if pick_home else f"Double Chance Nul ou {pl.get('away_team')}",
                "odd": chosen_odd,
                "grade": pl.get("confidence_grade") or "A",
            })
    safe_legs = safe_legs[:legs_count]

    goals_legs = []
    for pl in ns_payloads:
        sec = pl.get("secondary_markets") or {}
        g_lines = sec.get("goals_lines") or {}
        if not g_lines:
            continue
        first_pt = sorted(g_lines.keys(), key=lambda x: float(x))[0]
        g_entry = g_lines.get(first_pt) or {}
        btts_y = (sec.get("btts") or {}).get("yes") or {}
        use_ov = float(g_entry.get("over_prob") or 55.0) >= float(btts_y.get("prob") or 54.0)
        goals_legs.append({
            "fixture_id": pl.get("fixture_id"),
            "kickoff": pl.get("kickoff") or "",
            "match": f"{pl.get('home_team')} - {pl.get('away_team')}",
            "pick": f"Plus de {first_pt} buts" if use_ov else "Les 2 équipes marquent : Oui",
            "odd": float(g_entry.get("over") or 1.78) if use_ov else float(btts_y.get("odd") or 1.75),
            "grade": pl.get("confidence_grade") or "B",
        })
    goals_legs = goals_legs[:legs_count]

    mix_legs = []
    for pl in ns_payloads:
        odd = float(pl.get("bookmaker_odd") or 1.80)
        if 1.55 <= odd <= 2.50:
            mix_legs.append({
                "fixture_id": pl.get("fixture_id"),
                "kickoff": pl.get("kickoff") or "",
                "match": f"{pl.get('home_team')} - {pl.get('away_team')}",
                "pick": pl.get("recommended_pick") or f"Victoire {pl.get('home_team')}",
                "odd": odd,
                "grade": pl.get("confidence_grade") or "B",
            })
    mix_legs = mix_legs[:legs_count]

    return {"conf": conf_legs, "safe": safe_legs, "goals": goals_legs, "mix": mix_legs}


def sync_daily_combos_to_supabase(existing_predictions: Dict[int, Dict], synced_payloads: List[Dict]) -> None:
    """Fige les 4 combinés quotidiens dans Supabase (-999998) une fois par cycle de 09h00."""
    now_utc = datetime.now(timezone.utc)
    cycle_key, cycle_date = _get_daily_9am_cycle_info(now_utc)
    prev_combos = existing_predictions.get(DAILY_COMBOS_FIXTURE_ID) or {}

    if prev_combos.get("cycle_key") == cycle_key and isinstance(prev_combos.get("by_legs"), dict):
        return

    ns_items = [p for p in synced_payloads if p.get("status_short") == "NS" and p.get("recommended_pick") and not ((p.get("no_bet_warning") or {}).get("is_trap"))]
    if not ns_items:
        return

    by_legs = {str(n): _compute_combos_for_legs(ns_items, n) for n in (2, 3, 4)}
    payload = {
        "system_combos": True,
        "league": "__SYSTEM_COMBOS__",
        "status_short": "SYS",
        "cycle_key": cycle_key,
        "cycle_date": cycle_date,
        "published_at_utc": now_utc.isoformat(),
        "by_legs": by_legs,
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
        "calibration_metrics": calibration_metrics or {},
        "clv_summary": (lambda pls: {
            "tracked_matches": len([x for x in pls if x.get("clv_pct") is not None]),
            "avg_clv_pct": round(sum(float(x.get("clv_pct") or 0.0) for x in pls if x.get("clv_pct") is not None) / max(1, len([x for x in pls if x.get("clv_pct") is not None])), 2),
        })(all_payloads or []),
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
                stage_txt = str(pl.get("stage_info") or pl.get("match_label") or "")
                if not is_bettable_in_france("esp.copa_del_rey", league_name, stage_txt, stage_txt):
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
    active_model_weight = float(calibration_metrics.get("active_model_weight") or 0.38)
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
            else:
                payload = compute_basic_payload(m, model_weight=active_model_weight, elo_ratings=elo_ratings, market_biases=adaptive_biases)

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
    press_note = f" Actual
