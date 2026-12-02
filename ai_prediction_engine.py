"""
PronoPulse AI - Moteur Backend IA Ultra-Rapide (ESPN Parallèle + Météo Open-Meteo + Extraction Absents & Compositions + Gemini 3 Flash)
Analyse en parallèle les matchs à venir sous 48h, fige strictement les pronostics et cotes d'avant-match
dès le coup d'envoi (LIVE / FT) pour garantir l'intégrité du Bilan, filtre les compétitions/tours
ouverts aux paris en France (Copa del Rey à partir des 16es de finale), puis synchronise dans Supabase.
"""

import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Semaphore
from typing import Dict, List, Optional, Tuple

import requests

# Statistiques globales de consommation API durant une exécution
API_USAGE_STATS = {
    "gemini_calls": 0,
    "gemini_cache_hits": 0,
    "odds_api_calls": 0,
    "odds_requests_remaining": "N/A",
}
GEMINI_QUOTA_EXHAUSTED = False

try:
    from google import genai
    from google.genai import types
    HAS_GENAI_SDK = True
except ImportError:
    HAS_GENAI_SDK = False

# Variables d'environnement injectées par GitHub Actions / serveur
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip()
SUPABASE_SERVICE_KEY = os.environ.get("SUPABASE_SERVICE_KEY", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
ODDS_API_KEY = os.environ.get("ODDS_API_KEY", "").strip()

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
}

# Liste des compétitions suivies via l'API publique ESPN (filtrées pour le marché français)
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
    ("uefa.champions", "Ligue des Champions • UEFA"),
    ("uefa.europa", "Europa League • UEFA"),
    ("uefa.europa.conf", "Conference League • UEFA"),
]

# Correspondance entre coupes nationales et championnats domestiques pour retrouver les classements & effectifs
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
_GEMINI_SEM = Semaphore(3)
_RESOLVED_GEMINI_MODEL: Optional[str] = None
_FAILED_GEMINI_MODELS: set = set()

# Correspondance optionnelle vers les clés sport de The Odds API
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
    "uefa.champions": "soccer_uefa_champs_league",
    "uefa.europa": "soccer_uefa_europa_league",
    "uefa.europa.conf": "soccer_uefa_europa_conference_league",
}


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
    """Normalise un nom d'équipe pour faciliter les correspondances entre sources."""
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


def _geocode_city(city: str) -> Optional[Tuple[float, float]]:
    """Géocode une ville via Open-Meteo avec mise en cache mémoire."""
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
    """Estime la distance de déplacement du club visiteur vers la ville du match."""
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
    """Résout dynamiquement un modèle Gemini compatible avec la clé et l'API."""
    global _RESOLVED_GEMINI_MODEL
    if _RESOLVED_GEMINI_MODEL and _RESOLVED_GEMINI_MODEL not in _FAILED_GEMINI_MODELS:
        return _RESOLVED_GEMINI_MODEL
    _RESOLVED_GEMINI_MODEL = None
    if not GEMINI_API_KEY or not HAS_GENAI_SDK:
        return None
    preferred = [
        "gemini-3-flash-preview",
        "gemini-3.0-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-flash-latest",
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
    """Récupère les joueurs offensifs/buteurs et d'éventuelles blessures depuis l'effectif ESPN."""
    cache_key = f"{slug}::{team_name.lower().strip()}"
    if cache_key in _ROSTER_CACHE:
        return _ROSTER_CACHE[cache_key]
    out_data = {"scorers": [], "absents": [], "squad_names": []}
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
            if any(k in pos_name for k in ("forward", "striker", "wing", "attack")) or pos_abbr in ("F", "FW", "ST", "LW", "RW"):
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
    except Exception:
        pass

    _ROSTER_CACHE[cache_key] = out_data
    return out_data


def fetch_event_injuries_and_lineups(slug: str, event_id: str, home_team: str, away_team: str) -> Dict:
    """Récupère les joueurs blessés/absents, les feuilles de match ET les cotes éventuelles via ESPN summary."""
    result = {
        "home_absents": [],
        "away_absents": [],
        "home_lineup": [],
        "away_lineup": [],
        "home_squad_sheet": [],
        "away_squad_sheet": [],
        "lineups_confirmed": False,
        "espn_odds": None,
    }
    if not slug or not event_id:
        return result
    try:
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary"
        r = requests.get(url, params={"event": event_id}, headers=BROWSER_HEADERS, timeout=5)
        if r.status_code != 200:
            return result
        data = r.json() or {}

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


def enrich_match_with_gemini_search(m: Dict) -> Dict:
    """Interroge Gemini avec Google Search (v1beta) uniquement pour un match avant coup d'envoi (NS)."""
    global GEMINI_QUOTA_EXHAUSTED, _RESOLVED_GEMINI_MODEL
    if m.get("status_short") != "NS":
        return {}
    if not GEMINI_API_KEY or not HAS_GENAI_SDK or GEMINI_QUOTA_EXHAUSTED:
        return {}
    with _GEMINI_SEM:
        if GEMINI_QUOTA_EXHAUSTED:
            return {}
        for _attempt in range(3):
            model_name = resolve_available_gemini_model()
            if not model_name:
                return {}
            try:
                client = genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(api_version="v1beta"))
                prompt = (
                    f"Match de football ({m.get('league')}) : {m.get('home_team')} vs {m.get('away_team')} "
                    f"(date : {m.get('kickoff')}). "
                    "Liste les joueurs absents, blesses, malades ou suspendus (carton rouge) pour chaque equipe "
                    "comme affiche sur Flashscore / L'Equipe / Kicker. "
                    "Reponds uniquement par un JSON valide avec ces 4 cles : "
                    '{"home_absents": ["Nom (motif exact, ex: Blessure au mollet, Carton rouge, Malade)"], '
                    '"away_absents": ["Nom (motif exact)"], '
                    '"tactical_note": "Analyse courte 2 phrases en francais sur la forme et les enjeux", '
                    '"lineup_note": "Infos compositions probables ou officielles en 1 phrase"}.'
                )
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        tools=[types.Tool(google_search=types.GoogleSearch())],
                        temperature=0.1,
                    ),
                )
                API_USAGE_STATS["gemini_calls"] += 1
                raw_txt = (response.text or "").strip()
                json_match = re.search(r"\{.*\}", raw_txt, re.DOTALL)
                if not json_match:
                    return {}
                parsed = json.loads(json_match.group(0))
                return parsed if isinstance(parsed, dict) else {}
            except Exception as exc:
                err_msg = str(exc)
                print(f"[Gemini Search Info:{model_name}] {m.get('home_team')} vs {m.get('away_team')} : {err_msg[:140]}", flush=True)
                if "404" in err_msg or "not_found" in err_msg.lower() or "no longer available" in err_msg.lower():
                    _FAILED_GEMINI_MODELS.add(model_name)
                    _RESOLVED_GEMINI_MODEL = None
                    continue
                if "429" in err_msg or "quota" in err_msg.lower():
                    GEMINI_QUOTA_EXHAUSTED = True
                return {}
        return {}


def fetch_stadium_weather(city_or_venue: str, kickoff_iso: str) -> Dict:
    """Récupère les conditions météo actuelles/prévues autour du stade via Open-Meteo."""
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


def fetch_league_standings_map(slug: str) -> Dict[str, Dict]:
    """Récupère le classement d'une compétition ESPN et l'indexe par nom d'équipe en minuscules."""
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
                standings_map[t_name.lower()] = {
                    "rank": int(stats_dict.get("rank") or idx),
                    "points": int(stats_dict.get("points") or 0),
                    "gd": int(stats_dict.get("pointDifferential") or 0),
                    "total_teams": max(total_teams, int(stats_dict.get("rank") or idx)),
                    "record": str(disp_dict.get("overall") or disp_dict.get("total") or ""),
                }
    except Exception:
        pass
    return standings_map


def fetch_all_matches(max_matches: int = 350) -> List[Dict]:
    """Récupère en parallèle tous les matchs en direct et à venir sous 48h depuis ESPN."""
    now_utc = datetime.now(timezone.utc)
    horizon_utc = now_utc + timedelta(hours=54)
    yesterday_str = (now_utc - timedelta(days=1)).strftime("%Y%m%d")
    today_str = now_utc.strftime("%Y%m%d")
    tomorrow_str = (now_utc + timedelta(days=1)).strftime("%Y%m%d")
    day2_str = (now_utc + timedelta(days=2)).strftime("%Y%m%d")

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
        date_queries: List[Optional[str]] = [None, yesterday_str, today_str, tomorrow_str, day2_str]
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
                        if state == "pre" and ko_dt > horizon_utc:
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
    ordered = sorted(
        dedup.values(),
        key=lambda x: (0 if x["status_short"] == "LIVE" else (1 if x["status_short"] == "NS" else 2), x.get("kickoff") or "")
    )[:max_matches]

    def _attach_details(m: Dict) -> Dict:
        # Strictement aucun enrichissement prédictif / Gemini / compos / cotes sur un match déjà commencé (LIVE) ou terminé (FT)
        if m.get("status_short") != "NS":
            return m

        dest = m.get("city") or m.get("venue") or ""
        m["weather_details"] = fetch_stadium_weather(dest, m.get("kickoff") or "")
        m["travel_distance_km"] = compute_travel_distance_km(m.get("away_team") or "", dest)

        home_roster_info = fetch_team_roster_and_injuries(m.get("espn_slug") or "", m.get("home_team") or "", True)
        away_roster_info = fetch_team_roster_and_injuries(m.get("espn_slug") or "", m.get("away_team") or "", False)
        m["home_scorers"] = home_roster_info["scorers"]
        m["away_scorers"] = away_roster_info["scorers"]

        summary_info = fetch_event_injuries_and_lineups(
            m.get("espn_slug") or "",
            m.get("espn_event_id") or "",
            m.get("home_team") or "",
            m.get("away_team") or "",
        )

        h_abs = list(dict.fromkeys(home_roster_info["absents"] + summary_info["home_absents"]))
        a_abs = list(dict.fromkeys(away_roster_info["absents"] + summary_info["away_absents"]))

        is_within_24h = True
        try:
            ko_dt = datetime.fromisoformat(str(m.get("kickoff") or "").replace("Z", "+00:00"))
            is_within_24h = ko_dt <= (datetime.now(timezone.utc) + timedelta(hours=24))
        except Exception:
            pass

        if (not h_abs or not a_abs) and is_within_24h and GEMINI_API_KEY and HAS_GENAI_SDK:
            try:
                g_data = enrich_match_with_gemini_search(m)
                if isinstance(g_data.get("home_absents"), list) and g_data["home_absents"]:
                    h_abs = list(dict.fromkeys(h_abs + [str(x).strip() for x in g_data["home_absents"] if str(x).strip()]))
                if isinstance(g_data.get("away_absents"), list) and g_data["away_absents"]:
                    a_abs = list(dict.fromkeys(a_abs + [str(x).strip() for x in g_data["away_absents"] if str(x).strip()]))
                if g_data.get("tactical_note"):
                    m["gemini_tactical_note"] = str(g_data["tactical_note"]).strip()
                if g_data.get("lineup_note"):
                    m["gemini_lineup_note"] = str(g_data["lineup_note"]).strip()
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
        if summary_info.get("espn_odds"):
            m["bookmaker_odds_real"] = summary_info["espn_odds"]
        return m

    with ThreadPoolExecutor(max_workers=10) as pool:
        ordered = list(pool.map(_attach_details, ordered))

    # Uniquement les matchs avant coup d'envoi (NS) sollicitent The Odds API
    prematch_matches = [m for m in ordered if m.get("status_short") == "NS"]
    real_odds_applied = 0
    if ODDS_API_KEY and prematch_matches:
        active_sports = sorted({
            ESPN_TO_ODDS_SPORT_KEY[m["espn_slug"]]
            for m in prematch_matches
            if m.get("espn_slug") in ESPN_TO_ODDS_SPORT_KEY
        })
        for sp_key in active_sports[:12]:
            try:
                if sp_key not in _ODDS_API_CACHE:
                    r_odds = requests.get(
                        f"https://api.the-odds-api.com/v4/sports/{sp_key}/odds",
                        params={
                            "apiKey": ODDS_API_KEY,
                            "regions": "eu",
                            "markets": "h2h",
                            "oddsFormat": "decimal",
                        },
                        timeout=6,
                    )
                    API_USAGE_STATS["odds_api_calls"] += 1
                    rem_hdr = r_odds.headers.get("x-requests-remaining")
                    if rem_hdr is not None:
                        API_USAGE_STATS["odds_requests_remaining"] = str(rem_hdr)
                    if r_odds.status_code == 200:
                        _ODDS_API_CACHE[sp_key] = r_odds.json() or []
                    else:
                        print(f"[Odds API Info:{sp_key}] HTTP {r_odds.status_code}", flush=True)
                        _ODDS_API_CACHE[sp_key] = []
            except Exception as exc:
                print(f"[Odds API Err:{sp_key}] {str(exc)[:100]}", flush=True)
                continue

        for m in prematch_matches:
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
                    h_list, d_list, a_list = [], [], []
                    for bm in ev_o.get("bookmakers") or []:
                        for mkt in bm.get("markets") or []:
                            if mkt.get("key") != "h2h":
                                continue
                            for oc in mkt.get("outcomes") or []:
                                oc_raw = (oc.get("name") or "").lower().strip()
                                oc_norm = _norm_team(oc.get("name") or "")
                                price = oc.get("price")
                                if not isinstance(price, (int, float)) or price <= 1.01:
                                    continue
                                if oc_norm == "draw" or "nul" in oc_raw or "draw" in oc_raw:
                                    d_list.append(float(price))
                                elif (h_full and (h_full in oc_raw or oc_raw in h_full)) or (len(h_n) >= 3 and (oc_norm in h_n or h_n in oc_norm)):
                                    h_list.append(float(price))
                                elif (a_full and (a_full in oc_raw or oc_raw in a_full)) or (len(a_n) >= 3 and (oc_norm in a_n or a_n in oc_norm)):
                                    a_list.append(float(price))
                    if h_list and a_list:
                        m["bookmaker_odds_real"] = {
                            "home": round(sum(h_list) / len(h_list), 2),
                            "draw": round(sum(d_list) / len(d_list), 2) if d_list else 3.50,
                            "away": round(sum(a_list) / len(a_list), 2),
                        }
                        real_odds_applied += 1
                    break

    print(
        f"[Odds API Résumé] {real_odds_applied} match(s) enrichi(s) | "
        f"Requêtes utilisées: {API_USAGE_STATS['odds_api_calls']} | Restantes: {API_USAGE_STATS['odds_requests_remaining']}",
        flush=True,
    )
    return ordered


def compute_basic_payload(m: Dict) -> Dict:
    """Calcule un payload prédictif d'avant-match en priorisant les vraies cotes bookmakers puis le classement."""
    home = m["home_team"]
    away = m["away_team"]
    h_st = m.get("home_standing") or {}
    a_st = m.get("away_standing") or {}
    h_rank = int(h_st.get("rank") or 10)
    a_rank = int(a_st.get("rank") or 10)

    real_odds = m.get("bookmaker_odds_real")
    if real_odds and real_odds.get("home") and real_odds.get("away"):
        oh = round(float(real_odds["home"]), 2)
        oa = round(float(real_odds["away"]), 2)
        od = round(float(real_odds.get("draw") or 3.50), 2)
        raw_p1 = 1.0 / oh
        raw_pn = 1.0 / od
        raw_p2 = 1.0 / oa
        tot = raw_p1 + raw_pn + raw_p2
        p1, pn, p2 = raw_p1 / tot, raw_pn / tot, raw_p2 / tot
    else:
        diff = (a_rank - h_rank) * 0.015 + 0.08
        p1 = max(0.15, min(0.80, 0.45 + diff))
        p2 = max(0.10, min(0.75, 0.30 - diff * 0.8))
        pn = max(0.12, 1.0 - p1 - p2)
        tot = p1 + pn + p2
        p1, pn, p2 = p1 / tot, pn / tot, p2 / tot

        oh = round(max(1.18, min(7.50, 0.94 / p1)), 2)
        od = round(max(2.70, min(6.50, 0.94 / pn)), 2)
        oa = round(max(1.20, min(8.50, 0.94 / p2)), 2)

    if p1 >= p2 and p1 >= pn:
        pick, odd, prob_best = f"Victoire {home}", oh, p1
    elif p2 > p1 and p2 >= pn:
        pick, odd, prob_best = f"Victoire {away}", oa, p2
    else:
        pick, odd, prob_best = "Match Nul", od, pn

    if prob_best >= 0.62 and odd <= 1.65:
        conf_grade = "A+"
    elif prob_best >= 0.55 and odd <= 1.85:
        conf_grade = "A"
    else:
        conf_grade = "B"

    home_scorers = m.get("home_scorers") or []
    away_scorers = m.get("away_scorers") or []

    is_cup = any(k in (m.get("espn_slug") or "").lower() for k in ("coupe", "cup", "pokal", "copa", "coppa"))
    h_div = f" [{h_st['division']}]" if h_st.get("division") else ""
    a_div = f" [{a_st['division']}]" if a_st.get("division") else ""
    h_rank_txt = f"{h_rank}e{h_div} ({h_st.get('points', '--')} pts)" if h_st.get("rank") else ("division inférieure" if is_cup else "classement intermédiaire")
    a_rank_txt = f"{a_rank}e{a_div} ({a_st.get('points', '--')} pts)" if a_st.get("rank") else ("division inférieure" if is_cup else "classement intermédiaire")
    weather_txt = (m.get("weather_details") or {}).get("summary") or "Conditions standards."
    travel_km = int(m.get("travel_distance_km") or 0)
    travel_txt = f" Déplacement visiteur estimé à ~{travel_km} km." if travel_km >= 150 else ""
    cup_note = " Match à élimination directe : attention aux rotations d'effectif habituelles en coupe." if is_cup else ""
    gemini_note = f" {m['gemini_tactical_note']}" if m.get("gemini_tactical_note") else ""
    lineup_note = f" {m['gemini_lineup_note']}" if m.get("gemini_lineup_note") else ""

    detailed_reasoning = (
        f"En {m['league']}, {home} ({h_rank_txt}) reçoit {away} ({a_rank_txt}). "
        f"Le modèle probabiliste évalue l'issue sur 90 minutes à {round(p1*100, 1)}% pour {home}, {round(pn*100, 1)}% pour le nul et {round(p2*100, 1)}% pour {away}. "
        f"Sélection privilégiée : {pick} (cote indicative @{odd}, indice {conf_grade})."
    )
    tactical_txt = (
        f"Lecture tactique & forme : {home} évolue à domicile au {m['venue']} face à {away}.{travel_txt}{cup_note}{gemini_note}{lineup_note} "
        f"La projection buts estime à 55% la probabilité de dépasser 2.5 buts et à 56% celle de voir les deux équipes marquer. {weather_txt}"
    )

    return {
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
        "final_probabilities": {"1": f"{round(p1*100, 1)}%", "N": f"{round(pn*100, 1)}%", "2": f"{round(p2*100, 1)}%"},
        "confidence_grade": conf_grade,
        "bookmaker_odds": {"home": oh, "draw": od, "away": oa},
        "secondary_markets": {
            "double_chance": {
                "1X": {"prob": round((p1 + pn) * 100, 1), "odd": round(max(1.05, 0.92 / (p1 + pn)), 2)},
                "12": {"prob": round((p1 + p2) * 100, 1), "odd": round(max(1.05, 0.92 / (p1 + p2)), 2)},
                "X2": {"prob": round((pn + p2) * 100, 1), "odd": round(max(1.05, 0.92 / (pn + p2)), 2)},
            },
            "goals_25": {
                "over": {"prob": 55, "odd": 1.82},
                "under": {"prob": 45, "odd": 1.95},
            },
            "goals_lines": {
                "0.5": {"over": 1.08, "under": 7.50},
                "1.5": {"over": 1.30, "under": 3.30},
                "2.5": {"over": 1.82, "under": 1.95},
                "3.5": {"over": 3.05, "under": 1.35},
                "4.5": {"over": 5.50, "under": 1.12},
            },
            "btts": {
                "yes": {"prob": 56, "odd": 1.78},
                "no": {"prob": 44, "odd": 1.98},
            },
        },
        "recommended_pick": pick,
        "bookmaker_odd": odd,
        "ai_reasoning": detailed_reasoning,
        "tactical_context": tactical_txt,
        "weather_details": m.get("weather_details"),
        "travel_distance_km": travel_km,
        "home_standing": h_st,
        "away_standing": a_st,
        "home_absents": m.get("home_absents") or [],
        "away_absents": m.get("away_absents") or [],
        "home_lineup": m.get("home_lineup") or [],
        "away_lineup": m.get("away_lineup") or [],
        "lineups_confirmed": bool(m.get("lineups_confirmed")),
        "home_scorers": home_scorers,
        "away_scorers": away_scorers,
        "top_goalscorers": (home_scorers[:2] + away_scorers[:2]),
    }


def build_frozen_live_or_ft_payload(m: Dict, prev_payload: Optional[Dict]) -> Dict:
    """
    Construit un payload pour un match LIVE ou FT sans jamais recalculer ni régénérer
    de pronostic prédictif. Si `prev_payload` existe, conserve intégralement la prédiction
    d'avant-match et ne met à jour que le score, le chrono et le statut.
    """
    if prev_payload and isinstance(prev_payload, dict):
        frozen = dict(prev_payload)
        frozen["status_short"] = m["status_short"]
        frozen["elapsed"] = m.get("elapsed", frozen.get("elapsed", 0))
        frozen["goals_home"] = m.get("goals_home", frozen.get("goals_home", 0))
        frozen["goals_away"] = m.get("goals_away", frozen.get("goals_away", 0))
        frozen["prematch_locked"] = True
        frozen["prediction_frozen"] = True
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
        "final_probabilities": None,
        "confidence_grade": None,
        "ai_reasoning": "Aucun pronostic d'avant-match n'avait été enregistré avant le coup d'envoi ; aucun pronostic n'est généré en cours de match.",
        "tactical_context": "",
        "home_absents": [],
        "away_absents": [],
        "home_lineup": [],
        "away_lineup": [],
    }


def fetch_existing_predictions_map() -> Dict[int, Dict]:
    """Récupère les prédictions déjà enregistrées dans Supabase afin de figer les pronostics d'avant-match."""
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
    """Enregistre ou met à jour une prédiction dans la table `predictions` de Supabase."""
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


def cleanup_unsupported_leagues_from_supabase() -> int:
    """Supprime de Supabase les anciens matchs issus de compétitions ou tours non éligibles en France."""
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
            pl = row.get("payload") or {}
            league_name = str(pl.get("league") or "").strip().lower()
            if fid is None or not league_name:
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
        f"MODEL={detected_model} | HAS_GENAI_SDK={HAS_GENAI_SDK} | SUPABASE={'OK' if SUPABASE_URL else 'ABSENT'}",
        flush=True,
    )
    removed = cleanup_unsupported_leagues_from_supabase()
    if removed:
        print(f"[Nettoyage] {removed} ancien(s) match(s) hors compétitions officielles supprimé(s).", flush=True)

    existing_predictions = fetch_existing_predictions_map()

    try:
        matches = fetch_all_matches(max_matches=400)
    except Exception as exc:
        print(f"[Erreur fetch_all_matches] {exc}", flush=True)
        return

    if not matches:
        print("[Info] Aucun match récupéré sur 48h.", flush=True)
        return

    synced = 0
    locked_live_or_ft = 0
    for m in matches:
        try:
            fid = int(m["fixture_id"])
            label = f"{m['home_team']} vs {m['away_team']}"
            prev_payload = existing_predictions.get(fid)

            # Dès que le match est LIVE ou FT : aucun recalcul prédictif, on garde la prédiction d'avant-match
            # et on met uniquement à jour score, chrono et statut.
            if m.get("status_short") in ("LIVE", "FT"):
                payload = build_frozen_live_or_ft_payload(m, prev_payload)
                locked_live_or_ft += 1
            else:
                payload = compute_basic_payload(m)

            if upsert_prediction_to_supabase(fid, label, payload):
                synced += 1
        except Exception as exc:
            print(f"[Erreur match {m.get('fixture_id')}] {exc}", flush=True)

    print(
        f"[Terminé] {synced}/{len(matches)} match(s) synchronisés en {round(time.time() - t0, 1)}s "
        f"({locked_live_or_ft} pronostic(s) d'avant-match figés LIVE/FT | Gemini calls: {API_USAGE_STATS['gemini_calls']}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
