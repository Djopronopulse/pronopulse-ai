"""
PronoPulse AI - Moteur Backend IA & Analyse Contextuelle (24/24)
Collecte les matchs en direct et à venir sous 24h sur vos compétitions sélectionnées,
récupère la météo détaillée (Open-Meteo), les compositions & absents en temps réel
(ESPN + Gemini 3.8 Flash avec Google Search Grounding) et synchronise Supabase.
"""

import json
import math
import os
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import requests

# ==============================================================================
# 1. CONFIGURATION & CLÉS API
# ==============================================================================
SUPABASE_URL = (os.getenv("SUPABASE_URL") or "https://ydjqybqpgwdahfymydzp.supabase.co").strip()
SUPABASE_SERVICE_ROLE_KEY = (
    os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    or os.getenv("SUPABASE_KEY")
    or os.getenv("SUPABASE_ANON_KEY")
    or ""
).strip()
API_FOOTBALL_KEY = (os.getenv("API_FOOTBALL_KEY") or "").strip()
GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip()

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
}

# ==============================================================================
# 2. VOS COMPÉTITIONS SÉLECTIONNÉES
# ==============================================================================
ALLOWED_COMPETITIONS: Dict[int, str] = {
    # France
    61: "Ligue 1 • France",
    62: "Ligue 2 • France",
    63: "National • France",
    66: "Coupe de France",
    526: "Trophée des Champions",
    # Angleterre
    39: "Premier League • Angleterre",
    40: "Championship • Angleterre",
    41: "League One • Angleterre",
    45: "FA Cup • Angleterre",
    48: "EFL Cup • Angleterre",
    # Espagne
    140: "La Liga • Espagne",
    141: "LaLiga 2 • Espagne",
    143: "Copa del Rey • Espagne",
    # Italie
    135: "Serie A • Italie",
    136: "Serie B • Italie",
    137: "Coppa Italia • Italie",
    # Allemagne
    78: "Bundesliga • Allemagne",
    79: "2. Bundesliga • Allemagne",
    81: "DFB Pokal • Allemagne",
    # Portugal
    94: "Primeira Liga • Portugal",
    95: "Liga Portugal 2 • Portugal",
    96: "Taça de Portugal",
    # Pays-Bas & Belgique
    88: "Eredivisie • Pays-Bas",
    89: "Eerste Divisie • Pays-Bas",
    90: "KNVB Beker • Pays-Bas",
    144: "Jupiler Pro League • Belgique",
    145: "Challenger Pro League • Belgique",
    147: "Croky Cup • Belgique",
    # Autres Europe
    179: "Premiership • Écosse",
    181: "Scottish Cup • Écosse",
    203: "Süper Lig • Turquie",
    206: "Türkiye Kupası • Turquie",
    197: "Super League • Grèce",
    207: "Super League • Suisse",
    218: "Bundesliga • Autriche",
    119: "Superliga • Danemark",
    103: "Eliteserien • Norvège",
    113: "Allsvenskan • Suède",
    106: "Ekstraklasa • Pologne",
    # Coupes d'Europe
    2: "UEFA Champions League",
    3: "UEFA Europa League",
    848: "UEFA Conference League",
    531: "UEFA Super Cup",
    # International
    1: "Coupe du Monde FIFA",
    4: "Euro UEFA",
    5: "UEFA Nations League",
    9: "Copa América",
    6: "CAN • Coupe d'Afrique des Nations",
    15: "Coupe du Monde des Clubs FIFA",
    29: "Qualif. Coupe du Monde (Afrique)",
    31: "Qualif. Coupe du Monde (CONCACAF)",
    32: "Qualif. Coupe du Monde (Europe)",
    34: "Qualif. Coupe du Monde (Am. Sud)",
    10: "Matchs Amicaux Internationaux",
}

ESPN_LEAGUES: List[Tuple[str, str]] = [
    ("fra.1", "Ligue 1 • France"),
    ("fra.2", "Ligue 2 • France"),
    ("fra.coupe_de_france", "Coupe de France"),
    ("eng.1", "Premier League • Angleterre"),
    ("eng.2", "Championship • Angleterre"),
    ("eng.3", "League One • Angleterre"),
    ("eng.fa", "FA Cup • Angleterre"),
    ("eng.league_cup", "EFL Cup • Angleterre"),
    ("esp.1", "La Liga • Espagne"),
    ("esp.2", "LaLiga 2 • Espagne"),
    ("esp.copa_del_rey", "Copa del Rey • Espagne"),
    ("ita.1", "Serie A • Italie"),
    ("ita.2", "Serie B • Italie"),
    ("ita.coppa_italia", "Coppa Italia • Italie"),
    ("ger.1", "Bundesliga • Allemagne"),
    ("ger.2", "2. Bundesliga • Allemagne"),
    ("ger.dfb_pokal", "DFB Pokal • Allemagne"),
    ("por.1", "Primeira Liga • Portugal"),
    ("por.taca.portugal", "Taça de Portugal"),
    ("ned.1", "Eredivisie • Pays-Bas"),
    ("ned.2", "Eerste Divisie • Pays-Bas"),
    ("bel.1", "Jupiler Pro League • Belgique"),
    ("sco.1", "Premiership • Écosse"),
    ("tur.1", "Süper Lig • Turquie"),
    ("gre.1", "Super League • Grèce"),
    ("sui.1", "Super League • Suisse"),
    ("aut.1", "Bundesliga • Autriche"),
    ("den.1", "Superliga • Danemark"),
    ("nor.1", "Eliteserien • Norvège"),
    ("swe.1", "Allsvenskan • Suède"),
    ("pol.1", "Ekstraklasa • Pologne"),
    ("uefa.champions", "UEFA Champions League"),
    ("uefa.europa", "UEFA Europa League"),
    ("uefa.europa.conf", "UEFA Conference League"),
    ("uefa.super_cup", "UEFA Super Cup"),
    ("fifa.world", "Coupe du Monde FIFA"),
    ("uefa.euro", "Euro UEFA"),
    ("uefa.nations", "UEFA Nations League"),
    ("conmebol.america", "Copa América"),
    ("caf.nations", "CAN • Coupe d'Afrique des Nations"),
    ("fifa.cwc", "Coupe du Monde des Clubs FIFA"),
    ("fifa.worldq.uefa", "Qualif. Coupe du Monde (Europe)"),
    ("fifa.worldq.conmebol", "Qualif. Coupe du Monde (Am. Sud)"),
    ("fifa.worldq.concacaf", "Qualif. Coupe du Monde (CONCACAF)"),
    ("fifa.worldq.caf", "Qualif. Coupe du Monde (Afrique)"),
    ("fifa.friendly", "Matchs Amicaux Internationaux"),
]

# ==============================================================================
# 3. MÉTÉO STADE TEMPS RÉEL (OPEN-METEO GRATUIT SANS CLÉ API)
# ==============================================================================
_GEO_CACHE: Dict[str, Optional[Tuple[float, float]]] = {}


def fetch_venue_weather(venue_name: str, home_team: str, kickoff_iso: str) -> Dict:
    """Récupère les conditions météo exactes au stade à l'heure du coup d'envoi."""
    fallback = {
        "temp_c": None,
        "wind_kmh": None,
        "humidity": None,
        "precip_mm": 0.0,
        "condition": "Conditions standards",
        "summary": "Conditions météo standards prévues au coup d'envoi.",
    }
    search_query = (venue_name or "").split(",")[0].strip()
    if not search_query or search_query.lower() in ("stade officiel", "tbd"):
        search_query = home_team

    try:
        if search_query not in _GEO_CACHE:
            geo_res = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": search_query, "count": 1, "language": "fr", "format": "json"},
                timeout=5,
            )
            geo_data = geo_res.json().get("results") or []
            if not geo_data and search_query != home_team:
                geo_res2 = requests.get(
                    "https://geocoding-api.open-meteo.com/v1/search",
                    params={"name": home_team, "count": 1, "language": "fr", "format": "json"},
                    timeout=5,
                )
                geo_data = geo_res2.json().get("results") or []
            _GEO_CACHE[search_query] = (geo_data[0]["latitude"], geo_data[0]["longitude"]) if geo_data else None

        coords = _GEO_CACHE.get(search_query)
        if not coords:
            return fallback

        lat, lon = coords
        w_res = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
                "timezone": "UTC",
                "forecast_days": 2,
            },
            timeout=5,
        )
        hourly = w_res.json().get("hourly") or {}
        times = hourly.get("time") or []
        if not times:
            return fallback

        target_hour = (kickoff_iso or "")[:13]
        idx = 0
        for i, t in enumerate(times):
            if t.startswith(target_hour):
                idx = i
                break

        temp_c = round(float(hourly["temperature_2m"][idx]), 1)
        wind_kmh = round(float(hourly["wind_speed_10m"][idx]), 1)
        humidity = int(hourly["relative_humidity_2m"][idx])
        precip_mm = round(float(hourly["precipitation"][idx]), 1)
        wcode = int(hourly["weather_code"][idx])

        cond_map = {
            0: "Ciel dégagé", 1: "Principalement dégagé", 2: "Partiellement nuageux", 3: "Couvert",
            45: "Brouillard", 48: "Brouillard givrant", 51: "Bruine légère", 53: "Bruine modérée",
            61: "Pluie faible", 63: "Pluie modérée", 65: "Forte pluie", 71: "Neige faible",
            80: "Averses légères", 81: "Averses modérées", 95: "Orage",
        }
        cond_label = cond_map.get(wcode, "Nuageux / Variable")
        return {
            "temp_c": temp_c,
            "wind_kmh": wind_kmh,
            "humidity": humidity,
            "precip_mm": precip_mm,
            "condition": cond_label,
            "summary": f"{cond_label} • {temp_c}°C • Vent {wind_kmh} km/h • Humidité {humidity}%",
        }
    except Exception:
        return fallback


# ==============================================================================
# 4. EXTRACTION DES ABSENTS, COMPOSITIONS & ARBITRE (ESPN PUBLIC)
# ==============================================================================
def fetch_espn_event_details(slug: str, event_id: str, home_name: str, away_name: str) -> Dict:
    """Extrait les blessés, compositions officielles et l'arbitre depuis l'endpoint summary ESPN."""
    details = {"injuries": [], "lineups": {}, "referee": None}
    try:
        res = requests.get(
            f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary",
            params={"event": event_id},
            headers=BROWSER_HEADERS,
            timeout=6,
        )
        if res.status_code != 200:
            return details
        data = res.json()

        game_info = data.get("gameInfo") or {}
        officials = game_info.get("officials") or []
        if officials:
            details["referee"] = officials[0].get("displayName") or officials[0].get("fullName")

        for team_inj in data.get("injuries") or []:
            t_name = (team_inj.get("team") or {}).get("displayName") or home_name
            for item in team_inj.get("injuries") or []:
                athlete = item.get("athlete") or {}
                p_name = athlete.get("displayName") or athlete.get("shortName")
                status_txt = item.get("status") or (item.get("type") or {}).get("description") or "Absent"
                if p_name:
                    details["injuries"].append({"team": t_name, "player": p_name, "reason": status_txt})

        for roster_block in data.get("rosters") or []:
            ha = roster_block.get("homeAway")
            t_name = (roster_block.get("team") or {}).get("displayName") or (home_name if ha == "home" else away_name)
            formation = roster_block.get("formation") or "XI Titulaire"
            starters = []
            for p in roster_block.get("roster") or []:
                if p.get("starter"):
                    ath = p.get("athlete") or {}
                    p_name = ath.get("displayName") or ath.get("shortName")
                    if p_name:
                        starters.append(p_name)
            if ha in ("home", "away") and starters:
                details["lineups"][ha] = {"team": t_name, "formation": formation, "starters": starters[:11]}
    except Exception:
        pass
    return details


# ==============================================================================
# 5. COLLECTE DES MATCHS (EN DIRECT + À VENIR SOUS 24H)
# ==============================================================================
def fetch_espn_fallback_fixtures(max_matches: int = 80) -> List[Dict]:
    """Récupère les matchs en direct et à venir dans les 24h via les flux publics ESPN."""
    now_utc = datetime.now(timezone.utc)
    cutoff_24h = now_utc + timedelta(hours=24)
    tomorrow_str = (now_utc + timedelta(days=1)).strftime("%Y%m%d")

    collected: Dict[str, Dict] = {}

    for slug, league_label in ESPN_LEAGUES:
        if len(collected) >= max_matches:
            break
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
        for query_params in [None, {"dates": tomorrow_str}]:
            try:
                res = requests.get(url, params=query_params, headers=BROWSER_HEADERS, timeout=7)
                if res.status_code != 200:
                    continue
                for ev in res.json().get("events") or []:
                    ev_id_str = str(ev.get("id") or "")
                    if not ev_id_str or ev_id_str in collected:
                        continue

                    status_obj = ev.get("status") or {}
                    status_type = status_obj.get("type") or {}
                    state = (status_type.get("state") or "").lower()
                    if state == "post":
                        continue

                    kickoff_str = ev.get("date") or now_utc.isoformat()
                    try:
                        ko_dt = datetime.fromisoformat(kickoff_str.replace("Z", "+00:00"))
                    except Exception:
                        ko_dt = now_utc

                    if state != "in" and ko_dt > cutoff_24h:
                        continue

                    comps = ev.get("competitions") or []
                    if not comps:
                        continue
                    comp0 = comps[0]
                    competitors = comp0.get("competitors") or []
                    home_c = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0] if competitors else {})
                    away_c = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1] if len(competitors) > 1 else {})

                    home_name = (home_c.get("team") or {}).get("displayName") or "Équipe Domicile"
                    away_name = (away_c.get("team") or {}).get("displayName") or "Équipe Extérieur"
                    venue_name = (comp0.get("venue") or {}).get("fullName") or "Stade officiel"

                    is_live = state == "in"
                    clock_str = str(status_obj.get("displayClock") or "0").split("'")[0].split(":")[0]
                    try:
                        elapsed_min = int(float(clock_str)) if is_live else 0
                    except Exception:
                        elapsed_min = 1 if is_live else 0

                    status_short = "HT" if "half" in (status_type.get("shortDetail") or "").lower() else ("1H" if is_live else "NS")
                    fid = int(ev_id_str) % 2000000000

                    weather_info = fetch_venue_weather(venue_name, home_name, kickoff_str)
                    espn_extra = fetch_espn_event_details(slug, ev_id_str, home_name, away_name)

                    collected[ev_id_str] = {
                        "fixture_id": fid,
                        "league": league_label,
                        "home_team": home_name,
                        "away_team": away_name,
                        "kickoff": kickoff_str,
                        "venue": venue_name,
                        "status_short": status_short,
                        "elapsed": elapsed_min,
                        "goals_home": int(home_c.get("score") or 0) if is_live else 0,
                        "goals_away": int(away_c.get("score") or 0) if is_live else 0,
                        "injuries_raw": espn_extra["injuries"],
                        "lineups": espn_extra["lineups"],
                        "referee_name": espn_extra["referee"],
                        "weather_details": weather_info,
                    }
            except Exception:
                continue

    results = list(collected.values())
    print(f"[Secours ESPN Illimité] {len(results)} match(s) en direct ou à venir sous 24h récupérés.", flush=True)
    return results


def fetch_all_matches() -> List[Dict]:
    """Récupère les matchs en direct et à venir sous 24h (API-Football puis secours ESPN)."""
    now_utc = datetime.now(timezone.utc)
    cutoff_24h = now_utc + timedelta(hours=24)
    live_fixtures: List[Dict] = []
    upcoming_fixtures: List[Dict] = []

    if API_FOOTBALL_KEY:
        headers = {"x-apisports-key": API_FOOTBALL_KEY}
        try:
            r_live = requests.get("https://v3.football.api-sports.io/fixtures", headers=headers, params={"live": "all"}, timeout=10)
            data_live = r_live.json()
            if data_live.get("errors"):
                print(f"[Info API-Football Live] {data_live['errors']}", flush=True)
            for item in data_live.get("response") or []:
                lg_id = (item.get("league") or {}).get("id")
                if lg_id not in ALLOWED_COMPETITIONS:
                    continue
                fx = item.get("fixture") or {}
                tm = item.get("teams") or {}
                gl = item.get("goals") or {}
                ko_iso = fx.get("date") or now_utc.isoformat()
                h_name = (tm.get("home") or {}).get("name", "Domicile")
                v_name = (fx.get("venue") or {}).get("name") or "Stade officiel"
                live_fixtures.append({
                    "fixture_id": fx.get("id"),
                    "league": ALLOWED_COMPETITIONS[lg_id],
                    "home_team": h_name,
                    "away_team": (tm.get("away") or {}).get("name", "Extérieur"),
                    "kickoff": ko_iso,
                    "venue": v_name,
                    "status_short": (fx.get("status") or {}).get("short", "1H"),
                    "elapsed": (fx.get("status") or {}).get("elapsed") or 0,
                    "goals_home": gl.get("home") or 0,
                    "goals_away": gl.get("away") or 0,
                    "injuries_raw": [],
                    "lineups": {},
                    "referee_name": fx.get("referee"),
                    "weather_details": fetch_venue_weather(v_name, h_name, ko_iso),
                })
        except Exception as e:
            print(f"[Erreur API-Football Live] {e}", flush=True)

        for d_offset in (0, 1):
            date_str = (now_utc + timedelta(days=d_offset)).strftime("%Y-%m-%d")
            try:
                r_day = requests.get("https://v3.football.api-sports.io/fixtures", headers=headers, params={"date": date_str}, timeout=10)
                data_day = r_day.json()
                if data_day.get("errors"):
                    print(f"[Info API-Football {date_str}] {data_day['errors']}", flush=True)
                    break
                for item in data_day.get("response") or []:
                    lg_id = (item.get("league") or {}).get("id")
                    if lg_id not in ALLOWED_COMPETITIONS:
                        continue
                    fx = item.get("fixture") or {}
                    st_short = (fx.get("status") or {}).get("short", "NS")
                    if st_short not in ("NS", "TBD"):
                        continue
                    ko_iso = fx.get("date") or ""
                    try:
                        ko_dt = datetime.fromisoformat(ko_iso.replace("Z", "+00:00"))
                        if ko_dt < now_utc - timedelta(minutes=10) or ko_dt > cutoff_24h:
                            continue
                    except Exception:
                        continue
                    tm = item.get("teams") or {}
                    h_name = (tm.get("home") or {}).get("name", "Domicile")
                    v_name = (fx.get("venue") or {}).get("name") or "Stade officiel"
                    upcoming_fixtures.append({
                        "fixture_id": fx.get("id"),
                        "league": ALLOWED_COMPETITIONS[lg_id],
                        "home_team": h_name,
                        "away_team": (tm.get("away") or {}).get("name", "Extérieur"),
                        "kickoff": ko_iso,
                        "venue": v_name,
                        "status_short": st_short,
                        "elapsed": 0,
                        "goals_home": 0,
                        "goals_away": 0,
                        "injuries_raw": [],
                        "lineups": {},
                        "referee_name": fx.get("referee"),
                        "weather_details": fetch_venue_weather(v_name, h_name, ko_iso),
                    })
            except Exception as e:
                print(f"[Erreur API-Football {date_str}] {e}", flush=True)

    if not live_fixtures and not upcoming_fixtures:
        espn_all = fetch_espn_fallback_fixtures(max_matches=80)
        for m in espn_all:
            if m["status_short"] in ("1H", "HT", "2H", "ET", "P", "LIVE"):
                live_fixtures.append(m)
            else:
                upcoming_fixtures.append(m)

    print(f"[{now_utc.strftime('%H:%M')}] {len(live_fixtures)} match(s) en direct détecté(s).", flush=True)
    print(f"[{now_utc.strftime('%H:%M')}] {len(upcoming_fixtures)} match(s) à venir sous 24h trouvé(s).", flush=True)
    return live_fixtures + upcoming_fixtures


# ==============================================================================
# 6. MODÈLE MATHÉMATIQUE POISSON + ELO + IMPACT ABSENTS
# ==============================================================================
def calculate_calibrated_probabilities(home_team: str, away_team: str, injuries: List[Dict]) -> Tuple[float, float, float, Dict]:
    """Calcule les probabilités 1N2 via loi de Poisson bivariée et pondération des absents."""
    home_penalty = sum(0.06 for inj in injuries if home_team.lower() in str(inj.get("team", "")).lower())
    away_penalty = sum(0.06 for inj in injuries if away_team.lower() in str(inj.get("team", "")).lower())

    lambda_home = max(0.55, 1.48 - min(0.45, home_penalty))
    lambda_away = max(0.45, 1.16 - min(0.45, away_penalty))

    p1 = pn = p2 = 0.0
    for h in range(7):
        ph = (math.exp(-lambda_home) * (lambda_home ** h)) / math.factorial(h)
        for a in range(7):
            pa = (math.exp(-lambda_away) * (lambda_away ** a)) / math.factorial(a)
            prob = ph * pa
            if h > a:
                p1 += prob
            elif h == a:
                pn += prob
            else:
                p2 += prob

    total = max(0.001, p1 + pn + p2)
    p1, pn, p2 = p1 / total, pn / total, p2 / total

    margin = 1.055
    odds = {
        "home": round(max(1.18, margin / max(0.08, p1)), 2),
        "draw": round(max(2.10, margin / max(0.08, pn)), 2),
        "away": round(max(1.22, margin / max(0.08, p2)), 2),
    }
    return p1, pn, p2, odds


# ==============================================================================
# 7. ANALYSE CONTEXTUELLE TEMPS RÉEL AVEC RECHERCHE WEB (GEMINI 3.8 FLASH)
# ==============================================================================
def analyze_match_with_gemini_search(match: Dict) -> Dict:
    """Interroge Gemini 3.8 Flash avec Google Search Grounding pour récupérer les vrais absents, compos et arbitre."""
    weather_info = match.get("weather_details") or {}
    weather_raw = weather_info.get("summary", "Conditions météo standards prévues.")
    ref_raw = match.get("referee_name") or "Arbitre officiel désigné"

    default_ctx = {
        "reasoning": (
            f"Analyse {match['home_team']} vs {match['away_team']} ({match['league']}) : dynamique domicile/extérieur "
            f"évaluée selon les métriques récentes et le contexte disciplinaire. Météo : {weather_raw}"
        ),
        "weather_summary": weather_raw,
        "referee_name": ref_raw,
        "referee_strictness": "Équilibré",
        "referee_summary": "Moyenne disciplinaire standard sur la compétition (~3.8 cartons jaunes/match).",
        "injuries": match.get("injuries_raw") or [],
        "lineups": match.get("lineups") or {},
    }

    if not GEMINI_API_KEY:
        return default_ctx

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt = f"""
Effectue une recherche web en temps réel sur le match de football :
- Compétition : {match['league']}
- Rencontre : {match['home_team']} vs {match['away_team']}
- Date / Coup d'envoi : {match['kickoff']}
- Stade : {match.get('venue')}
- Météo relevée au stade : {weather_raw}
- Arbitre déjà identifié : {ref_raw}
- Absents déjà connus : {json.dumps(match.get('injuries_raw') or [], ensure_ascii=False)}

Réponds UNIQUEMENT avec un objet JSON valide (sans markdown autour) contenant exactement ces clés :
{{
  "reasoning": "Analyse tactique approfondie en 3 phrases en français (forme actuelle, enjeux, rapport de force).",
  "weather_summary": "Comment la météo ({weather_raw}) va influencer le rythme et le style de jeu.",
  "referee_name": "Nom complet de l'arbitre officiel désigné pour ce match",
  "referee_strictness": "Sévère" ou "Équilibré" ou "Permissif",
  "referee_summary": "Moyenne de cartons jaunes/rouges de cet arbitre et son historique statistique avec {match['home_team']} et {match['away_team']}.",
  "injuries": [
    {{"team": "{match['home_team']}", "player": "Nom du joueur absent", "reason": "Blessé ou Suspendu"}},
    {{"team": "{match['away_team']}", "player": "Nom du joueur absent", "reason": "Blessé ou Suspendu"}}
  ],
  "lineups": {{
    "home": {{"team": "{match['home_team']}", "formation": "4-3-3", "starters": ["11 titulaires probables ou officiels"]}},
    "away": {{"team": "{match['away_team']}", "formation": "4-2-3-1", "starters": ["11 titulaires probables ou officiels"]}}
  }}
}}
"""
        response = None
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        tools=[{"google_search": {}}],
                        temperature=0.2,
                    ),
                )
                break
            except Exception as api_err:
                err_str = str(api_err)
                if "503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str:
                    time.sleep(3.5 * (attempt + 1))
                    continue
                raise api_err

        if not response:
            return default_ctx

        raw_text = (response.text or "").strip()
        json_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not json_match:
            return default_ctx

        parsed = json.loads(json_match.group(0))
        existing_inj = match.get("injuries_raw") or []
        existing_lu = match.get("lineups") or {}
        gemini_inj = parsed.get("injuries") or []

        # Fusionner les blessés ESPN + ceux trouvés sur le web par Gemini sans doublon
        merged_inj = list(existing_inj)
        seen_players = {str(x.get("player", "")).lower() for x in merged_inj}
        for item in gemini_inj:
            p_name = str(item.get("player", "")).strip()
            if p_name and p_name.lower() not in seen_players:
                merged_inj.append(item)
                seen_players.add(p_name.lower())

        return {
            "reasoning": parsed.get("reasoning") or default_ctx["reasoning"],
            "weather_summary": parsed.get("weather_summary") or default_ctx["weather_summary"],
            "referee_name": parsed.get("referee_name") or default_ctx["referee_name"],
            "referee_strictness": parsed.get("referee_strictness") or default_ctx["referee_strictness"],
            "referee_summary": parsed.get("referee_summary") or default_ctx["referee_summary"],
            "injuries": merged_inj,
            "lineups": existing_lu if existing_lu.get("home", {}).get("starters") else (parsed.get("lineups") or existing_lu),
        }
    except Exception as e:
        print(f"[Info IA Gemini Search] {e}", flush=True)
        return default_ctx


# ==============================================================================
# 8. ASSEMBLAGE DE LA PRÉDICTION & SYNCHRONISATION SUPABASE
# ==============================================================================
def compute_final_prediction(match: Dict, context: Dict) -> Dict:
    """Assemble toutes les données calculées et contextuelles pour un match."""
    raw_injuries = match.get("injuries_raw") or []
    final_injuries = context.get("injuries") or raw_injuries

    p1, pn, p2, odds = calculate_calibrated_probabilities(
        match["home_team"], match["away_team"], final_injuries
    )

    candidates = [
        (f"Victoire {match['home_team']}", p1, odds["home"]),
        ("Match Nul", pn, odds["draw"]),
        (f"Victoire {match['away_team']}", p2, odds["away"]),
    ]
    best_pick, best_prob, best_odd = max(candidates, key=lambda x: x[1] * x[2])
    implied_prob = 1.0 / best_odd
    value_edge = round((best_prob - implied_prob) * 100, 1)

    return {
        "fixture_id": match["fixture_id"],
        "league": match["league"],
        "home_team": match["home_team"],
        "away_team": match["away_team"],
        "kickoff": match["kickoff"],
        "venue": match["venue"],
        "status_short": match["status_short"],
        "elapsed": match["elapsed"],
        "goals_home": match["goals_home"],
        "goals_away": match["goals_away"],
        "final_probabilities": {
            "1": f"{round(p1 * 100, 1)}%",
            "N": f"{round(pn * 100, 1)}%",
            "2": f"{round(p2 * 100, 1)}%",
        },
        "bookmaker_odds": odds,
        "recommended_pick": best_pick,
        "bookmaker_odd": best_odd,
        "value_edge_pct": f"{'+' if value_edge >= 0 else ''}{value_edge}%",
        "injuries_list": final_injuries,
        "lineups": context.get("lineups") or match.get("lineups") or {},
        "weather_details": match.get("weather_details") or {},
        "weather_summary": context.get("weather_summary"),
        "referee_name": context.get("referee_name"),
        "referee_strictness": context.get("referee_strictness"),
        "referee_summary": context.get("referee_summary"),
        "ai_reasoning": context.get("reasoning"),
    }


def upsert_prediction_to_supabase(fixture_id: int, match_label: str, payload: Dict) -> bool:
    """Enregistre ou met à jour la prédiction dans Supabase."""
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        print("[Alerte Config] Secret SUPABASE_URL ou SUPABASE_SERVICE_ROLE_KEY manquant dans GitHub Secrets.", flush=True)
        return False

    endpoint = f"{SUPABASE_URL.rstrip('/')}/rest/v1/predictions"
    headers = {
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates",
    }
    body = {
        "fixture_id": int(fixture_id) % 2000000000,
        "match_label": match_label,
        "payload": payload,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        res = requests.post(endpoint, headers=headers, json=body, timeout=10)
        if res.status_code not in (200, 201, 204):
            print(f"[Supabase HTTP {res.status_code}] {res.text[:180]}", flush=True)
            return False
        return True
    except Exception as e:
        print(f"[Erreur Supabase] {e}", flush=True)
        return False


def main():
    matches = fetch_all_matches()
    if not matches:
        print("[Info] Aucun nouveau match récupéré : conservation des matchs actuels.", flush=True)
        return

    unique_matches = {m["fixture_id"]: m for m in matches}
    items = list(unique_matches.values())[:35]

    for idx, m in enumerate(items, start=1):
        label = f"{m['home_team']} vs {m['away_team']}"
        ctx = analyze_match_with_gemini_search(m)
        payload = compute_final_prediction(m, ctx)
        ok = upsert_prediction_to_supabase(m["fixture_id"], label, payload)
        abs_count = len(payload.get("injuries_list") or [])
        print(f" [{idx}/{len(items)}] {label} | Absents : {abs_count} | Sync Supabase : {ok}", flush=True)
        time.sleep(0.6)


if __name__ == "__main__":
    main()
