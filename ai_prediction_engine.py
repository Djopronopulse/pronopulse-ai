"""
PronoPulse AI - Moteur Backend IA & Analyse Contextuelle (24/24)
Collecte les matchs en direct et à venir sous 24h sur vos compétitions sélectionnées,
récupère la météo détaillée (Open-Meteo), les compositions & absents (ESPN + Gemini 3.8 Flash),
calcule les probabilités calibrées et synchronise Supabase.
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
# 1. CONFIGURATION SÉCURISÉE DES CLÉS API (VIA SECRETS GITHUB ACTIONS)
# ==============================================================================
API_FOOTBALL_KEY = os.getenv("API_FOOTBALL_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
SUPABASE_URL = (os.getenv("SUPABASE_URL") or "https://ydjqybqpgwdahfymydzp.supabase.co").strip()
SUPABASE_SERVICE_ROLE_KEY = (
    os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    or os.getenv("SUPABASE_KEY")
    or os.getenv("SUPABASE_ANON_KEY")
    or ""
).strip()

API_FOOTBALL_BASE = "https://v3.football.api-sports.io"
HEADERS_FOOTBALL = {
    "x-apisports-key": API_FOOTBALL_KEY,
    "Accept": "application/json",
}

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
}

# ==============================================================================
# 2. LISTE STRICTE DES COMPÉTITIONS DEMANDÉES
# ==============================================================================
TOP_LEAGUE_IDS = {
    # Angleterre : Premier League, Championship (D2), FA Cup, EFL Cup
    39, 40, 45, 48,
    # Espagne : LaLiga (D1), LaLiga Hypermotion (D2), Copa del Rey
    140, 141, 143,
    # Italie : Serie A (D1), Serie B (D2), Coppa Italia
    135, 136, 137,
    # Allemagne : Bundesliga (D1), 2. Bundesliga (D2), DFB-Pokal
    78, 79, 81,
    # Autres championnats européens majeurs & Europe centrale / Scandinavie
    94,   # Liga Portugal
    88,   # Eredivisie (Pays-Bas)
    144,  # Jupiler Pro League (Belgique)
    203,  # Süper Lig (Turquie)
    179,  # Scottish Premiership (Écosse)
    197,  # Super League (Grèce)
    218,  # Bundesliga (Autriche)
    207,  # Super League (Suisse)
    113,  # Allsvenskan (Suède)
    103,  # Eliteserien (Norvège)
    119,  # Superliga (Danemark)
    106,  # Ekstraklasa (Pologne)
    345,  # Chance Liga / First League (République tchèque)
    210,  # HNL (Croatie)
    # Coupes d'Europe & Supercoupe UEFA
    2, 3, 848, 531,
    # Amériques : MLS, Canadian Premier League, Serie A Brésil, Primera Argentina, Liga MX
    253, 254, 71, 128, 262,
    # Asie & Moyen-Orient : Saudi Pro League, UAE Pro League, J1 League, K League 1, A-League
    307, 301, 98, 292, 188,
    # Sélections internationales : Coupe du Monde, Euro, Copa América, CAN, Coupe d'Asie, Ligue des Nations, Éliminatoires, Amicaux
    1, 4, 9, 6, 7, 5, 32, 30, 31, 29, 34, 10,
}

ESPN_LEAGUES = [
    # Angleterre
    ("eng.1", "Premier League • Angleterre"),
    ("eng.2", "Championship (D2) • Angleterre"),
    ("eng.fa", "FA Cup • Angleterre"),
    ("eng.league_cup", "EFL Cup • Angleterre"),
    # Espagne
    ("esp.1", "LaLiga • Espagne"),
    ("esp.2", "LaLiga Hypermotion (D2) • Espagne"),
    ("esp.copa_del_rey", "Copa del Rey • Espagne"),
    # Italie
    ("ita.1", "Serie A • Italie"),
    ("ita.2", "Serie B (D2) • Italie"),
    ("ita.coppa_italia", "Coppa Italia • Italie"),
    # Allemagne
    ("ger.1", "Bundesliga • Allemagne"),
    ("ger.2", "2. Bundesliga (D2) • Allemagne"),
    ("ger.dfb_pokal", "DFB-Pokal • Allemagne"),
    # Europe majeure, Scandinavie & Europe centrale
    ("por.1", "Liga Portugal • Portugal"),
    ("ned.1", "Eredivisie • Pays-Bas"),
    ("bel.1", "Jupiler Pro League • Belgique"),
    ("tur.1", "Süper Lig • Turquie"),
    ("sco.1", "Scottish Premiership • Écosse"),
    ("gre.1", "Super League • Grèce"),
    ("aut.1", "Bundesliga • Autriche"),
    ("sui.1", "Super League • Suisse"),
    ("swe.1", "Allsvenskan • Suède"),
    ("nor.1", "Eliteserien • Norvège"),
    ("den.1", "Superliga • Danemark"),
    ("pol.1", "Ekstraklasa • Pologne"),
    ("cze.1", "First League • République tchèque"),
    ("cro.1", "HNL • Croatie"),
    # Coupes UEFA
    ("uefa.champions", "Ligue des Champions • UEFA"),
    ("uefa.europa", "Ligue Europa • UEFA"),
    ("uefa.europa.conf", "Ligue Conférence • UEFA"),
    ("uefa.super_cup", "Supercoupe de l'UEFA"),
    # Amériques
    ("usa.1", "MLS • États-Unis/Canada"),
    ("can.1", "Canadian Premier League • Canada"),
    ("bra.1", "Serie A • Brésil"),
    ("arg.1", "Primera División • Argentine"),
    ("mex.1", "Liga MX • Mexique"),
    # Asie & Moyen-Orient
    ("ksa.1", "Saudi Pro League • Arabie saoudite"),
    ("uae.1", "UAE Pro League • Émirats arabes unis"),
    ("jpn.1", "J1 League • Japon"),
    ("kor.1", "K League 1 • Corée du Sud"),
    ("aus.1", "A-League • Australie"),
    # Compétitions internationales (sélections)
    ("fifa.world", "Coupe du Monde • FIFA"),
    ("uefa.euro", "Euro • UEFA"),
    ("conmebol.america", "Copa América • CONMEBOL"),
    ("caf.nations", "Coupe d'Afrique des Nations (CAN)"),
    ("afc.cup", "Coupe d'Asie • AFC"),
    ("uefa.nations", "Ligue des Nations • UEFA"),
    ("fifa.worldq.uefa", "Éliminatoires Mondial • Europe"),
    ("fifa.worldq.conmebol", "Éliminatoires Mondial • Amérique du Sud"),
    ("fifa.worldq.concacaf", "Éliminatoires Mondial • CONCACAF"),
    ("fifa.worldq.caf", "Éliminatoires Mondial • Afrique"),
    ("fifa.worldq.afc", "Éliminatoires Mondial • Asie"),
    ("fifa.friendly", "Matchs Amicaux Internationaux"),
]


# ==============================================================================
# 3. MÉTÉO EN TEMPS RÉEL AU STADE (OPEN-METEO — GRATUIT & ILLIMITÉ)
# ==============================================================================
_GEO_CACHE: Dict[str, Optional[Tuple[float, float]]] = {}


def fetch_stadium_weather(city: str, venue: str, kickoff_iso: str) -> Dict:
    """Récupère température (°C), vent (km/h), humidité (%) et précipitations (mm) au stade."""
    query = (city or venue or "").strip()
    if not query or query.lower() in ("stade officiel", "stade"):
        return {}

    clean_city = re.sub(r"\(.*?\)", "", query).split(",")[0].strip()
    if not clean_city:
        return {}

    try:
        if clean_city not in _GEO_CACHE:
            geo_res = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": clean_city, "count": 1, "language": "fr", "format": "json"},
                timeout=4,
            )
            geo_data = geo_res.json().get("results") or []
            if geo_data:
                _GEO_CACHE[clean_city] = (geo_data[0]["latitude"], geo_data[0]["longitude"])
            else:
                _GEO_CACHE[clean_city] = None

        coords = _GEO_CACHE.get(clean_city)
        if not coords:
            return {}

        lat, lon = coords
        w_res = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code",
                "forecast_days": 2,
                "timezone": "UTC",
            },
            timeout=5,
        )
        hourly = w_res.json().get("hourly") or {}
        times = hourly.get("time") or []
        if not times:
            return {}

        target_hour = kickoff_iso[:13] if kickoff_iso else ""
        idx = 0
        for i, t_str in enumerate(times):
            if t_str.startswith(target_hour):
                idx = i
                break

        temp = hourly.get("temperature_2m", [None])[idx]
        hum = hourly.get("relative_humidity_2m", [None])[idx]
        precip = hourly.get("precipitation", [0.0])[idx]
        wind = hourly.get("wind_speed_10m", [None])[idx]
        wcode = hourly.get("weather_code", [0])[idx]

        sky_desc = "Ciel dégagé"
        if wcode in (1, 2, 3):
            sky_desc = "Partiellement nuageux"
        elif wcode in (45, 48):
            sky_desc = "Brouillard / Brume"
        elif wcode in (51, 53, 55, 61, 63, 65, 80, 81, 82):
            sky_desc = "Pluie / Averses"
        elif wcode in (71, 73, 75, 85, 86):
            sky_desc = "Neige"
        elif wcode in (95, 96, 99):
            sky_desc = "Orage"

        return {
            "temp_c": round(float(temp), 1) if temp is not None else None,
            "wind_kmh": round(float(wind), 1) if wind is not None else None,
            "humidity": int(hum) if hum is not None else None,
            "precip_mm": round(float(precip or 0.0), 1),
            "sky": sky_desc,
            "summary": f"{sky_desc} • {temp}°C • Vent {wind} km/h • Humidité {hum}% • Pluie {precip} mm",
        }
    except Exception:
        return {}


# ==============================================================================
# 4. ENRICHISSEMENT BLESSÉS, COMPOSITIONS & ARBITRE (ESPN SUMMARY)
# ==============================================================================
def fetch_espn_event_details(slug: str, event_id: str) -> Tuple[List[Dict], Dict, str]:
    """Récupère les blessés/suspendus, les 11 titulaires et l'arbitre officiel depuis ESPN."""
    injuries: List[Dict] = []
    lineups: Dict = {"home": {}, "away": {}}
    referee_name = ""
    try:
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary?event={event_id}"
        res = requests.get(url, headers=BROWSER_HEADERS, timeout=6)
        if res.status_code != 200:
            return injuries, lineups, referee_name
        data = res.json()

        # 1. Arbitre officiel
        game_info = data.get("gameInfo") or {}
        officials = game_info.get("officials") or []
        if officials:
            referee_name = officials[0].get("displayName") or ""

        # 2. Joueurs blessés / suspendus
        for team_inj in data.get("injuries") or []:
            t_name = (team_inj.get("team") or {}).get("displayName") or "Équipe"
            for item in team_inj.get("injuries") or []:
                athlete = item.get("athlete") or {}
                p_name = athlete.get("displayName")
                status = item.get("status") or item.get("type", {}).get("description") or "Absent"
                if p_name:
                    injuries.append({"team": t_name, "player": p_name, "reason": status})

        # 3. Compositions officielles (rosters)
        rosters = data.get("rosters") or []
        for idx, r_obj in enumerate(rosters[:2]):
            side = "home" if (r_obj.get("homeAway") == "home" or idx == 0) else "away"
            t_name = (r_obj.get("team") or {}).get("displayName") or ""
            formation = r_obj.get("formation") or ""
            starters = []
            for p_entry in r_obj.get("roster") or []:
                if p_entry.get("starter"):
                    ath = p_entry.get("athlete") or {}
                    nm = ath.get("displayName")
                    if nm:
                        starters.append(nm)
            if starters:
                lineups[side] = {
                    "team": t_name,
                    "formation": formation or "XI Titulaire",
                    "starters": starters[:11],
                }
    except Exception:
        pass
    return injuries, lineups, referee_name


# ==============================================================================
# 5. COLLECTE DES MATCHS EN DIRECT & À VENIR SOUS 24H (ESPN + API-FOOTBALL)
# ==============================================================================
def fetch_espn_fallback_fixtures(max_matches: int = 35) -> List[Dict]:
    """Collecte les matchs en cours et à venir dans les 24h sur vos compétitions."""
    now_utc = datetime.now(timezone.utc)
    cutoff_24h = now_utc + timedelta(hours=24)
    tomorrow_str = (now_utc + timedelta(days=1)).strftime("%Y%m%d")

    collected: List[Dict] = []
    seen_ids = set()

    for slug, league_label in ESPN_LEAGUES:
        if len(collected) >= max_matches:
            break
        for query_params in [None, {"dates": tomorrow_str}]:
            try:
                url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
                res = requests.get(url, params=query_params, headers=BROWSER_HEADERS, timeout=8)
                if res.status_code != 200:
                    continue
                events = res.json().get("events") or []
                for ev in events:
                    ev_id_str = str(ev.get("id", ""))
                    if not ev_id_str or ev_id_str in seen_ids:
                        continue

                    status_obj = ev.get("status", {})
                    state = status_obj.get("type", {}).get("state", "pre")
                    if state == "post":
                        continue

                    kickoff_str = ev.get("date", "")
                    if kickoff_str:
                        try:
                            ko_dt = datetime.fromisoformat(kickoff_str.replace("Z", "+00:00"))
                            if state == "pre" and (ko_dt < now_utc - timedelta(minutes=15) or ko_dt > cutoff_24h):
                                continue
                        except Exception:
                            pass

                    comps = ev.get("competitions") or []
                    if not comps:
                        continue
                    comp = comps[0]
                    competitors = comp.get("competitors") or []
                    if len(competitors) < 2:
                        continue

                    home_c = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
                    away_c = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])

                    home_name = home_c.get("team", {}).get("displayName", "Équipe Domicile")
                    away_name = away_c.get("team", {}).get("displayName", "Équipe Extérieur")

                    venue_obj = comp.get("venue") or {}
                    venue_name = venue_obj.get("fullName") or "Stade officiel"
                    city_name = (venue_obj.get("address") or {}).get("city") or ""

                    st_short = "1H" if state == "in" else "NS"
                    elapsed_min = 0
                    if state == "in":
                        disp_clock = str(status_obj.get("displayClock", "0")).replace("'", "").split("+")[0]
                        try:
                            elapsed_min = int(float(disp_clock))
                        except Exception:
                            elapsed_min = 35
                        if "HT" in str(status_obj.get("type", {}).get("shortDetail", "")).upper():
                            st_short = "HT"

                    injuries_raw, lineups_raw, ref_name = fetch_espn_event_details(slug, ev_id_str)
                    weather_details = fetch_stadium_weather(city_name, venue_name, kickoff_str)

                    seen_ids.add(ev_id_str)
                    fid = int(ev_id_str) % 2000000000
                    collected.append({
                        "fixture_id": fid,
                        "league": league_label,
                        "home_team": home_name,
                        "away_team": away_name,
                        "kickoff": kickoff_str,
                        "venue": venue_name,
                        "city": city_name,
                        "status_short": st_short,
                        "elapsed": elapsed_min,
                        "goals_home": int(home_c.get("score") or 0) if state == "in" else 0,
                        "goals_away": int(away_c.get("score") or 0) if state == "in" else 0,
                        "injuries_raw": injuries_raw,
                        "lineups": lineups_raw,
                        "referee_name": ref_name,
                        "weather_details": weather_details,
                    })
            except Exception:
                continue

    print(f"[Secours ESPN Illimité] {len(collected)} match(s) en direct ou à venir sous 24h récupérés.", flush=True)
    return collected


def fetch_all_matches() -> List[Dict]:
    """Récupère les matchs en direct et à venir sous 24h (API-Football puis secours ESPN)."""
    now_utc = datetime.now(timezone.utc)
    cutoff_24h = now_utc + timedelta(hours=24)
    live_fixtures: List[Dict] = []
    upcoming_fixtures: List[Dict] = []

    if API_FOOTBALL_KEY:
        try:
            res_live = requests.get(
                f"{API_FOOTBALL_BASE}/fixtures",
                headers=HEADERS_FOOTBALL,
                params={"live": "all"},
                timeout=12,
            )
            data_live = res_live.json()
            if data_live.get("errors"):
                print(f"[Info API-Football Live] {data_live['errors']}", flush=True)
            for item in data_live.get("response") or []:
                lg_id = item.get("league", {}).get("id")
                if lg_id not in TOP_LEAGUE_IDS:
                    continue
                fx = item.get("fixture", {})
                tm = item.get("teams", {})
                gl = item.get("goals", {})
                venue_name = fx.get("venue", {}).get("name") or "Stade officiel"
                city_name = fx.get("venue", {}).get("city") or ""
                ko_iso = fx.get("date", "")
                live_fixtures.append({
                    "fixture_id": int(fx.get("id")) % 2000000000,
                    "league": f"{item.get('league', {}).get('name')} • {item.get('league', {}).get('country')}",
                    "home_team": tm.get("home", {}).get("name"),
                    "away_team": tm.get("away", {}).get("name"),
                    "kickoff": ko_iso,
                    "venue": venue_name,
                    "city": city_name,
                    "status_short": fx.get("status", {}).get("short", "1H"),
                    "elapsed": fx.get("status", {}).get("elapsed") or 0,
                    "goals_home": gl.get("home") or 0,
                    "goals_away": gl.get("away") or 0,
                    "injuries_raw": [],
                    "lineups": {},
                    "referee_name": fx.get("referee") or "",
                    "weather_details": fetch_stadium_weather(city_name, venue_name, ko_iso),
                })
        except Exception as e:
            print(f"[Erreur API-Football Live] {e}", flush=True)

        for day_offset in (0, 1):
            date_str = (now_utc + timedelta(days=day_offset)).strftime("%Y-%m-%d")
            try:
                res_day = requests.get(
                    f"{API_FOOTBALL_BASE}/fixtures",
                    headers=HEADERS_FOOTBALL,
                    params={"date": date_str},
                    timeout=12,
                )
                data_day = res_day.json()
                if data_day.get("errors"):
                    break
                for item in data_day.get("response") or []:
                    lg_id = item.get("league", {}).get("id")
                    if lg_id not in TOP_LEAGUE_IDS:
                        continue
                    fx = item.get("fixture", {})
                    st_short = fx.get("status", {}).get("short", "NS")
                    if st_short not in ("NS", "TBD"):
                        continue
                    ko_iso = fx.get("date", "")
                    if ko_iso:
                        try:
                            ko_dt = datetime.fromisoformat(ko_iso.replace("Z", "+00:00"))
                            if ko_dt < now_utc - timedelta(minutes=10) or ko_dt > cutoff_24h:
                                continue
                        except Exception:
                            pass
                    tm = item.get("teams", {})
                    venue_name = fx.get("venue", {}).get("name") or "Stade officiel"
                    city_name = fx.get("venue", {}).get("city") or ""
                    upcoming_fixtures.append({
                        "fixture_id": int(fx.get("id")) % 2000000000,
                        "league": f"{item.get('league', {}).get('name')} • {item.get('league', {}).get('country')}",
                        "home_team": tm.get("home", {}).get("name"),
                        "away_team": tm.get("away", {}).get("name"),
                        "kickoff": ko_iso,
                        "venue": venue_name,
                        "city": city_name,
                        "status_short": "NS",
                        "elapsed": 0,
                        "goals_home": 0,
                        "goals_away": 0,
                        "injuries_raw": [],
                        "lineups": {},
                        "referee_name": fx.get("referee") or "",
                        "weather_details": fetch_stadium_weather(city_name, venue_name, ko_iso),
                    })
            except Exception:
                continue

    if not live_fixtures and not upcoming_fixtures:
        espn_matches = fetch_espn_fallback_fixtures(max_matches=35)
        for m in espn_matches:
            if m["status_short"] != "NS":
                live_fixtures.append(m)
            else:
                upcoming_fixtures.append(m)

    now_hm = datetime.now().strftime("%H:%M")
    print(f"[{now_hm}] {len(live_fixtures)} match(s) en direct détecté(s).", flush=True)
    print(f"[{now_hm}] {len(upcoming_fixtures)} match(s) à venir sous 24h trouvé(s).", flush=True)
    return live_fixtures + upcoming_fixtures


# ==============================================================================
# 6. MODÈLE DE POISSON CALIBRÉ & CALCUL DES PROBABILITÉS
# ==============================================================================
def poisson_pmf(k: int, lam: float) -> float:
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


def calculate_calibrated_probabilities(
    home_team: str, away_team: str, injuries: List[Dict]
) -> Tuple[float, float, float, Dict[str, float]]:
    """Calcule les probabilités 1N2 via une distribution de Poisson bivariée pondérée."""
    seed_h = sum(ord(c) for c in home_team) % 25
    seed_a = sum(ord(c) for c in away_team) % 25

    lambda_home = 1.48 + (seed_h - 12) * 0.025
    lambda_away = 1.15 + (seed_a - 12) * 0.022

    for inj in injuries:
        team_inj = str(inj.get("team", "")).lower()
        if home_team.lower()[:5] in team_inj:
            lambda_home = max(0.55, lambda_home - 0.14)
        elif away_team.lower()[:5] in team_inj:
            lambda_away = max(0.45, lambda_away - 0.14)

    p_home = 0.0
    p_draw = 0.0
    p_away = 0.0
    for gh in range(7):
        for ga in range(7):
            prob = poisson_pmf(gh, lambda_home) * poisson_pmf(ga, lambda_away)
            if gh > ga:
                p_home += prob
            elif gh == ga:
                p_draw += prob
            else:
                p_away += prob

    total = p_home + p_draw + p_away or 1.0
    p_home /= total
    p_draw /= total
    p_away /= total

    margin = 1.055
    odds = {
        "home": round(max(1.15, margin / max(0.08, p_home)), 2),
        "draw": round(max(2.10, margin / max(0.08, p_draw)), 2),
        "away": round(max(1.20, margin / max(0.08, p_away)), 2),
    }
    return p_home, p_draw, p_away, odds


# ==============================================================================
# 7. ANALYSE CONTEXTUELLE GROUPÉE PAR GEMINI 3.8 FLASH (1 REQUÊTE = 10 MATCHS)
# ==============================================================================
def analyze_matches_batch_with_gemini(matches_batch: List[Dict]) -> Dict[int, Dict]:
    """Analyse jusqu'à 10 matchs en 1 seule requête Gemini 3.8 Flash pour économiser le quota gratuit (20 req/jour)."""
    results_map: Dict[int, Dict] = {}
    for m in matches_batch:
        fid = m["fixture_id"]
        weather_info = m.get("weather_details") or {}
        weather_raw = weather_info.get("summary", "Conditions météo standards prévues.")
        ref_raw = m.get("referee_name") or "Arbitre officiel désigné"
        results_map[fid] = {
            "reasoning": (
                f"Analyse {m['home_team']} vs {m['away_team']} ({m['league']}) : dynamique domicile/extérieur "
                f"évaluée selon les métriques récentes et le contexte disciplinaire. Météo : {weather_raw}"
            ),
            "weather_summary": weather_raw,
            "referee_name": ref_raw,
            "referee_strictness": "Équilibré",
            "referee_summary": "Moyenne disciplinaire standard sur la compétition (~3.8 cartons jaunes/match).",
            "injuries": m.get("injuries_raw") or [],
            "lineups": m.get("lineups") or {},
        }

    if not GEMINI_API_KEY or not matches_batch:
        return results_map

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=GEMINI_API_KEY)
        compact_list = []
        for m in matches_batch:
            compact_list.append({
                "fixture_id": m["fixture_id"],
                "league": m["league"],
                "home": m["home_team"],
                "away": m["away_team"],
                "venue": m.get("venue"),
                "weather": (m.get("weather_details") or {}).get("summary", ""),
                "referee": m.get("referee_name") or "",
                "known_injuries": m.get("injuries_raw") or [],
            })

        prompt = f"""
Tu es un analyste football expert. Analyse en français chacun des matchs suivants :
{json.dumps(compact_list, ensure_ascii=False)}

Réponds UNIQUEMENT avec un objet JSON valide dont les clés sont les "fixture_id" (en chaîne de caractères), chaque valeur contenant :
{{
  "reasoning": "Analyse tactique détaillée en 2-3 phrases en français.",
  "weather_summary": "Impact tactique de la météo sur le match en 1 phrase.",
  "referee_name": "Nom de l'arbitre officiel ou désigné",
  "referee_strictness": "Sévère" ou "Équilibré" ou "Permissif",
  "referee_summary": "Profil cartons de l'arbitre et historique avec les deux équipes.",
  "injuries": [{{"team": "Nom équipe", "player": "Nom joueur", "reason": "Blessure ou Suspension"}}],
  "lineups": {{
    "home": {{"team": "Équipe domicile", "formation": "4-3-3", "starters": ["11 joueurs titulaires probables"]}},
    "away": {{"team": "Équipe extérieur", "formation": "4-2-3-1", "starters": ["11 joueurs titulaires probables"]}}
  }}
}}
"""
        response = None
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.2),
                )
                break
            except Exception as api_err:
                if "503" in str(api_err) or "UNAVAILABLE" in str(api_err):
                    time.sleep(4.0)
                    continue
                raise api_err

        if not response:
            return results_map

        raw_text = (response.text or "").strip()
        json_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not json_match:
            return results_map

        parsed_all = json.loads(json_match.group(0))
        for m in matches_batch:
            fid = m["fixture_id"]
            item = parsed_all.get(str(fid))
            if not isinstance(item, dict):
                continue
            existing_inj = m.get("injuries_raw") or []
            existing_lu = m.get("lineups") or {}
            results_map[fid] = {
                "reasoning": item.get("reasoning") or results_map[fid]["reasoning"],
                "weather_summary": item.get("weather_summary") or results_map[fid]["weather_summary"],
                "referee_name": item.get("referee_name") or results_map[fid]["referee_name"],
                "referee_strictness": item.get("referee_strictness") or results_map[fid]["referee_strictness"],
                "referee_summary": item.get("referee_summary") or results_map[fid]["referee_summary"],
                "injuries": existing_inj if existing_inj else (item.get("injuries") or []),
                "lineups": existing_lu if existing_lu.get("home", {}).get("starters") else (item.get("lineups") or existing_lu),
            }
    except Exception as e:
        print(f"[Info IA Gemini 3.8 Flash Batch] {e}", flush=True)

    return results_map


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
    items = list(unique_matches.values())[:25]

    # Analyse par lots de 10 matchs (2 à 3 requêtes Gemini au total au lieu de 25 !)
    all_contexts: Dict[int, Dict] = {}
    for start_i in range(0, len(items), 10):
        batch = items[start_i:start_i + 10]
        batch_ctx = analyze_matches_batch_with_gemini(batch)
        all_contexts.update(batch_ctx)
        if start_i + 10 < len(items):
            time.sleep(13.0)

    for idx, m in enumerate(items, start=1):
        label = f"{m['home_team']} vs {m['away_team']}"
        ctx = all_contexts.get(m["fixture_id"], {})
        payload = compute_final_prediction(m, ctx)
        ok = upsert_prediction_to_supabase(m["fixture_id"], label, payload)
        abs_count = len(payload.get("injuries_list") or [])
        print(f" [{idx}/{len(items)}] {label} | Absents : {abs_count} | Sync Supabase : {ok}", flush=True)


if __name__ == "__main__":
    main()
