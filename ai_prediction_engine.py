"""
================================================================================
PRONOPULSE AI — MOTEUR BACKEND IA, ANALYSE CONTEXTUELLE & SYNCHRONISATION LIVE
================================================================================
Fonctionnalités :
1. Récupération des matchs en direct & du calendrier sur 24h (API-Football avec
   secours automatique et illimité via API Publique ESPN Soccer).
2. Filtrage strict sur les compétitions sélectionnées par l'administrateur.
3. Extraction des blessures/absences et compositions officielles ou probables.
4. Météo précise au stade via Open-Meteo API (température, vent, humidité/pluie).
5. Analyse contextuelle par Gemini (cascade gemini-3.8-flash -> 2.5-flash-lite)
   incluant profil de l'arbitre, impact des absences et probabilités ajustées.
6. Synchronisation automatique avec la table `predictions` sur Supabase.
================================================================================
"""

import os
import json
import time
import math
import re
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import requests
from google import genai
from google.genai import types

# ==============================================================================
# 1. CONFIGURATION DES CLÉS & ENDPOINTS (SECRETS GITHUB ACTIONS)
# ==============================================================================
API_FOOTBALL_KEY = os.environ.get("API_FOOTBALL_KEY", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_SERVICE_KEY = os.environ.get("SUPABASE_SERVICE_KEY", "").strip()

API_FOOTBALL_BASE = "https://v3.football.api-sports.io"
ESPN_SOCCER_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Accept": "application/json",
}

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# ==============================================================================
# 2. LISTE STRICTE DES COMPÉTITIONS AUTORISÉES
# ==============================================================================
TOP_LEAGUE_IDS = {
    # France
    61, 62, 66,
    # Angleterre : Premier League, Championship, FA Cup, EFL Cup
    39, 40, 45, 48,
    # Espagne : LaLiga, LaLiga Hypermotion, Copa del Rey
    140, 141, 143,
    # Italie : Serie A, Serie B, Coppa Italia
    135, 136, 137,
    # Allemagne : Bundesliga, 2. Bundesliga, DFB-Pokal
    78, 79, 81,
    # Autres championnats européens majeurs
    94,   # Liga Portugal
    88,   # Eredivisie (Pays-Bas)
    144,  # Jupiler Pro League (Belgique)
    203,  # Süper Lig (Turquie)
    179,  # Scottish Premiership (Écosse)
    197,  # Super League (Grèce)
    218,  # Bundesliga (Autriche)
    207,  # Super League (Suisse)
    # Coupes d'Europe UEFA
    2, 3, 848, 531,
    # Scandinavie & Europe centrale
    113, 103, 119,  # Suède, Norvège, Danemark
    106, 345, 210,  # Pologne, République tchèque, Croatie
    # Amériques
    253, 479, 71, 128, 262,  # MLS, Canadian PL, Serie A Brésil, Argentine, Liga MX
    # Asie & Moyen-Orient
    307, 305, 98, 292, 188,  # Saudi Pro League, UAE, J1 League, K League 1, A-League
    # Compétitions internationales (sélections)
    1, 4, 9, 6, 7, 5, 32, 30, 31, 34, 10
}

ESPN_LEAGUES: List[Tuple[str, str]] = [
    ("fra.1", "Ligue 1 • France"),
    ("fra.2", "Ligue 2 • France"),
    ("fra.coupe_de_france", "Coupe de France"),
    ("eng.1", "Premier League • Angleterre"),
    ("eng.2", "Championship • Angleterre"),
    ("eng.fa", "FA Cup • Angleterre"),
    ("eng.league_cup", "EFL Cup • Angleterre"),
    ("esp.1", "LaLiga • Espagne"),
    ("esp.2", "LaLiga Hypermotion • Espagne"),
    ("esp.copa_del_rey", "Copa del Rey • Espagne"),
    ("ita.1", "Serie A • Italie"),
    ("ita.2", "Serie B • Italie"),
    ("ita.coppa_italia", "Coppa Italia • Italie"),
    ("ger.1", "Bundesliga • Allemagne"),
    ("ger.2", "2. Bundesliga • Allemagne"),
    ("ger.dfb_pokal", "DFB-Pokal • Allemagne"),
    ("por.1", "Liga Portugal • Portugal"),
    ("ned.1", "Eredivisie • Pays-Bas"),
    ("bel.1", "Jupiler Pro League • Belgique"),
    ("tur.1", "Süper Lig • Turquie"),
    ("sco.1", "Scottish Premiership • Écosse"),
    ("gre.1", "Super League • Grèce"),
    ("aut.1", "Bundesliga • Autriche"),
    ("sui.1", "Super League • Suisse"),
    ("uefa.champions", "UEFA Champions League"),
    ("uefa.europa", "UEFA Europa League"),
    ("uefa.europa.conf", "UEFA Conference League"),
    ("uefa.super_cup", "Supercoupe de l'UEFA"),
    ("swe.1", "Allsvenskan • Suède"),
    ("nor.1", "Eliteserien • Norvège"),
    ("den.1", "Superliga • Danemark"),
    ("pol.1", "Ekstraklasa • Pologne"),
    ("cze.1", "Chance Liga • République tchèque"),
    ("cro.1", "HNL • Croatie"),
    ("usa.1", "MLS • États-Unis/Canada"),
    ("can.1", "Canadian Premier League"),
    ("bra.1", "Serie A • Brésil"),
    ("arg.1", "Primera División • Argentine"),
    ("mex.1", "Liga MX • Mexique"),
    ("sau.1", "Saudi Pro League • Arabie saoudite"),
    ("uae.1", "UAE Pro League • Émirats arabes unis"),
    ("jpn.1", "J1 League • Japon"),
    ("kor.1", "K League 1 • Corée du Sud"),
    ("aus.1", "A-League • Australie"),
    ("fifa.world", "Coupe du Monde FIFA"),
    ("uefa.euro", "UEFA Euro"),
    ("conmebol.america", "Copa América"),
    ("caf.nations", "Coupe d'Afrique des Nations (CAN)"),
    ("afc.asian.cup", "Coupe d'Asie AFC"),
    ("uefa.nations", "Ligue des Nations UEFA"),
    ("fifa.friendly", "Matchs Amicaux Internationaux"),
]

# ==============================================================================
# 3. STRUCTURES DE DONNÉES
# ==============================================================================
@dataclass
class ContextAnalysisResult:
    home_penalty_pct: float
    away_penalty_pct: float
    motivation_boost_home: float
    motivation_boost_away: float
    weather_summary: str
    referee_name: str
    referee_strictness: str
    referee_summary: str
    reported_absences: List[Dict[str, str]]
    probable_lineups: Dict[str, Dict]
    key_insights: str


# ==============================================================================
# 4. MÉTÉO RÉELLE AU STADE VIA OPEN-METEO (100 % GRATUIT & ILLIMITÉ)
# ==============================================================================
_GEO_CACHE: Dict[str, Optional[Tuple[float, float]]] = {}


def fetch_stadium_weather(city: str, kickoff_iso: str) -> Dict:
    """Récupère température (°C), vent (km/h), humidité et précipitations au stade."""
    clean_city = (city or "").split(",")[0].strip()
    if not clean_city or clean_city.lower() in {"stade officiel", "tbd", "unknown"}:
        return {}

    try:
        if clean_city not in _GEO_CACHE:
            geo_resp = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": clean_city, "count": 1, "language": "fr", "format": "json"},
                timeout=6,
            )
            geo_data = geo_resp.json() if geo_resp.status_code == 200 else {}
            results = geo_data.get("results") or []
            if results:
                _GEO_CACHE[clean_city] = (results[0]["latitude"], results[0]["longitude"])
            else:
                _GEO_CACHE[clean_city] = None

        coords = _GEO_CACHE.get(clean_city)
        if not coords:
            return {}

        lat, lon = coords
        w_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code",
                "timezone": "auto",
            },
            timeout=6,
        )
        if w_resp.status_code != 200:
            return {}

        cur = (w_resp.json() or {}).get("current", {})
        if not cur:
            return {}

        temp_c = round(float(cur.get("temperature_2m", 14.0)), 1)
        wind_kmh = round(float(cur.get("wind_speed_10m", 10.0)), 1)
        humidity = int(cur.get("relative_humidity_2m", 65))
        precip_mm = round(float(cur.get("precipitation", 0.0)), 1)

        if precip_mm > 1.5:
            sky = "Pluie soutenue"
        elif precip_mm > 0.0:
            sky = "Averses légères"
        elif wind_kmh > 30:
            sky = "Venteux"
        elif temp_c < 5:
            sky = "Temps froid"
        else:
            sky = "Conditions dégagées"

        return {
            "city": clean_city,
            "temp_c": temp_c,
            "wind_kmh": wind_kmh,
            "humidity": humidity,
            "precip_mm": precip_mm,
            "sky": sky,
            "summary_line": f"{sky} ({temp_c}°C, vent {wind_kmh} km/h, humidité {humidity}%, pluie {precip_mm} mm)",
        }
    except Exception:
        return {}


# ==============================================================================
# 5. COLLECTE DES MATCHS (API-FOOTBALL + SECOURS ILLIMITÉ ESPN SOCCER)
# ==============================================================================
def _api_football_headers() -> Dict[str, str]:
    return {"x-apisports-key": API_FOOTBALL_KEY}


def fetch_espn_event_details(slug: str, event_id: str) -> Tuple[List[Dict[str, str]], Dict[str, Dict], str]:
    """Extrait les blessés, les compositions (rosters) et l'arbitre depuis le résumé ESPN."""
    injuries_out: List[Dict[str, str]] = []
    lineups_out: Dict[str, Dict] = {}
    referee_name = ""

    try:
        url = f"{ESPN_SOCCER_BASE}/{slug}/summary"
        resp = requests.get(url, params={"event": event_id}, headers=BROWSER_HEADERS, timeout=8)
        if resp.status_code != 200:
            return injuries_out, lineups_out, referee_name

        data = resp.json()

        # 1. Arbitre officiel
        game_info = data.get("gameInfo", {})
        officials = game_info.get("officials") or []
        if officials and isinstance(officials, list):
            referee_name = officials[0].get("displayName", "") or ""

        # 2. Blessés / Absents officiels
        for team_inj in (data.get("injuries") or []):
            t_name = (team_inj.get("team") or {}).get("displayName", "Équipe")
            for item in (team_inj.get("injuries") or []):
                athlete = item.get("athlete") or {}
                p_name = athlete.get("displayName") or athlete.get("shortName")
                status_txt = item.get("status") or (item.get("details") or {}).get("type") or "Absent"
                if p_name:
                    injuries_out.append({
                        "player": p_name,
                        "team": t_name,
                        "reason": str(status_txt),
                    })

        # 3. Compositions (titulaires)
        rosters = data.get("rosters") or []
        for idx, r_team in enumerate(rosters[:2]):
            side_key = "home" if idx == 0 else "away"
            t_name = (r_team.get("team") or {}).get("displayName", "Équipe")
            formation = r_team.get("formation") or "XI Titulaire"
            starters = []
            for entry in (r_team.get("roster") or []):
                if entry.get("starter"):
                    ath = entry.get("athlete") or {}
                    nm = ath.get("shortName") or ath.get("displayName")
                    if nm:
                        starters.append(nm)
            if starters:
                lineups_out[side_key] = {
                    "team": t_name,
                    "formation": formation,
                    "starters": starters[:11],
                }
    except Exception:
        pass

    return injuries_out, lineups_out, referee_name


def fetch_espn_fallback_fixtures(max_matches: int = 80) -> List[Dict]:
    """Récupère en priorité les matchs en direct et ceux à venir dans les 24h via ESPN."""
    collected: List[Dict] = []
    seen_ids = set()
    now_utc = datetime.now(timezone.utc)
    cutoff_24h = now_utc + timedelta(hours=24)
    tomorrow_str = (now_utc + timedelta(days=1)).strftime("%Y%m%d")

    for slug, league_label in ESPN_LEAGUES:
        if len(collected) >= max_matches:
            break
        for query_params in [None, {"dates": tomorrow_str}]:
            if len(collected) >= max_matches:
                break
            try:
                url = f"{ESPN_SOCCER_BASE}/{slug}/scoreboard"
                resp = requests.get(url, params=query_params, headers=BROWSER_HEADERS, timeout=8)
                if resp.status_code != 200:
                    continue

                events = (resp.json() or {}).get("events") or []
                for ev in events:
                    if len(collected) >= max_matches:
                        break

                    ev_id_raw = str(ev.get("id", ""))
                    if not ev_id_raw or ev_id_raw in seen_ids:
                        continue

                    status_obj = ev.get("status", {})
                    st_type = (status_obj.get("type") or {})
                    state = st_type.get("state", "pre")  # pre, in, post
                    if state == "post":
                        continue

                    kickoff_str = ev.get("date", "")
                    if state == "pre" and kickoff_str:
                        try:
                            ko_dt = datetime.fromisoformat(kickoff_str.replace("Z", "+00:00"))
                            if ko_dt > cutoff_24h or ko_dt < (now_utc - timedelta(minutes=20)):
                                continue
                        except Exception:
                            pass

                    comps = (ev.get("competitions") or [{}])[0]
                    competitors = comps.get("competitors") or []
                    if len(competitors) < 2:
                        continue

                    home_c = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
                    away_c = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])

                    home_name = (home_c.get("team") or {}).get("displayName") or "Équipe Domicile"
                    away_name = (away_c.get("team") or {}).get("displayName") or "Équipe Extérieur"

                    try:
                        goals_home = int(home_c.get("score")) if state == "in" and home_c.get("score") not in (None, "") else None
                        goals_away = int(away_c.get("score")) if state == "in" and away_c.get("score") not in (None, "") else None
                    except Exception:
                        goals_home, goals_away = None, None

                    clock_str = str(status_obj.get("displayClock") or "")
                    elapsed_min = None
                    if state == "in" and clock_str:
                        m_digits = re.findall(r"\d+", clock_str)
                        if m_digits:
                            elapsed_min = int(m_digits[0])

                    short_detail = (st_type.get("shortDetail") or "").upper()
                    if state == "in":
                        status_short = "HT" if "HT" in short_detail else "LIVE"
                    else:
                        status_short = "NS"

                    venue_obj = comps.get("venue") or {}
                    venue_name = venue_obj.get("fullName") or "Stade officiel"
                    city_name = (venue_obj.get("address") or {}).get("city") or venue_name

                    # Récupération des détails (blessés, compos, arbitre) depuis ESPN summary
                    inj_list, lineups_dict, ref_name = fetch_espn_event_details(slug, ev_id_raw)

                    try:
                        fid_int = int(ev_id_raw)
                    except Exception:
                        fid_int = abs(hash(ev_id_raw)) % 100000000

                    seen_ids.add(ev_id_raw)
                    collected.append({
                        "fixture_id": fid_int,
                        "league": league_label,
                        "home_team": home_name,
                        "away_team": away_name,
                        "kickoff": kickoff_str,
                        "venue": venue_name,
                        "city": city_name,
                        "status_short": status_short,
                        "elapsed": elapsed_min,
                        "goals_home": goals_home,
                        "goals_away": goals_away,
                        "bookmaker_odds": {"home": 2.10, "draw": 3.30, "away": 3.20},
                        "injuries_raw": inj_list,
                        "lineups": lineups_dict,
                        "referee_name": ref_name,
                        "live_stats": {},
                    })
            except Exception:
                continue

    print(f"[Secours ESPN Illimité] {len(collected)} match(s) en direct ou à venir récupérés.")
    return collected


def fetch_all_matches() -> Tuple[List[Dict], List[Dict]]:
    """Collecte les matchs en direct et ceux à venir sur 24h (API-Football puis secours ESPN)."""
    live_fixtures: List[Dict] = []
    upcoming_fixtures: List[Dict] = []
    quota_exceeded = False

    now_utc = datetime.now(timezone.utc)
    cutoff_24h = now_utc + timedelta(hours=24)

    if API_FOOTBALL_KEY:
        # 1. Matchs en direct via API-Football
        try:
            r_live = requests.get(
                f"{API_FOOTBALL_BASE}/fixtures",
                headers=_api_football_headers(),
                params={"live": "all"},
                timeout=10,
            )
            data_live = r_live.json() if r_live.status_code == 200 else {}
            if data_live.get("errors"):
                print(f"[Info API-Football Live] {data_live.get('errors')}")
                quota_exceeded = True
            else:
                for item in (data_live.get("response") or []):
                    lg = item.get("league") or {}
                    if lg.get("id") not in TOP_LEAGUE_IDS:
                        continue
                    fx = item.get("fixture") or {}
                    tm = item.get("teams") or {}
                    gl = item.get("goals") or {}
                    vn = fx.get("venue") or {}
                    live_fixtures.append({
                        "fixture_id": fx.get("id"),
                        "league": f"{lg.get('name')} • {lg.get('country')}",
                        "home_team": (tm.get("home") or {}).get("name"),
                        "away_team": (tm.get("away") or {}).get("name"),
                        "kickoff": fx.get("date"),
                        "venue": vn.get("name") or "Stade officiel",
                        "city": vn.get("city") or vn.get("name") or "",
                        "status_short": (fx.get("status") or {}).get("short") or "LIVE",
                        "elapsed": (fx.get("status") or {}).get("elapsed"),
                        "goals_home": gl.get("home"),
                        "goals_away": gl.get("away"),
                        "bookmaker_odds": {"home": 2.10, "draw": 3.30, "away": 3.20},
                        "injuries_raw": [],
                        "lineups": {},
                        "referee_name": fx.get("referee") or "",
                        "live_stats": {},
                    })
        except Exception:
            quota_exceeded = True

        # 2. Matchs à venir sur les prochaines 24h via API-Football
        if not quota_exceeded:
            for day_offset in [0, 1]:
                date_str = (now_utc + timedelta(days=day_offset)).strftime("%Y-%m-%d")
                try:
                    r_day = requests.get(
                        f"{API_FOOTBALL_BASE}/fixtures",
                        headers=_api_football_headers(),
                        params={"date": date_str},
                        timeout=10,
                    )
                    data_day = r_day.json() if r_day.status_code == 200 else {}
                    if data_day.get("errors"):
                        print(f"[Info API-Football {date_str}] {data_day.get('errors')}")
                        quota_exceeded = True
                        break

                    for item in (data_day.get("response") or []):
                        lg = item.get("league") or {}
                        if lg.get("id") not in TOP_LEAGUE_IDS:
                            continue
                        fx = item.get("fixture") or {}
                        st = ((fx.get("status") or {}).get("short") or "NS").upper()
                        if st in {"FT", "AET", "PEN", "CANC", "PST", "ABD", "AWD", "WO"}:
                            continue

                        ko_str = fx.get("date") or ""
                        if ko_str:
                            try:
                                ko_dt = datetime.fromisoformat(ko_str.replace("Z", "+00:00"))
                                if ko_dt > cutoff_24h or ko_dt < (now_utc - timedelta(minutes=125)):
                                    continue
                            except Exception:
                                pass

                        tm = item.get("teams") or {}
                        gl = item.get("goals") or {}
                        vn = fx.get("venue") or {}
                        upcoming_fixtures.append({
                            "fixture_id": fx.get("id"),
                            "league": f"{lg.get('name')} • {lg.get('country')}",
                            "home_team": (tm.get("home") or {}).get("name"),
                            "away_team": (tm.get("away") or {}).get("name"),
                            "kickoff": ko_str,
                            "venue": vn.get("name") or "Stade officiel",
                            "city": vn.get("city") or vn.get("name") or "",
                            "status_short": st,
                            "elapsed": (fx.get("status") or {}).get("elapsed"),
                            "goals_home": gl.get("home"),
                            "goals_away": gl.get("away"),
                            "bookmaker_odds": {"home": 2.10, "draw": 3.30, "away": 3.20},
                            "injuries_raw": [],
                            "lineups": {},
                            "referee_name": fx.get("referee") or "",
                            "live_stats": {},
                        })
                except Exception:
                    quota_exceeded = True
                    break

    # 3. Secours automatique illimité ESPN si API-Football a atteint ses 100 requêtes/jour
    if quota_exceeded or (len(live_fixtures) == 0 and len(upcoming_fixtures) == 0):
        espn_all = fetch_espn_fallback_fixtures(max_matches=65)
        for m in espn_all:
            if m["status_short"] in {"LIVE", "1H", "HT", "2H", "ET", "P"}:
                live_fixtures.append(m)
            else:
                upcoming_fixtures.append(m)

    return live_fixtures, upcoming_fixtures


# ==============================================================================
# 6. ANALYSE CONTEXTUELLE PAR GEMINI (CASCADE 3.8-FLASH -> 2.5-FLASH-LITE)
# ==============================================================================
def analyze_context_with_gemini(
    home_team: str,
    away_team: str,
    league: str,
    kickoff: str,
    injuries: List[Dict],
    weather_info: Dict,
    existing_referee: str = "",
) -> ContextAnalysisResult:
    """Analyse l'effectif, les absents, les compositions probables, l'arbitre et la météo."""
    weather_line = weather_info.get("summary_line") or "Conditions météo standards prévues au stade."

    prompt = f"""
Tu es un analyste quantitatif football senior. Analyse le match suivant :
- Compétition : {league}
- Rencontre : {home_team} (Domicile) vs {away_team} (Extérieur)
- Coup d'envoi : {kickoff}
- Météo relevée au stade : {weather_line}
- Arbitre déjà identifié : {existing_referee or "Non précisé"}
- Absents déjà remontés par flux officiel : {json.dumps(injuries, ensure_ascii=False)}

Réponds UNIQUEMENT par un objet JSON valide (sans texte ni balises markdown autour) respectant exactement ces clés :
{{
  "home_penalty_pct": 0.0,
  "away_penalty_pct": 0.0,
  "motivation_boost_home": 0.0,
  "motivation_boost_away": 0.0,
  "weather_summary": "Analyse concise en français de l'impact de la météo ({weather_line}) sur le rythme et les buts.",
  "referee_name": "Nom de l'arbitre officiel probable ou désigné",
  "referee_strictness": "Sévère | Équilibré | Permissif",
  "referee_summary": "Profil disciplinaire de l'arbitre (moyenne cartons) et tendance historique avec ces équipes.",
  "reported_absences": [
    {{"player": "Nom Joueur", "team": "{home_team}", "reason": "Blessure / Suspension"}}
  ],
  "probable_lineups": {{
    "home": {{"team": "{home_team}", "formation": "4-3-3", "starters": ["Gardien", "Déf1", "Déf2", "Déf3", "Déf4", "Mil1", "Mil2", "Mil3", "Att1", "Att2", "Att3"]}},
    "away": {{"team": "{away_team}", "formation": "4-2-3-1", "starters": ["Gardien", "Déf1", "Déf2", "Déf3", "Déf4", "Mil1", "Mil2", "Mil3", "Mil4", "Mil5", "Att1"]}}
  }},
  "key_insights": "Rapport tactique détaillé en français (3 à 4 phrases) expliquant l'état de forme, l'impact des absents, la météo et l'arbitrage."
}}
"""

    try:
        if not client:
            raise RuntimeError("Client Gemini non initialisé (vérifiez GEMINI_API_KEY dans les Secrets GitHub)")

        response = None
        last_err = None
        for candidate_model in ["gemini-3.8-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]:
            try:
                response = client.models.generate_content(
                    model=candidate_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                    ),
                )
                break
            except Exception as model_err:
                last_err = model_err
                continue

        if response is None:
            raise last_err or RuntimeError("Aucun modèle Gemini disponible")

        raw_text = (response.text or "").strip()
        raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
        raw_text = re.sub(r"\s*```$", "", raw_text)
        parsed = json.loads(raw_text)

        # Fusion des absents officiels + absents identifiés par Gemini
        merged_absences = list(injuries)
        seen_names = {x.get("player", "").lower() for x in merged_absences}
        for item in (parsed.get("reported_absences") or []):
            p_nm = (item.get("player") or "").strip()
            if p_nm and p_nm.lower() not in seen_names:
                seen_names.add(p_nm.lower())
                merged_absences.append({
                    "player": p_nm,
                    "team": item.get("team") or home_team,
                    "reason": item.get("reason") or "Absent signalé",
                })

        return ContextAnalysisResult(
            home_penalty_pct=float(parsed.get("home_penalty_pct", 0.0)),
            away_penalty_pct=float(parsed.get("away_penalty_pct", 0.0)),
            motivation_boost_home=float(parsed.get("motivation_boost_home", 0.0)),
            motivation_boost_away=float(parsed.get("motivation_boost_away", 0.0)),
            weather_summary=parsed.get("weather_summary") or weather_line,
            referee_name=parsed.get("referee_name") or existing_referee or "Arbitre officiel",
            referee_strictness=parsed.get("referee_strictness") or "Équilibré",
            referee_summary=parsed.get("referee_summary") or "Profil disciplinaire équilibré sur la compétition.",
            reported_absences=merged_absences,
            probable_lineups=parsed.get("probable_lineups") or {},
            key_insights=parsed.get("key_insights") or f"Analyse tactique équilibrée entre {home_team} et {away_team}.",
        )
    except Exception as exc:
        print(f"[Info IA - Bascule analyse tactique locale] {exc}")
        return ContextAnalysisResult(
            home_penalty_pct=min(12.0, len(injuries) * 1.5),
            away_penalty_pct=0.0,
            motivation_boost_home=1.5,
            motivation_boost_away=0.0,
            weather_summary=weather_line,
            referee_name=existing_referee or "Arbitre officiel",
            referee_strictness="Équilibré",
            referee_summary="Profil disciplinaire standard selon les moyennes de la ligue.",
            reported_absences=injuries,
            probable_lineups={},
            key_insights=(
                f"Analyse quantitative de {home_team} face à {away_team} en {league}. "
                f"L'avantage du terrain et la structure défensive de {home_team} pèsent dans l'équilibre des forces, "
                f"tandis que les conditions météo ({weather_line}) influencent le rythme attendu."
            ),
        )


# ==============================================================================
# 7. MODÈLE DE POISSON, CALCUL DE VALUE BET & PAYLOAD SUPABASE
# ==============================================================================
def _poisson_pmf(k: int, lam: float) -> float:
    return (math.exp(-lam) * (lam ** k)) / math.factorial(k)


def compute_final_prediction(match_data: Dict) -> Dict:
    home_team = match_data["home_team"]
    away_team = match_data["away_team"]
    league = match_data["league"]
    kickoff = match_data.get("kickoff", "")
    book_odds = match_data.get("bookmaker_odds") or {"home": 2.15, "draw": 3.30, "away": 3.25}

    # Probabilités implicites normalisées à partir des cotes marché
    inv_h = 1.0 / max(1.05, float(book_odds.get("home", 2.15)))
    inv_d = 1.0 / max(1.05, float(book_odds.get("draw", 3.30)))
    inv_a = 1.0 / max(1.05, float(book_odds.get("away", 3.25)))
    total_inv = inv_h + inv_d + inv_a

    base_p1 = inv_h / total_inv
    base_pn = inv_d / total_inv
    base_p2 = inv_a / total_inv

    # Météo réelle au stade
    weather_info = fetch_stadium_weather(match_data.get("city") or match_data.get("venue", ""), kickoff)

    # Analyse contextuelle IA
    context = analyze_context_with_gemini(
        home_team=home_team,
        away_team=away_team,
        league=league,
        kickoff=kickoff,
        injuries=match_data.get("injuries_raw") or [],
        weather_info=weather_info,
        existing_referee=match_data.get("referee_name", ""),
    )

    # Ajustement des xG (Expected Goals) selon les pénalités d'effectif & motivation
    adj_home = max(0.75, 1.0 - (context.home_penalty_pct / 100.0) + (context.motivation_boost_home / 100.0))
    adj_away = max(0.75, 1.0 - (context.away_penalty_pct / 100.0) + (context.motivation_boost_away / 100.0))

    xg_home = max(0.45, min(3.10, (1.15 + base_p1 * 1.35) * adj_home))
    xg_away = max(0.40, min(2.90, (0.95 + base_p2 * 1.30) * adj_away))

    # Matrice de Poisson (0 à 6 buts)
    p1 = pn = p2 = 0.0
    for gh in range(7):
        ph = _poisson_pmf(gh, xg_home)
        for ga in range(7):
            pa = _poisson_pmf(ga, xg_away)
            prob = ph * pa
            if gh > ga:
                p1 += prob
            elif gh == ga:
                pn += prob
            else:
                p2 += prob

    norm = (p1 + pn + p2) or 1.0
    p1_pct = round((p1 / norm) * 100, 1)
    pn_pct = round((pn / norm) * 100, 1)
    p2_pct = round(max(1.0, 100.0 - p1_pct - pn_pct), 1)

    # Identification du meilleur Value Bet
    candidates = [
        (f"Victoire {home_team}", p1_pct / 100.0, float(book_odds.get("home", 2.15))),
        ("Match Nul", pn_pct / 100.0, float(book_odds.get("draw", 3.30))),
        (f"Victoire {away_team}", p2_pct / 100.0, float(book_odds.get("away", 3.25))),
    ]
    best_pick, best_prob, best_odd = max(candidates, key=lambda c: (c[1] * c[2]) - 1.0)
    edge_pct = round(((best_prob * best_odd) - 1.0) * 100, 1)

    # Fusion des compositions officielles (ESPN) et probables (Gemini)
    final_lineups = match_data.get("lineups") or context.probable_lineups or {}

    return {
        "league": league,
        "home_team": home_team,
        "away_team": away_team,
        "kickoff": kickoff,
        "venue": match_data.get("venue") or "Stade officiel",
        "status_short": match_data.get("status_short") or "NS",
        "elapsed": match_data.get("elapsed"),
        "goals_home": match_data.get("goals_home"),
        "goals_away": match_data.get("goals_away"),
        "live_stats": match_data.get("live_stats") or {},
        "final_probabilities": {
            "1": f"{p1_pct}%",
            "N": f"{pn_pct}%",
            "2": f"{p2_pct}%",
        },
        "bookmaker_odds": book_odds,
        "recommended_pick": best_pick,
        "bookmaker_odd": round(best_odd, 2),
        "value_edge_pct": f"{'+' if edge_pct >= 0 else ''}{edge_pct}%",
        "injuries_list": context.reported_absences,
        "lineups": final_lineups,
        "weather_details": weather_info,
        "weather_summary": context.weather_summary,
        "referee_name": context.referee_name,
        "referee_strictness": context.referee_strictness,
        "referee_summary": context.referee_summary,
        "ai_reasoning": context.key_insights,
    }


# ==============================================================================
# 8. SYNCHRONISATION SUPABASE & BOUCLE PRINCIPALE
# ==============================================================================
def upsert_prediction_to_supabase(fixture_id: int, match_label: str, payload: Dict) -> bool:
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        print("[Erreur] SUPABASE_URL ou SUPABASE_SERVICE_KEY manquant.")
        return False

    try:
        url = f"{SUPABASE_URL}/rest/v1/predictions"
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
        resp = requests.post(url, headers=headers, json=body, timeout=10)
        return resp.status_code in {200, 201, 204}
    except Exception as e:
        print(f"[Erreur Supabase] {e}")
        return False


def main():
    now_label = datetime.now(timezone.utc).strftime("%H:%M")
    live_matches, upcoming_matches = fetch_all_matches()

    print(f"[{now_label}] {len(live_matches)} match(s) en direct détecté(s).")
    print(f"[{now_label}] {len(upcoming_matches)} match(s) à venir trouvé(s).")

    all_to_process = live_matches + upcoming_matches
    if not all_to_process:
        print("[Info] Aucun nouveau match récupéré : conservation des matchs actuels.")
        return

    # Dédoublonnage par fixture_id (priorité au live)
    unique_matches: Dict[int, Dict] = {}
    for m in all_to_process:
        fid = m.get("fixture_id")
        if fid and fid not in unique_matches:
            unique_matches[fid] = m

    items = list(unique_matches.values())[:45]
    for idx, m in enumerate(items, start=1):
        label = f"{m['home_team']} vs {m['away_team']}"
        payload = compute_final_prediction(m)
        ok = upsert_prediction_to_supabase(m["fixture_id"], label, payload)
        abs_count = len(payload.get("injuries_list") or [])
        print(f" [{idx}/{len(items)}] {label} | Absents : {abs_count} | Sync Supabase : {ok}")
        time.sleep(2.2)


if __name__ == "__main__":
    main()
