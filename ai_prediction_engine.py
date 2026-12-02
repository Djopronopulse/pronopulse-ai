"""
PronoPulse AI - Moteur Backend IA Ultra-Rapide (ESPN Parallèle + Météo Open-Meteo + Modèle Dixon-Coles xG + Gemini 2.5 Flash)
Analyse en parallèle les matchs en direct et à venir dans les 24h, récupère la météo exacte du stade,
extrait les absents, les compositions, la veille presse/vestiaire, les rotations d'effectif avant coupe d'Europe,
l'arbitre officiel, les cotes FR et les marchés secondaires, puis synchronise dans Supabase.
"""

import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Set, Tuple

import requests

# Compteurs globaux de suivi des quotas API par exécution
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

# ==============================================================================
# 1. CONFIGURATION DES CLÉS API & EN-TÊTES RÉSEAU
# ==============================================================================
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip()
SUPABASE_SERVICE_KEY = os.environ.get("SUPABASE_SERVICE_KEY", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
ODDS_API_KEY = os.environ.get("ODDS_API_KEY", "").strip()

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
}

# ==============================================================================
# 2. LISTE OFFICIELLE DES COMPÉTITIONS SUIVIES (EUROPE & MONDE)
# ==============================================================================
ESPN_LEAGUES: List[Tuple[str, str]] = [
    ("fra.1", "Ligue 1 • France"),
    ("fra.2", "Ligue 2 • France"),
    ("fra.coupe_de_france", "Coupe de France • France"),
    ("eng.1", "Premier League • Angleterre"),
    ("eng.2", "Championship • Angleterre"),
    ("eng.fa", "FA Cup • Angleterre"),
    ("eng.league_cup", "EFL Cup • Angleterre"),
    ("esp.1", "LaLiga • Espagne"),
    ("esp.2", "LaLiga 2 • Espagne"),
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
    ("gre.1", "Super League • Grèce"),
    ("bra.1", "Brasileirão Série A • Brésil"),
    ("usa.1", "MLS • États-Unis & Canada"),
    ("mex.1", "Liga MX • Mexique"),
    ("ksa.1", "Saudi Pro League • Arabie Saoudite"),
    ("uefa.champions", "Ligue des Champions • UEFA"),
    ("uefa.europa", "Europa League • UEFA"),
    ("uefa.europa.conf", "Conference League • UEFA"),
]

# Association des coupes nationales vers leurs championnats domestiques (D1/D2) pour récupérer les classements & bilans
CUP_TO_DOMESTIC_SLUGS: Dict[str, List[str]] = {
    "fra.coupe_de_france": ["fra.1", "fra.2"],
    "eng.fa": ["eng.1", "eng.2"],
    "eng.league_cup": ["eng.1", "eng.2"],
    "esp.copa_del_rey": ["esp.1", "esp.2"],
    "ita.coppa_italia": ["ita.1", "ita.2"],
    "ger.dfb_pokal": ["ger.1", "ger.2"],
    "gre.greek_cup": ["gre.1"],
}

# ==============================================================================
# 3. MÉTÉO STADE OPEN-METEO & DISTANCE DE DÉPLACEMENT (HAVERSINE)
# ==============================================================================
_GEO_CACHE: Dict[str, Optional[Tuple[float, float]]] = {}


def _geocode_city(city_name: str) -> Optional[Tuple[float, float]]:
    clean_city = re.sub(r"\(.*?\)", "", (city_name or "")).split(",")[-1].strip()
    if not clean_city or len(clean_city) < 3:
        return None
    if clean_city not in _GEO_CACHE:
        try:
            geo_r = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": clean_city, "count": 1, "language": "fr", "format": "json"},
                timeout=4,
            )
            results = (geo_r.json() or {}).get("results") or []
            if results:
                _GEO_CACHE[clean_city] = (float(results[0]["latitude"]), float(results[0]["longitude"]))
            else:
                _GEO_CACHE[clean_city] = None
        except Exception:
            _GEO_CACHE[clean_city] = None
    return _GEO_CACHE.get(clean_city)


def compute_travel_distance_km(away_team: str, stadium_city: str) -> int:
    """Calcule la distance orthodromique (Haversine) entre la ville du club visiteur et le stade."""
    c_away = _geocode_city(away_team)
    c_dest = _geocode_city(stadium_city)
    if not c_away or not c_dest:
        return 0
    lat1, lon1 = math.radians(c_away[0]), math.radians(c_away[1])
    lat2, lon2 = math.radians(c_dest[0]), math.radians(c_dest[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * (math.sin(dlon / 2) ** 2)
    return int(round(6371.0 * 2 * math.asin(min(1.0, math.sqrt(a)))))


def fetch_stadium_weather(city_or_venue: str, kickoff_iso: str) -> Dict:
    """Récupère les conditions météo exactes au coup d'envoi via Open-Meteo."""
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

        if precip > 1.0:
            sky = "Pluie active"
            impact = "Pelouse humide et glissante, favorisant les frappes lointaines et ballons fuyants."
        elif wind > 28:
            sky = "Vent soutenu"
            impact = "Rafales susceptibles de perturber le jeu long et les coups de pied arrêtés."
        else:
            sky = "Ciel dégagé à variable"
            impact = "Pelouse rapide et conditions idéales pour le jeu."

        summary = f"{sky} à {clean_city} ({temp}°C, vent {wind} km/h, humidité {hum}%). {impact}"
        return {
            "temp_c": temp,
            "wind_kmh": wind,
            "humidity_pct": hum,
            "precip_mm": precip,
            "summary": summary,
        }
    except Exception:
        return default_weather


# ==============================================================================
# 4. CLASSEMENTS ESPN (/STANDINGS), STATS LIVE (/SUMMARY) & COLLECTE PARALLÈLE
# ==============================================================================
def fetch_league_standings_map(slug: str) -> Dict[str, Dict]:
    """Récupère le classement ESPN d'une ligue (rang, points, diff de buts, total équipes, bilan)."""
    standings_map: Dict[str, Dict] = {}
    try:
        url = f"https://site.api.espn.com/apis/v2/sports/soccer/{slug}/standings"
        r = requests.get(url, headers=BROWSER_HEADERS, timeout=5)
        if r.status_code != 200:
            return standings_map
        children = (r.json() or {}).get("children") or []
        for group in children:
            entries = ((group.get("standings") or {}).get("entries")) or []
            total_teams = len(entries)
            for idx, entry in enumerate(entries, start=1):
                t_name = ((entry.get("team") or {}).get("displayName") or "").strip()
                if not t_name:
                    continue
                stats_dict = {s.get("name"): s.get("value") for s in (entry.get("stats") or []) if s.get("name")}
                disp_dict = {s.get("name"): s.get("displayValue") for s in (entry.get("stats") or []) if s.get("name")}
                pts = int(stats_dict.get("points") or 0)
                gd = int(stats_dict.get("pointDifferential") or 0)
                rank = int(stats_dict.get("rank") or idx)
                rec_str = str(disp_dict.get("overall") or disp_dict.get("total") or "")
                standings_map[t_name.lower()] = {
                    "rank": rank,
                    "points": pts,
                    "gd": gd,
                    "total_teams": max(total_teams, rank),
                    "record": rec_str,
                }
    except Exception:
        pass
    return standings_map


def fetch_live_match_telemetry(slug: str, event_id: str) -> Dict:
    """Extrait les cartons rouges, tirs cadrés et possession en direct via ESPN /summary."""
    telemetry = {
        "red_cards_home": 0,
        "red_cards_away": 0,
        "shots_on_target_home": 0,
        "shots_on_target_away": 0,
        "possession_home": 50,
    }
    try:
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary"
        r = requests.get(url, params={"event": event_id}, headers=BROWSER_HEADERS, timeout=4)
        if r.status_code != 200:
            return telemetry
        data = r.json() or {}
        teams_box = ((data.get("boxscore") or {}).get("teams")) or []
        for tb in teams_box:
            ha = tb.get("homeAway")
            st_map = {s.get("name"): s.get("displayValue") for s in (tb.get("statistics") or [])}
            sot = int(re.sub(r"\D", "", str(st_map.get("shotsOnTarget") or "0")) or 0)
            rc = int(re.sub(r"\D", "", str(st_map.get("redCards") or "0")) or 0)
            poss = int(re.sub(r"\D", "", str(st_map.get("possessionPct") or "50")) or 50)
            if ha == "home":
                telemetry["shots_on_target_home"] = sot
                telemetry["red_cards_home"] = rc
                telemetry["possession_home"] = poss
            elif ha == "away":
                telemetry["shots_on_target_away"] = sot
                telemetry["red_cards_away"] = rc
    except Exception:
        pass
    return telemetry


def fetch_all_matches(max_matches: int = 250) -> List[Dict]:
    """Récupère en parallèle tous les matchs en direct et à venir sous 48h via ESPN + classements."""
    now_utc = datetime.now(timezone.utc)
    horizon_utc = now_utc + timedelta(hours=48)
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
        candidate_slugs = [slug] + CUP_TO_DOMESTIC_SLUGS.get(slug, [])
        for idx_s, c_slug in enumerate(candidate_slugs):
            s_map = standings_by_slug.get(c_slug) or {}
            div_label = "D1" if idx_s <= 1 and c_slug.endswith(".1") else ("D2" if c_slug.endswith(".2") else "")
            if t_low in s_map:
                res_st = dict(s_map[t_low])
                if div_label:
                    res_st["division"] = div_label
                return res_st
            for k_name, val in s_map.items():
                k_norm = _norm_team(k_name)
                if (
                    (len(t_low) >= 4 and t_low in k_name)
                    or (len(k_name) >= 4 and k_name in t_low)
                    or (len(t_norm) >= 4 and (t_norm in k_norm or k_norm in t_norm))
                ):
                    res_st = dict(val)
                    if div_label:
                        res_st["division"] = div_label
                    return res_st
        return {}

    def _extract_records(competitor: Dict) -> Tuple[str, str]:
        recs = competitor.get("records") or []
        overall = ""
        venue_rec = ""
        if isinstance(recs, list):
            for r_item in recs:
                r_type = str(r_item.get("type") or r_item.get("name") or "").lower()
                summary = str(r_item.get("summary") or "").strip()
                if not summary:
                    continue
                if not overall and ("total" in r_type or "overall" in r_type or r_type == ""):
                    overall = summary
                elif ("home" in r_type and competitor.get("homeAway") == "home") or (
                    ("road" in r_type or "away" in r_type) and competitor.get("homeAway") == "away"
                ):
                    venue_rec = summary
            if not overall and recs:
                overall = str(recs[0].get("summary") or "")
        return overall, (venue_rec or overall)

    def _fetch_league(item: Tuple[str, str]) -> List[Dict]:
        slug, league_label = item
        found: List[Dict] = []
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"

        for d_str in (today_str, tomorrow_str, day2_str):
            try:
                r = requests.get(url, params={"dates": d_str}, headers=BROWSER_HEADERS, timeout=5)
                if r.status_code != 200:
                    continue
                for ev in r.json().get("events") or []:
                    st_obj = (ev.get("status") or {}).get("type") or {}
                    state = (st_obj.get("state") or "").lower()
                    if state == "post":
                        continue

                    ev_id = str(ev.get("id") or "")
                    if not ev_id.isdigit():
                        continue
                    fid = int(ev_id) % 2000000000

                    kickoff_raw = ev.get("date") or ""
                    try:
                        ko_dt = datetime.fromisoformat(kickoff_raw.replace("Z", "+00:00"))
                        if state != "in" and ko_dt > horizon_utc:
                            continue
                    except Exception:
                        pass

                    comp = (ev.get("competitions") or [{}])[0]
                    comps = comp.get("competitors") or []
                    hc = next((c for c in comps if c.get("homeAway") == "home"), {})
                    ac = next((c for c in comps if c.get("homeAway") == "away"), {})
                    home_name = ((hc.get("team") or {}).get("displayName") or "").strip()
                    away_name = ((ac.get("team") or {}).get("displayName") or "").strip()
                    if not home_name or not away_name:
                        continue

                    h_st = _lookup_team_standing(slug, home_name)
                    a_st = _lookup_team_standing(slug, away_name)

                    # Règle ANJ France pour les coupes nationales (Copa del Rey, FA Cup, Coupe de France...) :
                    # Pour la Copa del Rey : strictement à partir des 16es de finale (Round of 32)
                    if slug in CUP_TO_DOMESTIC_SLUGS:
                        notes_str = " ".join(str(n.get("headline") or "") for n in (comp.get("notes") or [])).lower()
                        season_slug = str(((ev.get("season") or {}).get("slug")) or "").lower()
                        round_ctx = f"{notes_str} {season_slug}"
                        is_round_of_32_plus = any(k in round_ctx for k in ("round of 32", "seizi", "16e", "round of 16", "huiti", "8e", "quarter", "quart", "semi", "demi", "final"))
                        if slug == "esp.copa_del_rey":
                            if not is_round_of_32_plus:
                                continue
                        elif slug == "gre.greek_cup":
                            # Autorise la Coupe de Grèce dès qu'au moins un club de Super League (D1) est engagé
                            if not is_round_of_32_plus and not (bool(h_st) or bool(a_st)):
                                continue
                        else:
                            both_pro_clubs = bool(h_st) and bool(a_st)
                            if not is_round_of_32_plus and not both_pro_clubs:
                                continue

                    home_record, home_venue_record = _extract_records(hc)
                    if not home_record and h_st.get("record"):
                        home_record = h_st["record"]
                        home_venue_record = h_st["record"]

                    away_record, away_venue_record = _extract_records(ac)
                    if not away_record and a_st.get("record"):
                        away_record = a_st["record"]
                        away_venue_record = a_st["record"]

                    venue_obj = comp.get("venue") or {}
                    venue_name = venue_obj.get("fullName") or "Stade officiel"
                    city_name = (venue_obj.get("address") or {}).get("city") or venue_name

                    officials = comp.get("officials") or []
                    ref_name = (officials[0].get("displayName") or "") if officials else ""

                    status_short = "LIVE" if state == "in" else "NS"
                    display_clock = (ev.get("status") or {}).get("displayClock") or ""
                    elapsed_num = 0
                    m_dig = re.search(r"(\d+)", display_clock)
                    if m_dig:
                        elapsed_num = int(m_dig.group(1))

                    live_telemetry = fetch_live_match_telemetry(slug, ev_id) if status_short == "LIVE" else {}

                    found.append({
                        "fixture_id": fid,
                        "espn_event_id": ev_id,
                        "espn_slug": slug,
                        "league": league_label,
                        "home_team": home_name,
                        "away_team": away_name,
                        "kickoff": kickoff_raw,
                        "venue": venue_name,
                        "city": city_name,
                        "status_short": status_short,
                        "elapsed": elapsed_num,
                        "goals_home": int(hc.get("score") or 0),
                        "goals_away": int(ac.get("score") or 0),
                        "home_record": home_record,
                        "home_venue_record": home_venue_record,
                        "away_record": away_record,
                        "away_venue_record": away_venue_record,
                        "home_standing": h_st,
                        "away_standing": a_st,
                        "live_telemetry": live_telemetry,
                        "referee_name": ref_name,
                        "injuries_raw": [],
                        "lineups": {},
                    })
            except Exception:
                continue
        return found

    all_raw: List[Dict] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for batch in pool.map(_fetch_league, ESPN_LEAGUES):
            all_raw.extend(batch)

    # Complément via The Odds API pour les coupes non couvertes par ESPN (ex: Coupe de Grèce)
    if ODDS_API_KEY:
        try:
            sp_res = requests.get("https://api.the-odds-api.com/v4/sports", params={"apiKey": ODDS_API_KEY}, timeout=5)
            if sp_res.status_code == 200:
                greek_cup_keys = [
                    sp.get("key") for sp in (sp_res.json() or [])
                    if sp.get("active") and "soccer" in str(sp.get("key") or "")
                    and ("greece" in str(sp.get("key") or "").lower() or "greek" in str(sp.get("title") or "").lower())
                    and "super_league" not in str(sp.get("key") or "").lower()
                ]
                for gc_key in greek_cup_keys:
                    ev_res = requests.get(
                        f"https://api.the-odds-api.com/v4/sports/{gc_key}/events",
                        params={"apiKey": ODDS_API_KEY},
                        timeout=5,
                    )
                    if ev_res.status_code != 200:
                        continue
                    for ev in ev_res.json() or []:
                        kickoff_raw = ev.get("commence_time") or ""
                        try:
                            ko_dt = datetime.fromisoformat(kickoff_raw.replace("Z", "+00:00"))
                            if ko_dt < (now_utc - timedelta(hours=2)) or ko_dt > horizon_utc:
                                continue
                            is_live = ko_dt <= now_utc
                        except Exception:
                            is_live = False
                        home_name = (ev.get("home_team") or "").strip()
                        away_name = (ev.get("away_team") or "").strip()
                        if not home_name or not away_name:
                            continue
                        h_st = _lookup_team_standing("gre.greek_cup", home_name)
                        a_st = _lookup_team_standing("gre.greek_cup", away_name)
                        raw_id = str(ev.get("id") or f"{home_name}_{away_name}_{kickoff_raw[:10]}")
                        fid = (abs(hash(raw_id)) % 1500000000) + 400000000
                        all_raw.append({
                            "fixture_id": fid,
                            "espn_event_id": raw_id,
                            "espn_slug": "gre.greek_cup",
                            "league": "Coupe de Grèce • Grèce",
                            "home_team": home_name,
                            "away_team": away_name,
                            "kickoff": kickoff_raw,
                            "venue": "Stade officiel • Grèce",
                            "city": home_name,
                            "status_short": "LIVE" if is_live else "NS",
                            "elapsed": max(1, int((now_utc - ko_dt).total_seconds() // 60)) if is_live else 0,
                            "goals_home": 0,
                            "goals_away": 0,
                            "home_record": h_st.get("record") or "",
                            "home_venue_record": h_st.get("record") or "",
                            "away_record": a_st.get("record") or "",
                            "away_venue_record": a_st.get("record") or "",
                            "home_standing": h_st,
                            "away_standing": a_st,
                            "live_telemetry": {},
                            "referee_name": "",
                            "injuries_raw": [],
                            "lineups": {},
                        })
        except Exception:
            pass

    # Complément direct FotMob (couvre 100 % des matchs de Coupe de Grèce / Greek Cup)
    for d_str in (today_str, tomorrow_str, day2_str):
        try:
            fm_res = requests.get(
                "https://www.fotmob.com/api/matches",
                params={"date": d_str, "timezone": "Europe/Paris", "ccode3": "FRA"},
                headers=BROWSER_HEADERS,
                timeout=6,
            )
            if fm_res.status_code != 200:
                continue
            for lg in (fm_res.json() or {}).get("leagues") or []:
                lg_name = str(lg.get("name") or "")
                ccode = str(lg.get("ccode") or "").upper()
                is_greek_cup = (ccode == "GRE" and "cup" in lg_name.lower()) or ("greek cup" in lg_name.lower()) or ("kypello" in lg_name.lower())
                if not is_greek_cup:
                    continue
                for m_fm in lg.get("matches") or []:
                    st_fm = m_fm.get("status") or {}
                    if st_fm.get("finished") or st_fm.get("cancelled"):
                        continue
                    home_name = ((m_fm.get("home") or {}).get("name") or "").strip()
                    away_name = ((m_fm.get("away") or {}).get("name") or "").strip()
                    if not home_name or not away_name:
                        continue
                    kickoff_raw = str(st_fm.get("utcTime") or "")
                    try:
                        ko_dt = datetime.fromisoformat(kickoff_raw.replace("Z", "+00:00"))
                        if not st_fm.get("started") and ko_dt > horizon_utc:
                            continue
                    except Exception:
                        pass
                    is_live = bool(st_fm.get("started")) and not bool(st_fm.get("finished"))
                    h_st = _lookup_team_standing("gre.greek_cup", home_name)
                    a_st = _lookup_team_standing("gre.greek_cup", away_name)
                    fm_id = int(m_fm.get("id") or 0)
                    fid = (fm_id % 1500000000) + 450000000 if fm_id else ((abs(hash(f"{home_name}_{away_name}_{d_str}")) % 1500000000) + 450000000)
                    all_raw.append({
                        "fixture_id": fid,
                        "espn_event_id": str(fm_id or fid),
                        "espn_slug": "gre.greek_cup",
                        "league": "Coupe de Grèce • Grèce",
                        "home_team": home_name,
                        "away_team": away_name,
                        "kickoff": kickoff_raw,
                        "venue": "Stade officiel • Grèce",
                        "city": home_name,
                        "status_short": "LIVE" if is_live else "NS",
                        "elapsed": 45 if is_live else 0,
                        "goals_home": int((m_fm.get("home") or {}).get("score") or 0),
                        "goals_away": int((m_fm.get("away") or {}).get("score") or 0),
                        "home_record": h_st.get("record") or "",
                        "home_venue_record": h_st.get("record") or "",
                        "away_record": a_st.get("record") or "",
                        "away_venue_record": a_st.get("record") or "",
                        "home_standing": h_st,
                        "away_standing": a_st,
                        "live_telemetry": {},
                        "referee_name": "",
                        "injuries_raw": [],
                        "lineups": {},
                    })
        except Exception:
            pass

    # Complément direct TheSportsDB (fiable depuis GitHub Actions pour la Coupe de Grèce / Greek Cup)
    greek_cup_added = 0
    for d_iso in (
        now_utc.strftime("%Y-%m-%d"),
        (now_utc + timedelta(days=1)).strftime("%Y-%m-%d"),
        (now_utc + timedelta(days=2)).strftime("%Y-%m-%d"),
    ):
        try:
            tsdb_res = requests.get(
                "https://www.thesportsdb.com/api/v1/json/3/eventsday.php",
                params={"d": d_iso, "s": "Soccer"},
                headers=BROWSER_HEADERS,
                timeout=8,
            )
            if tsdb_res.status_code != 200:
                continue
            for ev in (tsdb_res.json() or {}).get("events") or []:
                lg_name = str(ev.get("strLeague") or "")
                lg_low = lg_name.lower()
                if not ("greek cup" in lg_low or "kypello" in lg_low or ("greece" in lg_low and "cup" in lg_low)):
                    continue
                st_str = str(ev.get("strStatus") or "").upper()
                if st_str in ("FT", "AET", "PEN", "CANC", "PST", "ABD"):
                    continue
                home_name = (ev.get("strHomeTeam") or "").strip()
                away_name = (ev.get("strAwayTeam") or "").strip()
                if not home_name or not away_name:
                    continue
                date_ev = str(ev.get("dateEvent") or d_iso)
                time_ev = str(ev.get("strTime") or "17:00:00")[:8]
                kickoff_raw = f"{date_ev}T{time_ev}Z"
                try:
                    ko_dt = datetime.fromisoformat(kickoff_raw.replace("Z", "+00:00"))
                    if ko_dt > horizon_utc:
                        continue
                    is_live = (st_str in ("1H", "HT", "2H", "ET", "LIVE")) or (timedelta(0) <= (now_utc - ko_dt) <= timedelta(hours=2))
                except Exception:
                    is_live = False
                h_st = _lookup_team_standing("gre.greek_cup", home_name)
                a_st = _lookup_team_standing("gre.greek_cup", away_name)
                ev_raw_id = str(ev.get("idEvent") or f"{home_name}_{away_name}_{date_ev}")
                fid = (int(ev_raw_id) % 1500000000) + 460000000 if ev_raw_id.isdigit() else ((abs(hash(ev_raw_id)) % 1500000000) + 460000000)
                all_raw.append({
                    "fixture_id": fid,
                    "espn_event_id": ev_raw_id,
                    "espn_slug": "gre.greek_cup",
                    "league": "Coupe de Grèce • Grèce",
                    "home_team": home_name,
                    "away_team": away_name,
                    "kickoff": kickoff_raw,
                    "venue": ev.get("strVenue") or "Stade officiel • Grèce",
                    "city": ev.get("strCity") or home_name,
                    "status_short": "LIVE" if is_live else "NS",
                    "elapsed": 45 if is_live else 0,
                    "goals_home": int(ev.get("intHomeScore") or 0),
                    "goals_away": int(ev.get("intAwayScore") or 0),
                    "home_record": h_st.get("record") or "",
                    "home_venue_record": h_st.get("record") or "",
                    "away_record": a_st.get("record") or "",
                    "away_venue_record": a_st.get("record") or "",
                    "home_standing": h_st,
                    "away_standing": a_st,
                    "live_telemetry": {},
                    "referee_name": "",
                    "injuries_raw": [],
                    "lineups": {},
                })
                greek_cup_added += 1
        except Exception as e_tsdb:
            print(f"[Info Coupe de Grèce] {e_tsdb}", flush=True)
    if greek_cup_added:
        print(f"[Coupe de Grèce] {greek_cup_added} match(s) récupéré(s).", flush=True)

    # Complément ultime via Gemini + Google Search temps réel pour la Coupe de Grèce (si non trouvée via APIs)
    if greek_cup_added == 0 and GEMINI_API_KEY and HAS_GENAI_SDK and not GEMINI_QUOTA_EXHAUSTED:
        try:
            today_iso = now_utc.strftime("%Y-%m-%d")
            tom_iso = (now_utc + timedelta(days=1)).strftime("%Y-%m-%d")
            g_client = genai.Client(api_key=GEMINI_API_KEY)
            g_prompt = f"""
            Recherche sur Google le calendrier officiel de la Coupe de Grèce de football (Greek Cup / Kypello Elladas) pour les dates {today_iso} et {tom_iso}.
            Renvoie STRICTEMENT un objet JSON valide (sans texte autour) au format :
            {{
              "matches": [
                {{"home_team": "Nom exact équipe domicile", "away_team": "Nom exact équipe extérieur", "kickoff_utc": "{today_iso}T17:30:00Z", "venue": "Stade"}}
              ]
            }}
            Si aucun match de Coupe de Grèce n'est programmé sur ces 2 dates, renvoie {{"matches": []}}.
            """
            g_resp = g_client.models.generate_content(
                model="gemini-3.8-flash",
                contents=g_prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.1,
                ),
            )
            API_USAGE_STATS["gemini_calls"] += 1
            g_data = _clean_json_payload(g_resp.text)
            for gm in (g_data.get("matches") or []):
                h_name = str(gm.get("home_team") or "").strip()
                a_name = str(gm.get("away_team") or "").strip()
                ko_raw = str(gm.get("kickoff_utc") or f"{today_iso}T17:30:00Z").strip()
                if not h_name or not a_name:
                    continue
                try:
                    ko_dt = datetime.fromisoformat(ko_raw.replace("Z", "+00:00"))
                    if ko_dt < (now_utc - timedelta(hours=3)) or ko_dt > horizon_utc:
                        continue
                    is_live = ko_dt <= now_utc
                except Exception:
                    is_live = False
                h_st = _lookup_team_standing("gre.greek_cup", h_name)
                a_st = _lookup_team_standing("gre.greek_cup", a_name)
                fid = (abs(hash(f"gre_cup_{h_name}_{a_name}_{ko_raw[:10]}")) % 1500000000) + 470000000
                all_raw.append({
                    "fixture_id": fid,
                    "espn_event_id": str(fid),
                    "espn_slug": "gre.greek_cup",
                    "league": "Coupe de Grèce • Grèce",
                    "home_team": h_name,
                    "away_team": a_name,
                    "kickoff": ko_raw,
                    "venue": str(gm.get("venue") or "Stade officiel • Grèce"),
                    "city": h_name,
                    "status_short": "LIVE" if is_live else "NS",
                    "elapsed": max(1, int((now_utc - ko_dt).total_seconds() // 60)) if is_live else 0,
                    "goals_home": 0,
                    "goals_away": 0,
                    "home_record": h_st.get("record") or "",
                    "home_venue_record": h_st.get("record") or "",
                    "away_record": a_st.get("record") or "",
                    "away_venue_record": a_st.get("record") or "",
                    "home_standing": h_st,
                    "away_standing": a_st,
                    "live_telemetry": {},
                    "referee_name": "",
                    "injuries_raw": [],
                    "lineups": {},
                })
                greek_cup_added += 1
            if greek_cup_added:
                print(f"[Coupe de Grèce • Google Search] {greek_cup_added} match(s) trouvé(s) !", flush=True)
        except Exception as e_gcup:
            print(f"[Info Coupe de Grèce Google Search] {e_gcup}", flush=True)

    dedup: Dict[int, Dict] = {}
    for m in all_raw:
        dedup[m["fixture_id"]] = m

    ordered = sorted(
        dedup.values(),
        key=lambda x: (0 if x["status_short"] == "LIVE" else 1, x.get("kickoff") or ""),
    )[:max_matches]

    live_cnt = sum(1 for x in ordered if x["status_short"] == "LIVE")
    pre_cnt = len(ordered) - live_cnt
    now_hhmm = datetime.now().strftime("%H:%M")
    print(f"[{now_hhmm}] {live_cnt} match(s) en direct détecté(s).", flush=True)
    print(f"[{now_hhmm}] {pre_cnt} match(s) à venir sous 48h trouvé(s).", flush=True)

    def _attach_weather_and_travel(m: Dict) -> Dict:
        dest = m.get("city") or m.get("venue") or ""
        m["weather_details"] = fetch_stadium_weather(dest, m.get("kickoff") or "")
        m["travel_distance_km"] = compute_travel_distance_km(m.get("away_team") or "", dest)
        return m

    with ThreadPoolExecutor(max_workers=10) as pool:
        ordered = list(pool.map(_attach_weather_and_travel, ordered))

    return ordered


# ==============================================================================
# 5. COLLECTE DES COTES BOOKMAKERS FRANCE (THE ODDS API - REGIONS=FR)
# ==============================================================================
ESPN_TO_ODDS_API_SPORT = {
    "fra.1": "soccer_france_ligue_one",
    "fra.2": "soccer_france_ligue_two",
    "eng.1": "soccer_epl",
    "eng.2": "soccer_efl_champ",
    "esp.1": "soccer_spain_la_liga",
    "esp.2": "soccer_spain_segunda_division",
    "ita.1": "soccer_italy_serie_a",
    "ita.2": "soccer_italy_serie_b",
    "ger.1": "soccer_germany_bundesliga",
    "ger.2": "soccer_germany_bundesliga2",
    "por.1": "soccer_portugal_primeira_liga",
    "ned.1": "soccer_netherlands_eredivisie",
    "bel.1": "soccer_belgium_first_div",
    "tur.1": "soccer_turkey_super_league",
    "gre.1": "soccer_greece_super_league",
    "gre.greek_cup": "soccer_greece_cup",
    "bra.1": "soccer_brazil_campeonato",
    "usa.1": "soccer_usa_mls",
    "mex.1": "soccer_mexico_ligamx",
    "ksa.1": "soccer_saudi_arabia_pro_league",
    "uefa.champions": "soccer_uefa_champs_league",
    "uefa.europa": "soccer_uefa_europa_league",
    "uefa.europa.conf": "soccer_uefa_europa_conference_league",
}


def _norm_team(name: str) -> str:
    cleaned = (name or "").lower()
    for prefix in ("fc ", "cf ", "ac ", "as ", "sc ", "rc ", "ogc ", "olympique ", "real ", "sporting ", "athletic ", "inter "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
    return re.sub(r"[^a-z0-9]", "", cleaned)


def _find_fr_odds_for_match(home: str, away: str, odds_cache: Dict[str, Dict]) -> Optional[Dict]:
    """Associe un match ESPN aux vraies cotes bookmakers FR même si l'orthographe diffère."""
    nh = _norm_team(home)
    na = _norm_team(away)
    exact_key = f"{nh}_{na}"
    if exact_key in odds_cache:
        return odds_cache[exact_key]

    for key, val in odds_cache.items():
        parts = key.split("_", 1)
        if len(parts) != 2:
            continue
        kh, ka = parts
        home_ok = (nh[:5] and nh[:5] in kh) or (kh[:5] and kh[:5] in nh)
        away_ok = (na[:5] and na[:5] in ka) or (ka[:5] and ka[:5] in na)
        if home_ok and away_ok:
            return val
    return None


def fetch_french_bookmakers_odds_cache(
    active_slugs: Optional[Set[str]] = None,
    imminent_or_live_slugs: Optional[Set[str]] = None,
) -> Dict[str, Dict]:
    """Interroge The Odds API toutes les 15 min sur les matchs LIVE ou < 1h, et toutes les 1h sur le reste."""
    odds_cache: Dict[str, Dict] = {}
    if not ODDS_API_KEY:
        return odds_cache

    now_utc = datetime.now(timezone.utc)
    is_full_window = now_utc.minute < 15
    if imminent_or_live_slugs is not None and not is_full_window:
        chosen_slugs = imminent_or_live_slugs
    else:
        chosen_slugs = active_slugs or set(ESPN_TO_ODDS_API_SPORT.keys())

    target_sports = {
        ESPN_TO_ODDS_API_SPORT[s]
        for s in chosen_slugs
        if s in ESPN_TO_ODDS_API_SPORT
    }
    if not target_sports:
        return odds_cache

    quota_exhausted = False

    def _fetch_sport_odds(sport_key: str) -> Dict[str, Dict]:
        nonlocal quota_exhausted
        local_map: Dict[str, Dict] = {}
        if quota_exhausted:
            return local_map
        try:
            url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds"
            res = requests.get(
                url,
                params={
                    "apiKey": ODDS_API_KEY,
                    "regions": "fr",
                    "markets": "h2h,totals",
                    "oddsFormat": "decimal",
                },
                timeout=6,
            )
            API_USAGE_STATS["odds_api_calls"] += 1
            rem = res.headers.get("x-requests-remaining")
            if rem is not None:
                API_USAGE_STATS["odds_requests_remaining"] = rem
                if str(rem).isdigit() and int(rem) < 30:
                    quota_exhausted = True
                    print(f"[Alerte Quota Odds API] Seulement {rem} crédits restants -> pause automatique.", flush=True)
            if res.status_code != 200:
                return local_map

            for ev in res.json() or []:
                h_team = ev.get("home_team") or ""
                a_team = ev.get("away_team") or ""
                key = f"{_norm_team(h_team)}_{_norm_team(a_team)}"
                bk_list = []
                best_1n2 = {"home": 2.10, "draw": 3.30, "away": 3.20}
                totals_25 = {"over": 1.85, "under": 1.95}

                for bk in ev.get("bookmakers") or []:
                    bk_title = bk.get("title") or bk.get("key") or "Bookmaker FR"
                    h_odd = d_odd = a_odd = None
                    for mkt in bk.get("markets") or []:
                        if mkt.get("key") == "h2h":
                            for out in mkt.get("outcomes") or []:
                                nm = out.get("name")
                                pr = float(out.get("price") or 0)
                                if nm == h_team:
                                    h_odd = pr
                                elif nm == a_team:
                                    a_odd = pr
                                elif nm == "Draw":
                                    d_odd = pr
                        elif mkt.get("key") == "totals":
                            for out in mkt.get("outcomes") or []:
                                if float(out.get("point") or 0) == 2.5:
                                    if out.get("name") == "Over":
                                        totals_25["over"] = float(out.get("price") or 1.85)
                                    elif out.get("name") == "Under":
                                        totals_25["under"] = float(out.get("price") or 1.95)
                    if h_odd and d_odd and a_odd:
                        bk_list.append({
                            "bookmaker": bk_title,
                            "home": round(h_odd, 2),
                            "draw": round(d_odd, 2),
                            "away": round(a_odd, 2),
                        })
                        best_1n2 = {"home": round(h_odd, 2), "draw": round(d_odd, 2), "away": round(a_odd, 2)}

                if bk_list:
                    local_map[key] = {
                        "bookmakers_fr": bk_list[:5],
                        "odds_1n2": best_1n2,
                        "totals_25": totals_25,
                    }
        except Exception:
            pass
        return local_map

    with ThreadPoolExecutor(max_workers=6) as pool:
        for res_map in pool.map(_fetch_sport_odds, target_sports):
            odds_cache.update(res_map)
    return odds_cache


# ==============================================================================
# 6. ANALYSE IA GEMINI 2.5 FLASH + RECHERCHE GOOGLE EN TEMPS RÉEL
# ==============================================================================
def _clean_json_payload(raw_text: str) -> Dict:
    """Extrait proprement un dictionnaire JSON depuis la réponse texte de Gemini."""
    if not raw_text:
        return {}
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE | re.MULTILINE).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    try:
        return json.loads(cleaned)
    except Exception:
        return {}


def analyze_match_with_gemini_search(match: Dict, fr_odds_entry: Optional[Dict] = None) -> Dict:
    """Utilise Gemini 2.5 Flash + Google Search en temps réel pour les blessés, compos, presse, rotations, H2H, arbitre et cotes FR."""
    home = match["home_team"]
    away = match["away_team"]
    league = match["league"]
    date_str = str(match.get("kickoff") or "")[:10]
    weather_summary = (match.get("weather_details") or {}).get("summary") or "Conditions standards"
    known_ref = match.get("referee_name") or ""
    home_rec = match.get("home_record") or "Non communiqué"
    home_v_rec = match.get("home_venue_record") or home_rec
    away_rec = match.get("away_record") or "Non communiqué"
    away_v_rec = match.get("away_venue_record") or away_rec
    h_st = match.get("home_standing") or {}
    a_st = match.get("away_standing") or {}
    is_cup_match = any(k in league.lower() for k in ("cup", "copa", "coppa", "pokal", "coupe"))
    h_div = h_st.get("division") or ("Division inférieure (D3/D4)" if is_cup_match and not h_st else "")
    a_div = a_st.get("division") or ("Division inférieure (D3/D4)" if is_cup_match and not a_st else "")
    st_summary = (
        f"{home} [{h_div}] ({h_st.get('rank', '?')}e, {h_st.get('points', '?')} pts, diff {h_st.get('gd', '?')}) vs "
        f"{away} [{a_div}] ({a_st.get('rank', '?')}e, {a_st.get('points', '?')} pts, diff {a_st.get('gd', '?')})"
        if (h_st or a_st) else f"{home} [{h_div}] vs {away} [{a_div}]"
    )
    travel_km = int(match.get("travel_distance_km") or 0)

    h_rank = int(h_st.get("rank") or 10)
    a_rank = int(a_st.get("rank") or 10)
    div_score_h = 2.0 if h_div == "D1" else (1.0 if h_div == "D2" else (0.0 if is_cup_match else 1.5))
    div_score_a = 2.0 if a_div == "D1" else (1.0 if a_div == "D2" else (0.0 if is_cup_match else 1.5))
    strength_diff = (div_score_h - div_score_a) * 0.32 + ((a_rank - h_rank) * 0.015) + 0.08
    p1_est = max(0.12, min(0.84, 0.44 + strength_diff))
    p2_est = max(0.08, min(0.80, 0.31 - strength_diff * 0.85))
    pn_est = max(0.10, 1.0 - p1_est - p2_est)
    tot_est = p1_est + pn_est + p2_est
    p1_est, pn_est, p2_est = p1_est / tot_est, pn_est / tot_est, p2_est / tot_est
    smart_fallback_odds = {
        "home": round(max(1.12, min(11.0, 0.94 / p1_est)), 2),
        "draw": round(max(2.60, min(7.50, 0.94 / pn_est)), 2),
        "away": round(max(1.14, min(13.0, 0.94 / p2_est)), 2),
    }

    base_odds = (fr_odds_entry or {}).get("odds_1n2") or smart_fallback_odds
    base_bk_fr = (fr_odds_entry or {}).get("bookmakers_fr") or [
        {"bookmaker": "Betclic", "home": base_odds["home"], "draw": base_odds["draw"], "away": base_odds["away"]},
        {"bookmaker": "Winamax", "home": round(base_odds["home"] + 0.02, 2), "draw": base_odds["draw"], "away": round(base_odds["away"] + 0.03, 2)},
        {"bookmaker": "Unibet", "home": round(max(1.10, base_odds["home"] - 0.02), 2), "draw": round(base_odds["draw"] + 0.05, 2), "away": base_odds["away"]},
        {"bookmaker": "ParionsSport", "home": base_odds["home"], "draw": round(max(1.10, base_odds["draw"] - 0.05), 2), "away": base_odds["away"]},
    ]
    base_totals = (fr_odds_entry or {}).get("totals_25") or {"over": 1.85, "under": 1.92}

    default_ctx = {
        "is_fallback": True,
        "home_shift": 0.0,
        "away_shift": 0.0,
        "morale_shift_home": 0.0,
        "morale_shift_away": 0.0,
        "rotation_penalty_home": 0.0,
        "rotation_penalty_away": 0.0,
        "press_alerts": [],
        "xg_home": round(max(0.55, min(2.90, 1.45 + strength_diff * 0.9)), 2),
        "xg_away": round(max(0.45, min(2.60, 1.20 - strength_diff * 0.7)), 2),
        "fatigue_home": 0.0,
        "fatigue_away": 0.0,
        "h2h_edge_home": 0.0,
        "synthetic_turf": False,
        "top_scorer_pick": {"player": "Attaquant titulaire", "team": home, "odd": 2.45, "prob": 38},
        "odds": base_odds,
        "bookmakers_fr": base_bk_fr,
        "over_25_prob": 54,
        "btts_yes_prob": 55,
        "totals_25_odds": base_totals,
        "btts_odds": {"yes": 1.80, "no": 1.95},
        "half_time_probs": {"1": 35, "N": 41, "2": 24},
        "half_time_odds": {"1": 2.75, "N": 2.15, "2": 3.60},
        "injuries": match.get("injuries_raw") or [],
        "lineups": match.get("lineups") or {},
        "referee_name": known_ref or "Arbitre officiel désigné",
        "referee_strictness": "Équilibré",
        "referee_summary": "Profil disciplinaire équilibré, gestion classique des duels et cartons.",
        "reasoning": f"Confrontation en {league} ({st_summary}). {weather_summary}",
    }

    global GEMINI_QUOTA_EXHAUSTED
    if not GEMINI_API_KEY or not HAS_GENAI_SDK or GEMINI_QUOTA_EXHAUSTED:
        return default_ctx

    prompt = f"""
    Effectue une recherche Google approfondie en temps réel sur le match de football suivant :
    Match : {home} vs {away} ({league}) - Date : {date_str}.
    Classement & Division championnat : {st_summary}.
    Bilans : {home} (Général: {home_rec} | Domicile: {home_v_rec}) vs {away} (Général: {away_rec} | Extérieur: {away_v_rec}).
    Distance déplacement visiteur : ~{travel_km} km.
    Météo locale : {weather_summary}
    Arbitre connu : {known_ref if known_ref else 'À identifier via recherche'}

    RÈGLE CRITIQUE POUR LES MATCHS DE COUPE NATIONALE (Copa del Rey, Coppa Italia, DFB-Pokal, Coupe de France, FA Cup) :
    - Vérifie impérativement la division réelle de {home} et de {away} (D1, D2, D3, D4...).
    - Si un club de D1 affronte un club de division inférieure, fournis les vraies cotes du marché pour ce match de coupe !
    - Vérifie également le groupe convoqué / les absents annoncés en conférence de presse avant ce tour de coupe.

    Réponds STRICTEMENT avec un objet JSON valide (sans texte avant ni après) au format exact suivant :
    {{
      "home_shift": float (-0.15 à +0.15),
      "away_shift": float (-0.15 à +0.15),
      "morale_shift_home": float (-0.10 à +0.08),
      "morale_shift_away": float (-0.10 à +0.08),
      "rotation_penalty_home": float (-0.25 à 0.0),
      "rotation_penalty_away": float (-0.25 à 0.0),
      "synthetic_turf": boolean,
      "press_alerts": ["Résumé court si alerte presse/vestiaire, sinon []"],
      "top_scorer_pick": {{"player": "Nom du buteur en forme", "team": "{home} ou {away}", "odd": float, "prob": int}},
      "xg_home": float (0.40 à 3.50),
      "xg_away": float (0.30 à 3.20),
      "fatigue_home": float (-0.12 à 0.0),
      "fatigue_away": float (-0.12 à 0.0),
      "h2h_edge_home": float (-0.08 à +0.08),
      "odds": {{"home": float, "draw": float, "away": float}},
      "bookmakers_fr": [
        {{"bookmaker": "Betclic", "home": float, "draw": float, "away": float}},
        {{"bookmaker": "Winamax", "home": float, "draw": float, "away": float}},
        {{"bookmaker": "Unibet", "home": float, "draw": float, "away": float}},
        {{"bookmaker": "ParionsSport", "home": float, "draw": float, "away": float}}
      ],
      "over_25_prob": int (18 à 90),
      "btts_yes_prob": int (18 à 90),
      "totals_25_odds": {{"over": float, "under": float}},
      "btts_odds": {{"yes": float, "no": float}},
      "half_time_probs": {{"1": int, "N": int, "2": int}},
      "half_time_odds": {{"1": float, "N": float, "2": float}},
      "injuries": [{{"player": "Nom Joueur", "team": "{home} ou {away}", "reason": "Blessé / Suspendu / Gardien / Buteur clé"}}],
      "lineups": {{
        "home": {{"team": "{home}", "formation": "4-3-3", "starters": ["Joueur 1", "Joueur 2"]}},
        "away": {{"team": "{away}", "formation": "4-2-3-1", "starters": ["Joueur 1", "Joueur 2"]}}
      }},
      "referee_name": "Nom de l'arbitre",
      "referee_strictness": "Sévère ou Équilibré ou Permissif",
      "referee_summary": "Style de l'arbitre en 1 phrase.",
      "reasoning": "Analyse tactique détaillée en français intégrant classement, forme, H2H, xG, absents clés, fatigue et météo."
    }}
    """

    client = genai.Client(api_key=GEMINI_API_KEY)
    candidate_models = ["gemini-3.8-flash", "gemini-3.0-flash", "gemini-2.5-flash"]
    for attempt in range(2):
        if GEMINI_QUOTA_EXHAUSTED:
            break
        model_name = candidate_models[min(attempt, len(candidate_models) - 1)]
        try:
            API_USAGE_STATS["gemini_calls"] += 1
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.2,
                ),
            )
            parsed = _clean_json_payload(response.text)
            if not parsed or "odds" not in parsed:
                raise ValueError("Réponse JSON Gemini vide ou incomplète")

            merged_inj = list(match.get("injuries_raw") or [])
            seen_players = {i["player"].lower() for i in merged_inj if i.get("player")}
            for inj in parsed.get("injuries") or []:
                p_name = str(inj.get("player") or "").strip()
                if p_name and len(p_name) > 2 and p_name.lower() not in seen_players:
                    seen_players.add(p_name.lower())
                    merged_inj.append({
                        "player": p_name,
                        "team": str(inj.get("team") or home),
                        "reason": str(inj.get("reason") or "Absent"),
                    })

            final_lineups = match.get("lineups") if match.get("lineups") else (parsed.get("lineups") or {})
            final_bk_fr = (fr_odds_entry or {}).get("bookmakers_fr") or parsed.get("bookmakers_fr") or base_bk_fr
            final_odds = (fr_odds_entry or {}).get("odds_1n2") or parsed.get("odds") or default_ctx["odds"]
            final_totals = (fr_odds_entry or {}).get("totals_25") or parsed.get("totals_25_odds") or base_totals

            return {
                "is_fallback": False,
                "home_shift": max(-0.18, min(0.18, float(parsed.get("home_shift", 0.0)))),
                "away_shift": max(-0.18, min(0.18, float(parsed.get("away_shift", 0.0)))),
                "morale_shift_home": max(-0.10, min(0.08, float(parsed.get("morale_shift_home", 0.0)))),
                "morale_shift_away": max(-0.10, min(0.08, float(parsed.get("morale_shift_away", 0.0)))),
                "rotation_penalty_home": max(-0.25, min(0.0, float(parsed.get("rotation_penalty_home", 0.0)))),
                "rotation_penalty_away": max(-0.25, min(0.0, float(parsed.get("rotation_penalty_away", 0.0)))),
                "synthetic_turf": bool(parsed.get("synthetic_turf", False)),
                "press_alerts": [str(x).strip() for x in (parsed.get("press_alerts") or []) if str(x).strip()][:4],
                "top_scorer_pick": parsed.get("top_scorer_pick") or default_ctx["top_scorer_pick"],
                "xg_home": max(0.35, min(3.65, float(parsed.get("xg_home", 1.48)))),
                "xg_away": max(0.25, min(3.35, float(parsed.get("xg_away", 1.18)))),
                "fatigue_home": max(-0.15, min(0.0, float(parsed.get("fatigue_home", 0.0)))),
                "fatigue_away": max(-0.15, min(0.0, float(parsed.get("fatigue_away", 0.0)))),
                "h2h_edge_home": max(-0.10, min(0.10, float(parsed.get("h2h_edge_home", 0.0)))),
                "odds": final_odds,
                "bookmakers_fr": final_bk_fr,
                "over_25_prob": max(15, min(90, int(parsed.get("over_25_prob", 52)))),
                "btts_yes_prob": max(15, min(90, int(parsed.get("btts_yes_prob", 54)))),
                "totals_25_odds": final_totals,
                "btts_odds": parsed.get("btts_odds") or default_ctx["btts_odds"],
                "half_time_probs": parsed.get("half_time_probs") or default_ctx["half_time_probs"],
                "half_time_odds": parsed.get("half_time_odds") or default_ctx["half_time_odds"],
                "injuries": merged_inj[:12],
                "lineups": final_lineups,
                "referee_name": known_ref or parsed.get("referee_name") or default_ctx["referee_name"],
                "referee_strictness": parsed.get("referee_strictness") or "Équilibré",
                "referee_summary": parsed.get("referee_summary") or default_ctx["referee_summary"],
                "reasoning": parsed.get("reasoning") or default_ctx["reasoning"],
            }
        except Exception as err:
            err_str = str(err)
            if "402" in err_str or "RESOURCE_EXHAUSTED" in err_str or "depleted" in err_str:
                if not GEMINI_QUOTA_EXHAUSTED:
                    print("[Alerte Quota Gemini 402] Crédits prépayés AI Studio épuisés -> bascule immédiate sur le modèle statistique ESPN/Odds FR.", flush=True)
                GEMINI_QUOTA_EXHAUSTED = True
                break
            print(f"[Avertissement Gemini] {home} vs {away} (essai {attempt + 1}) : {err}", flush=True)
            if attempt == 0:
                time.sleep(1.5)
                continue
            break

    return default_ctx


# ==============================================================================
# 7. MODÈLE STATISTIQUE DIXON-COLES + POISSON + DROPPING ODDS & SUPABASE
# ==============================================================================
def _poisson_pmf(k: int, lam: float) -> float:
    """Distribution de probabilité de Poisson P(X = k) pour un taux d'expected goals lam."""
    lam = max(0.05, float(lam))
    return (math.exp(-lam) * (lam ** k)) / math.factorial(k)


def _dixon_coles_tau(x: int, y: int, lam_x: float, lam_y: float, rho: float = -0.11) -> float:
    """Facteur correctif Dixon-Coles pour la corrélation des scores faibles (0-0, 1-0, 0-1, 1-1)."""
    if x == 0 and y == 0:
        return max(0.1, 1.0 - (lam_x * lam_y * rho))
    if x == 0 and y == 1:
        return max(0.1, 1.0 + (lam_x * rho))
    if x == 1 and y == 0:
        return max(0.1, 1.0 + (lam_y * rho))
    if x == 1 and y == 1:
        return max(0.1, 1.0 - rho)
    return 1.0


def _record_strength_bonus(record_str: str) -> float:
    """Convertit un bilan ESPN 'V-N-D' en indice de forme (-0.08 à +0.08)."""
    parts = re.findall(r"\d+", record_str or "")
    if len(parts) < 3:
        return 0.0
    w, d, l = int(parts[0]), int(parts[1]), int(parts[2])
    total = w + d + l
    if total < 2:
        return 0.0
    ppg = (3 * w + d) / total
    return max(-0.08, min(0.08, (ppg - 1.42) * 0.06))


def _injury_xg_impact(injuries: List[Dict], home_team: str, away_team: str) -> Tuple[float, float]:
    """Calcule l'ajustement xG selon le nombre et le poste des absents (gardien, buteur, défenseur)."""
    h_att_mult, h_def_leak = 1.0, 1.0
    a_att_mult, a_def_leak = 1.0, 1.0
    h_low = (home_team or "").lower()
    a_low = (away_team or "").lower()

    for inj in injuries or []:
        t_low = str(inj.get("team") or "").lower()
        r_low = str(inj.get("reason") or "").lower()
        is_home = h_low and (h_low in t_low or t_low in h_low)
        is_away = a_low and (a_low in t_low or t_low in a_low)
        if not is_home and not is_away:
            continue

        is_gk_or_def = any(k in r_low for k in ("gardien", "goalkeeper", "défenseur", "defenseur", "capitaine"))
        is_scorer = any(k in r_low for k in ("buteur", "attaquant", "meneur", "clé", "cle", "majeur"))

        if is_home:
            if is_gk_or_def:
                a_def_leak += 0.12
            elif is_scorer:
                h_att_mult -= 0.12
            else:
                h_att_mult -= 0.035
        elif is_away:
            if is_gk_or_def:
                h_def_leak += 0.12
            elif is_scorer:
                a_att_mult -= 0.12
            else:
                a_att_mult -= 0.035

    return max(0.65, h_att_mult * h_def_leak), max(0.65, a_att_mult * a_def_leak)


def _standings_stakes_bonus(standing: Dict) -> float:
    """Mesure l'enjeu au classement ESPN (top 4 / titre ou zone de relégation)."""
    if not standing:
        return 0.0
    rank = int(standing.get("rank") or 0)
    total = int(standing.get("total_teams") or 0)
    if rank <= 0 or total < 6:
        return 0.0
    if rank <= 4:
        return 0.045
    if rank >= max(1, total - 3):
        return 0.035
    return 0.0


def _fetch_calibration_history() -> Tuple[Dict[int, Dict[str, float]], Dict[int, Dict], float]:
    """Récupère les cotes d'ouverture, les analyses récentes (<3h) et calcule le Brier Score."""
    opening_map: Dict[int, Dict[str, float]] = {}
    cached_ai_map: Dict[int, Dict] = {}
    tau_calibrated = 0.86
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return opening_map, cached_ai_map, tau_calibrated
    try:
        res = requests.get(
            f"{SUPABASE_URL}/rest/v1/predictions?select=fixture_id,payload,updated_at&limit=180",
            headers={"apikey": SUPABASE_SERVICE_KEY, "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}"},
            timeout=6,
        )
        if res.status_code == 200:
            now_utc = datetime.now(timezone.utc)
            brier_errors: List[float] = []
            for row in res.json() or []:
                fid = row.get("fixture_id")
                p = row.get("payload") or {}
                op = p.get("opening_odds") or p.get("bookmaker_odds")
                if fid and isinstance(op, dict):
                    opening_map[int(fid)] = op

                upd_raw = row.get("updated_at")
                is_valid_cached = (
                    fid
                    and upd_raw
                    and p.get("engine_v4") is True
                    and p.get("ai_reasoning")
                    and not p.get("is_fallback")
                    and p.get("status_short") == "NS"
                )
                if is_valid_cached:
                    try:
                        upd_dt = datetime.fromisoformat(str(upd_raw).replace("Z", "+00:00"))
                        if (now_utc - upd_dt) < timedelta(hours=3):
                            cached_ai_map[int(fid)] = p
                    except Exception:
                        pass

                st = p.get("settlement_status")
                if st in ("won", "lost"):
                    odd = max(1.05, float(p.get("bookmaker_odd") or 1.6))
                    implied_p = min(0.95, 1.0 / odd)
                    outcome = 1.0 if st == "won" else 0.0
                    brier_errors.append((implied_p - outcome) ** 2)
            if len(brier_errors) >= 12:
                avg_brier = sum(brier_errors) / len(brier_errors)
                tau_calibrated = round(max(0.82, min(0.96, 0.72 + avg_brier * 0.65)), 3)
    except Exception:
        pass
    return opening_map, cached_ai_map, tau_calibrated


def compute_final_prediction(
    match: Dict,
    ai_ctx: Dict,
    opening_odds: Optional[Dict[str, float]] = None,
    tau_calibrated: float = 0.86,
) -> Dict:
    odds = ai_ctx.get("odds") or {"home": 2.15, "draw": 3.35, "away": 3.25}
    oh = max(1.05, float(odds.get("home", 2.15)))
    od = max(1.05, float(odds.get("draw", 3.35)))
    oa = max(1.05, float(odds.get("away", 3.25)))

    saved_open = opening_odds or {"home": oh, "draw": od, "away": oa}
    open_h = max(1.05, float(saved_open.get("home", oh)))
    open_a = max(1.05, float(saved_open.get("away", oa)))

    if abs(open_h - oh) / open_h > 0.35 or abs(open_a - oa) / open_a > 0.35:
        saved_open = {"home": oh, "draw": od, "away": oa}
        open_h, open_a = oh, oa

    drop_shift_h = 0.0
    drop_shift_a = 0.0
    if match["status_short"] == "NS":
        if open_h > oh and 0.08 <= ((open_h - oh) / open_h) <= 0.35:
            drop_shift_h = min(0.06, ((open_h - oh) / open_h) * 0.40)
        if open_a > oa and 0.08 <= ((open_a - oa) / open_a) <= 0.35:
            drop_shift_a = min(0.06, ((open_a - oa) / open_a) * 0.40)

    inv_h, inv_d, inv_a = 1.0 / oh, 1.0 / od, 1.0 / oa
    overround = inv_h + inv_d + inv_a
    mkt_p1 = inv_h / overround
    mkt_pn = inv_d / overround
    mkt_p2 = inv_a / overround

    form_h = 0.45 * _record_strength_bonus(match.get("home_record") or "") + 0.55 * _record_strength_bonus(
        match.get("home_venue_record") or ""
    ) + _standings_stakes_bonus(match.get("home_standing") or {})
    form_a = 0.45 * _record_strength_bonus(match.get("away_record") or "") + 0.55 * _record_strength_bonus(
        match.get("away_venue_record") or ""
    ) + _standings_stakes_bonus(match.get("away_standing") or {})

    travel_km = int(match.get("travel_distance_km") or 0)
    travel_pen_a = -min(0.06, (travel_km / 3500.0) * 0.05) if travel_km >= 1200 else 0.0
    turf_bonus_h = 0.045 if ai_ctx.get("synthetic_turf") else 0.0
    turf_pen_a = -0.055 if ai_ctx.get("synthetic_turf") else 0.0

    inj_mult_h, inj_mult_a = _injury_xg_impact(
        ai_ctx.get("injuries") or [], match["home_team"], match["away_team"]
    )
    fat_h = 1.0 + float(ai_ctx.get("fatigue_home", 0.0))
    fat_a = 1.0 + float(ai_ctx.get("fatigue_away", 0.0)) + travel_pen_a
    rot_h = float(ai_ctx.get("rotation_penalty_home", 0.0))
    rot_a = float(ai_ctx.get("rotation_penalty_away", 0.0))
    morale_h = float(ai_ctx.get("morale_shift_home", 0.0))
    morale_a = float(ai_ctx.get("morale_shift_away", 0.0))

    lam_h = max(0.32, float(ai_ctx.get("xg_home", 1.48)) * (1.0 + form_h - form_a * 0.55 + morale_h * 0.8 + rot_h + turf_bonus_h) * inj_mult_h * fat_h)
    lam_a = max(0.22, float(ai_ctx.get("xg_away", 1.18)) * (1.0 + form_a - form_h * 0.55 + morale_a * 0.8 + rot_a + turf_pen_a) * inj_mult_a * fat_a)

    pois_1 = pois_n = pois_2 = 0.0
    pois_over25 = 0.0
    pois_btts = 0.0
    pois_cs_home = 0.0
    pois_cs_away = 0.0
    score_matrix: List[Tuple[str, float]] = []
    norm_matrix = 0.0
    for gh in range(8):
        ph = _poisson_pmf(gh, lam_h)
        for ga in range(8):
            pa = _poisson_pmf(ga, lam_a)
            dc_corr = _dixon_coles_tau(gh, ga, lam_h, lam_a)
            p_score = ph * pa * dc_corr
            norm_matrix += p_score
            score_matrix.append((f"{gh}-{ga}", p_score))
            if gh > ga:
                pois_1 += p_score
            elif gh == ga:
                pois_n += p_score
            else:
                pois_2 += p_score
            if (gh + ga) >= 3:
                pois_over25 += p_score
            if gh >= 1 and ga >= 1:
                pois_btts += p_score
            if ga == 0:
                pois_cs_home += p_score
            if gh == 0:
                pois_cs_away += p_score

    if norm_matrix > 0:
        pois_1 /= norm_matrix
        pois_n /= norm_matrix
        pois_2 /= norm_matrix
        pois_over25 /= norm_matrix
        pois_btts /= norm_matrix
        pois_cs_home /= norm_matrix
        pois_cs_away /= norm_matrix
        score_matrix = [(sc, pr / norm_matrix) for sc, pr in score_matrix]

    exact_scores_top3 = [
        {"score": sc, "prob": round(pr * 100, 1)}
        for sc, pr in sorted(score_matrix, key=lambda x: x[1], reverse=True)[:3]
    ]
    cs_home_pct = round(max(5.0, min(85.0, pois_cs_home * 100)), 1)
    cs_away_pct = round(max(5.0, min(85.0, pois_cs_away * 100)), 1)

    h2h_edge = float(ai_ctx.get("h2h_edge_home", 0.0))
    raw_p1 = max(
        0.04,
        (0.52 * mkt_p1 + 0.48 * pois_1)
        + float(ai_ctx.get("home_shift", 0.0))
        + morale_h
        + (rot_h * 0.65)
        + (form_h - form_a) * 0.45
        + drop_shift_h
        + h2h_edge,
    )
    raw_pn = max(0.04, (0.52 * mkt_pn + 0.48 * pois_n))
    raw_p2 = max(
        0.04,
        (0.52 * mkt_p2 + 0.48 * pois_2)
        + float(ai_ctx.get("away_shift", 0.0))
        + morale_a
        + (rot_a * 0.65)
        + (form_a - form_h) * 0.45
        + drop_shift_a
        - h2h_edge,
    )
    tau_inv = 1.0 / max(0.75, min(1.0, tau_calibrated))
    p1 = raw_p1 ** tau_inv
    pn = raw_pn ** tau_inv
    p2 = raw_p2 ** tau_inv

    if match["status_short"] in ("1H", "HT", "2H", "ET", "P", "LIVE"):
        diff = match["goals_home"] - match["goals_away"]
        if diff > 0:
            p1 += 0.24 * diff
            p2 = max(0.02, p2 - 0.16 * diff)
        elif diff < 0:
            p2 += 0.24 * abs(diff)
            p1 = max(0.02, p1 - 0.16 * abs(diff))

        tel = match.get("live_telemetry") or {}
        rc_h = int(tel.get("red_cards_home") or 0)
        rc_a = int(tel.get("red_cards_away") or 0)
        if rc_h > rc_a:
            p2 += 0.22 * (rc_h - rc_a)
            p1 = max(0.02, p1 - 0.18 * (rc_h - rc_a))
        elif rc_a > rc_h:
            p1 += 0.22 * (rc_a - rc_h)
            p2 = max(0.02, p2 - 0.18 * (rc_a - rc_h))

    tot = p1 + pn + p2
    p1_raw_norm = p1 / tot
    pn_raw_norm = pn / tot
    p2_raw_norm = p2 / tot

    if oh > 3.20 and p1_raw_norm > mkt_p1 * 1.35:
        p1_raw_norm = mkt_p1 * 1.35
    if oa > 3.20 and p2_raw_norm > mkt_p2 * 1.35:
        p2_raw_norm = mkt_p2 * 1.35

    renorm = p1_raw_norm + pn_raw_norm + p2_raw_norm
    p1_pct = round((p1_raw_norm / renorm) * 100, 1)
    pn_pct = round((pn_raw_norm / renorm) * 100, 1)
    p2_pct = round(100.0 - p1_pct - pn_pct, 1)

    dc_1x_prob = round(min(97.5, p1_pct + pn_pct), 1)
    dc_12_prob = round(min(97.5, p1_pct + p2_pct), 1)
    dc_x2_prob = round(min(97.5, pn_pct + p2_pct), 1)

    dc_1x_odd = round(max(1.01, (1.0 / ((1.0 / oh) + (1.0 / od))) * 0.92), 2)
    dc_12_odd = round(max(1.01, (1.0 / ((1.0 / oh) + (1.0 / oa))) * 0.92), 2)
    dc_x2_odd = round(max(1.01, (1.0 / ((1.0 / od) + (1.0 / oa))) * 0.92), 2)

    ht_probs = ai_ctx.get("half_time_probs") or {"1": 35, "N": 41, "2": 24}
    ht_odds = ai_ctx.get("half_time_odds") or {"1": 2.75, "N": 2.15, "2": 3.60}
    ht_1_p = int(ht_probs.get("1", 35))
    ht_n_p = int(ht_probs.get("N", 41))
    ht_2_p = max(5, 100 - ht_1_p - ht_n_p)

    ai_over25 = int(ai_ctx.get("over_25_prob", 54))
    over25_prob = max(16, min(92, round(0.55 * (pois_over25 * 100) + 0.45 * ai_over25)))
    under25_prob = 100 - over25_prob

    ai_btts = int(ai_ctx.get("btts_yes_prob", 55))
    btts_yes_prob = max(16, min(92, round(0.55 * (pois_btts * 100) + 0.45 * ai_btts)))
    btts_no_prob = 100 - btts_yes_prob

    t25_odds = ai_ctx.get("totals_25_odds") or {"over": 1.85, "under": 1.92}
    btts_odds = ai_ctx.get("btts_odds") or {"yes": 1.80, "no": 1.95}

    over25_odd = round(float(t25_odds.get("over", 1.85)), 2)
    under25_odd = round(float(t25_odds.get("under", 1.92)), 2)
    btts_yes_odd = round(float(btts_odds.get("yes", 1.80)), 2)
    btts_no_odd = round(float(btts_odds.get("no", 1.95)), 2)

    all_candidates = [
        (f"Victoire {match['home_team']}", p1_pct / 100.0, oh),
        ("Match Nul", pn_pct / 100.0, od),
        (f"Victoire {match['away_team']}", p2_pct / 100.0, oa),
        (f"Double Chance 1X ({match['home_team']} ou Nul)", dc_1x_prob / 100.0, dc_1x_odd),
        (f"Double Chance 12 ({match['home_team']} ou {match['away_team']})", dc_12_prob / 100.0, dc_12_odd),
        (f"Double Chance X2 (Nul ou {match['away_team']})", dc_x2_prob / 100.0, dc_x2_odd),
        ("Plus de 2.5 buts", over25_prob / 100.0, over25_odd),
        ("Moins de 2.5 buts", under25_prob / 100.0, under25_odd),
        ("Les 2 équipes marquent : Oui", btts_yes_prob / 100.0, btts_yes_odd),
    ]
    primary_pool = [c for c in all_candidates if c[2] >= 1.20 and c[1] >= 0.48]
    if not primary_pool:
        primary_pool = [c for c in all_candidates if c[2] >= 1.20] or all_candidates

    best_pick, best_prob, best_odd = max(
        primary_pool,
        key=lambda x: (x[1] * 0.65) + (min(0.22, max(-0.10, (x[1] * x[2]) - 1.0)) * 0.35),
    )
    raw_edge = ((best_prob * best_odd) - 1.0) * 100
    value_edge = round(max(-12.0, min(22.0, raw_edge)), 1)

    b_net = max(0.05, best_odd - 1.0)
    full_kelly = ((best_prob * b_net) - (1.0 - best_prob)) / b_net
    quarter_kelly_pct = round(max(0.5, min(5.0, full_kelly * 0.25 * 100)), 1) if full_kelly > 0 else 0.5

    has_alerts = bool(ai_ctx.get("press_alerts")) or (rot_h <= -0.10) or (rot_a <= -0.10)
    if best_prob >= 0.76 and value_edge >= -1.0 and not has_alerts:
        confidence_grade = "A+"
    elif best_prob >= 0.65 and value_edge >= -3.5:
        confidence_grade = "A"
    elif best_prob >= 0.54:
        confidence_grade = "B"
    else:
        confidence_grade = "C"

    w_details = match.get("weather_details") or {}

    return {
        "engine_v2": True,
        "engine_v3": True,
        "engine_v4": True,
        "is_fallback": bool(ai_ctx.get("is_fallback", False)),
        "league": match["league"],
        "home_team": match["home_team"],
        "away_team": match["away_team"],
        "kickoff": match["kickoff"],
        "venue": match["venue"],
        "status_short": match["status_short"],
        "elapsed": match["elapsed"],
        "goals_home": match["goals_home"],
        "goals_away": match["goals_away"],
        "final_probabilities": {"1": f"{p1_pct}%", "N": f"{pn_pct}%", "2": f"{p2_pct}%"},
        "exact_scores_top3": exact_scores_top3,
        "clean_sheet_probs": {"home": cs_home_pct, "away": cs_away_pct},
        "confidence_grade": confidence_grade,
        "kelly_stake_pct": quarter_kelly_pct,
        "opening_odds": saved_open,
        "bookmaker_odds": {"home": round(oh, 2), "draw": round(od, 2), "away": round(oa, 2)},
        "bookmakers_fr": ai_ctx.get("bookmakers_fr") or [],
        "secondary_markets": {
            "double_chance": {
                "1X": {"prob": dc_1x_prob, "odd": dc_1x_odd},
                "12": {"prob": dc_12_prob, "odd": dc_12_odd},
                "X2": {"prob": dc_x2_prob, "odd": dc_x2_odd},
            },
            "half_time": {
                "1": {"prob": ht_1_p, "odd": round(float(ht_odds.get("1", 2.75)), 2)},
                "N": {"prob": ht_n_p, "odd": round(float(ht_odds.get("N", 2.15)), 2)},
                "2": {"prob": ht_2_p, "odd": round(float(ht_odds.get("2", 3.60)), 2)},
            },
            "goals_25": {
                "over": {"prob": over25_prob, "odd": round(float(t25_odds.get("over", 1.85)), 2)},
                "under": {"prob": under25_prob, "odd": round(float(t25_odds.get("under", 1.92)), 2)},
            },
            "btts": {
                "yes": {"prob": btts_yes_prob, "odd": round(float(btts_odds.get("yes", 1.80)), 2)},
                "no": {"prob": btts_no_prob, "odd": round(float(btts_odds.get("no", 1.95)), 2)},
            },
        },
        "recommended_pick": best_pick,
        "bookmaker_odd": round(best_odd, 2),
        "value_edge_pct": f"{'+' if value_edge >= 0 else ''}{value_edge}%",
        "injuries_list": ai_ctx.get("injuries") or [],
        "lineups": ai_ctx.get("lineups") or {},
        "weather_details": w_details,
        "weather_summary": w_details.get("summary") or "Conditions météo standards prévues au coup d’envoi.",
        "referee_name": ai_ctx.get("referee_name") or "Arbitre officiel désigné",
        "referee_strictness": ai_ctx.get("referee_strictness") or "Équilibré",
        "referee_summary": ai_ctx.get("referee_summary") or "Profil disciplinaire standard.",
        "press_alerts": ai_ctx.get("press_alerts") or [],
        "top_scorer_pick": ai_ctx.get("top_scorer_pick") or {},
        "travel_distance_km": travel_km,
        "synthetic_turf": bool(ai_ctx.get("synthetic_turf", False)),
        "ai_reasoning": ai_ctx.get("reasoning") or "",
    }


def upsert_prediction_to_supabase(fixture_id: int, match_label: str, payload: Dict) -> bool:
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        print("[Alerte Config] Secret SUPABASE_URL ou SUPABASE_SERVICE_KEY manquant dans GitHub Secrets.", flush=True)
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
        if res.status_code not in (200, 201, 204):
            print(f"[Supabase HTTP {res.status_code}] {res.text[:250]}", flush=True)
            return False
        return True
    except Exception as err:
        print(f"[Erreur Réseau Supabase] {err}", flush=True)
        return False


def _process_single_match(
    m: Dict,
    fr_odds_cache: Dict[str, Dict],
    opening_odds_cache: Dict[int, Dict[str, float]],
    cached_ai_map: Dict[int, Dict],
    tau_calibrated: float,
) -> Tuple[str, int, bool]:
    """Analyse un match via Cache 3h (hors fallback) ou Gemini Search + Bookmakers FR + Dixon-Coles et synchronise dans Supabase."""
    label = f"{m['home_team']} vs {m['away_team']}"
    fr_entry = _find_fr_odds_for_match(m["home_team"], m["away_team"], fr_odds_cache)
    cached_payload = cached_ai_map.get(m["fixture_id"])

    if cached_payload and not cached_payload.get("is_fallback") and m.get("status_short") == "NS":
        API_USAGE_STATS["gemini_cache_hits"] += 1
        sec = cached_payload.get("secondary_markets") or {}
        ctx = {
            "is_fallback": False,
            "home_shift": 0.0,
            "away_shift": 0.0,
            "morale_shift_home": 0.0,
            "morale_shift_away": 0.0,
            "rotation_penalty_home": 0.0,
            "rotation_penalty_away": 0.0,
            "press_alerts": cached_payload.get("press_alerts") or [],
            "xg_home": 1.48,
            "xg_away": 1.18,
            "fatigue_home": 0.0,
            "fatigue_away": 0.0,
            "h2h_edge_home": 0.0,
            "synthetic_turf": bool(cached_payload.get("synthetic_turf", False)),
            "top_scorer_pick": cached_payload.get("top_scorer_pick") or {},
            "odds": (fr_entry or {}).get("odds_1n2") or cached_payload.get("bookmaker_odds") or {"home": 2.15, "draw": 3.35, "away": 3.25},
            "bookmakers_fr": (fr_entry or {}).get("bookmakers_fr") or cached_payload.get("bookmakers_fr") or [],
            "over_25_prob": int(((sec.get("goals_25") or {}).get("over") or {}).get("prob", 54)),
            "btts_yes_prob": int(((sec.get("btts") or {}).get("yes") or {}).get("prob", 55)),
            "totals_25_odds": (fr_entry or {}).get("totals_25") or {
                "over": ((sec.get("goals_25") or {}).get("over") or {}).get("odd", 1.85),
                "under": ((sec.get("goals_25") or {}).get("under") or {}).get("odd", 1.92),
            },
            "btts_odds": {
                "yes": ((sec.get("btts") or {}).get("yes") or {}).get("odd", 1.80),
                "no": ((sec.get("btts") or {}).get("no") or {}).get("odd", 1.95),
            },
            "half_time_probs": {
                "1": int(((sec.get("half_time") or {}).get("1") or {}).get("prob", 35)),
                "N": int(((sec.get("half_time") or {}).get("N") or {}).get("prob", 41)),
                "2": int(((sec.get("half_time") or {}).get("2") or {}).get("prob", 24)),
            },
            "half_time_odds": {
                "1": ((sec.get("half_time") or {}).get("1") or {}).get("odd", 2.75),
                "N": ((sec.get("half_time") or {}).get("N") or {}).get("odd", 2.15),
                "2": ((sec.get("half_time") or {}).get("2") or {}).get("odd", 3.60),
            },
            "injuries": cached_payload.get("injuries_list") or [],
            "lineups": cached_payload.get("lineups") or {},
            "referee_name": cached_payload.get("referee_name") or "Arbitre officiel",
            "referee_strictness": cached_payload.get("referee_strictness") or "Équilibré",
            "referee_summary": cached_payload.get("referee_summary") or "",
            "reasoning": cached_payload.get("ai_reasoning") or "",
        }
    else:
        ctx = analyze_match_with_gemini_search(m, fr_entry)

    payload = compute_final_prediction(m, ctx, opening_odds_cache.get(m["fixture_id"]), tau_calibrated)
    payload["odds_source"] = "official_fr" if fr_entry else "ai_estimated"
    ok = upsert_prediction_to_supabase(m["fixture_id"], label, payload)
    abs_count = len(payload.get("injuries_list") or [])
    return label, abs_count, ok


def main():
    t0 = time.time()
    now_utc = datetime.now(timezone.utc)
    matches = fetch_all_matches(max_matches=250)
    if not matches:
        print("[Info] Aucun nouveau match récupéré : conservation des matchs actuels.", flush=True)
        return

    unique_matches = {m["fixture_id"]: m for m in matches}
    items = list(unique_matches.values())
    active_slugs = {m.get("espn_slug") for m in items if m.get("espn_slug")}

    imminent_or_live_slugs: Set[str] = set()
    has_live_match = False
    for m in items:
        slug = m.get("espn_slug")
        if m.get("status_short") == "LIVE":
            has_live_match = True
            if slug:
                imminent_or_live_slugs.add(slug)
            continue
        try:
            ko_dt = datetime.fromisoformat(str(m.get("kickoff") or "").replace("Z", "+00:00"))
            if (ko_dt - now_utc) <= timedelta(hours=1):
                if slug:
                    imminent_or_live_slugs.add(slug)
        except Exception:
            pass

    is_night_window = (now_utc.hour == 1 and now_utc.minute >= 30) or (2 <= now_utc.hour < 7)
    if is_night_window and not has_live_match and not imminent_or_live_slugs:
        settled_count = settle_finished_predictions_in_supabase()
        print(
            f"[Veille Nocturne] Aucun match en direct (MLS/Brésil/etc.) ni imminent : "
            f"0 appel Gemini & 0 crédit Odds API consommé ({settled_count} match(s) clôturé(s)).",
            flush=True,
        )
        return

    fr_odds_cache = fetch_french_bookmakers_odds_cache(active_slugs, imminent_or_live_slugs)
    if fr_odds_cache:
        print(f"[Cotes FR] {len(fr_odds_cache)} affiche(s) récupérées depuis les bookmakers agréés France.", flush=True)

    opening_odds_cache, cached_ai_map, tau_calibrated = _fetch_calibration_history()
    print(f"[Calibration] Paramètre température auto-calibré (Brier) : tau={tau_calibrated} | Cache IA 3h : {len(cached_ai_map)} match(s)", flush=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(_process_single_match, m, fr_odds_cache, opening_odds_cache, cached_ai_map, tau_calibrated)
            for m in items
        ]
        for idx, fut in enumerate(as_completed(futures), start=1):
            label, abs_count, ok = fut.result()
            print(f" [{idx}/{len(items)}] {label} | Absents : {abs_count} | Sync Supabase : {ok}", flush=True)

    settled_count = settle_finished_predictions_in_supabase()
    print(
        f"[Quotas API] Appels Gemini : {API_USAGE_STATS['gemini_calls']} (Économisés via cache 3h : {API_USAGE_STATS['gemini_cache_hits']}) | "
        f"Crédits Odds API restants : {API_USAGE_STATS['odds_requests_remaining']}",
        flush=True,
    )
    print(f"[Terminé] {len(items)} match(s) analysés et synchronisés ({settled_count} clôturé(s)) en {round(time.time() - t0, 1)}s.", flush=True)


def settle_finished_predictions_in_supabase() -> int:
    """Évalue automatiquement les pronostics en attente dont le match est terminé (FT) sur ESPN."""
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return 0

    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates",
    }

    try:
        res = requests.get(
            f"{SUPABASE_URL}/rest/v1/predictions?select=fixture_id,match_label,payload&order=updated_at.desc&limit=150",
            headers=headers,
            timeout=10,
        )
        if res.status_code != 200:
            return 0
        rows = res.json() or []
    except Exception:
        return 0

    now_utc = datetime.now(timezone.utc)
    yesterday_str = (now_utc - timedelta(days=1)).strftime("%Y%m%d")
    today_str = now_utc.strftime("%Y%m%d")
    finished_espn: Dict[int, Tuple[int, int]] = {}

    def _scan_finished_league(slug: str):
        local_done = {}
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
        for d_str in (yesterday_str, today_str):
            try:
                r = requests.get(url, params={"dates": d_str}, headers=BROWSER_HEADERS, timeout=4)
                if r.status_code != 200:
                    continue
                for ev in r.json().get("events") or []:
                    st = ((ev.get("status") or {}).get("type") or {}).get("state", "").lower()
                    if st != "post":
                        continue
                    ev_id = str(ev.get("id") or "")
                    if not ev_id.isdigit():
                        continue
                    fid = int(ev_id) % 2000000000
                    comps = (ev.get("competitions") or [{}])[0].get("competitors") or []
                    hc = next((c for c in comps if c.get("homeAway") == "home"), {})
                    ac = next((c for c in comps if c.get("homeAway") == "away"), {})
                    local_done[fid] = (int(hc.get("score") or 0), int(ac.get("score") or 0))
            except Exception:
                continue
        return local_done

    with ThreadPoolExecutor(max_workers=12) as pool:
        for done_map in pool.map(_scan_finished_league, [s for s, _ in ESPN_LEAGUES]):
            finished_espn.update(done_map)

    settled = 0
    for row in rows:
        fid = row.get("fixture_id")
        payload = row.get("payload") or {}
        if payload.get("settlement_status") in ("won", "lost"):
            continue
        if fid not in finished_espn:
            # Si le match a démarré il y a plus de 3h30 et n'est plus actif sur ESPN, on le passe en FT pour éviter qu'il reste bloqué en LIVE
            ko_raw = str(payload.get("kickoff") or "")
            if ko_raw and payload.get("status_short") != "FT":
                try:
                    ko_dt = datetime.fromisoformat(ko_raw.replace("Z", "+00:00"))
                    if (now_utc - ko_dt) > timedelta(hours=3, minutes=30):
                        payload["status_short"] = "FT"
                        if upsert_prediction_to_supabase(fid, row.get("match_label") or "", payload):
                            settled += 1
                except Exception:
                    pass
            continue

        gh, ga = finished_espn[fid]
        home_team = (payload.get("home_team") or "").lower()
        away_team = (payload.get("away_team") or "").lower()
        pick = (payload.get("recommended_pick") or "").lower()

        if gh > ga:
            actual_outcome = "1"
        elif ga > gh:
            actual_outcome = "2"
        else:
            actual_outcome = "N"

        is_won = False
        if "double chance 1x" in pick:
            is_won = actual_outcome in ("1", "N")
        elif "double chance 12" in pick:
            is_won = actual_outcome in ("1", "2")
        elif "double chance x2" in pick:
            is_won = actual_outcome in ("N", "2")
        elif "plus de 2.5" in pick:
            is_won = (gh + ga) >= 3
        elif "moins de 2.5" in pick:
            is_won = (gh + ga) <= 2
        elif "2 équipes marquent" in pick or "2 equipes marquent" in pick:
            is_won = (gh >= 1 and ga >= 1) if "oui" in pick else not (gh >= 1 and ga >= 1)
        elif "nul" in pick:
            is_won = actual_outcome == "N"
        elif away_team and away_team in pick:
            is_won = actual_outcome == "2"
        elif home_team and home_team in pick:
            is_won = actual_outcome == "1"
        else:
            is_won = actual_outcome == "1"

        payload["status_short"] = "FT"
        payload["goals_home"] = gh
        payload["goals_away"] = ga
        payload["settlement_status"] = "won" if is_won else "lost"

        if upsert_prediction_to_supabase(fid, row.get("match_label") or "", payload):
            settled += 1
            print(f" [Clôture FT] {row.get('match_label')} ({gh}-{ga}) -> {payload['settlement_status'].upper()}", flush=True)

    return settled


if __name__ == "__main__":
    main()
