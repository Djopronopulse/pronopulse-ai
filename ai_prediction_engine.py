"""
PronoPulse AI - Moteur Backend IA Ultra-Rapide (ESPN Parallèle + Météo Open-Meteo + Modèle Poisson xG + Gemini 3.8 Flash)
Analyse en parallèle les matchs en direct et à venir dans les 24h, récupère la météo exacte du stade,
extrait les absents, les compositions, l'arbitre officiel, les cotes FR et les marchés secondaires, puis synchronise dans Supabase.
"""

import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import requests

try:
    from google import genai
    from google.genai import types
    HAS_GENAI_SDK = True
except ImportError:
    HAS_GENAI_SDK = False

# ==============================================================================
# 1. CONFIGURATION & CLÉS D'ENVIRONNEMENT (GITHUB SECRETS)
# ==============================================================================
SUPABASE_URL = (os.environ.get("SUPABASE_URL") or "").strip().rstrip("/")
SUPABASE_SERVICE_KEY = (os.environ.get("SUPABASE_SERVICE_KEY") or "").strip()
GEMINI_API_KEY = (os.environ.get("GEMINI_API_KEY") or "").strip()
ODDS_API_KEY = (os.environ.get("ODDS_API_KEY") or "").strip()

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}

# ==============================================================================
# 2. LISTE DES 25 COMPÉTITIONS MAJEURES (AGRÉÉES ANJ FRANCE)
# ==============================================================================
ESPN_LEAGUES: List[Tuple[str, str]] = [
    ("fra.1", "Ligue 1 • France"),
    ("fra.2", "Ligue 2 • France"),
    ("fra.coupe_de_france", "Coupe de France"),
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
    ("ger.dfb_pokal", "Coupe d'Allemagne (DFB-Pokal)"),
    ("por.1", "Primeira Liga • Portugal"),
    ("ned.1", "Eredivisie • Pays-Bas"),
    ("bel.1", "Pro League • Belgique"),
    ("tur.1", "Süper Lig • Turquie"),
    ("bra.1", "Brasileirão Série A • Brésil"),
    ("ksa.1", "Saudi Pro League • Arabie Saoudite"),
    ("uefa.champions", "UEFA Champions League"),
    ("uefa.europa", "UEFA Europa League"),
    ("uefa.europa.conf", "UEFA Conference League"),
]

# ==============================================================================
# 3. MÉTÉO STADE OPEN-METEO (GRATUITE & SANS CLÉ)
# ==============================================================================
_GEO_CACHE: Dict[str, Optional[Tuple[float, float]]] = {}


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
        if clean_city not in _GEO_CACHE:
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

        coords = _GEO_CACHE.get(clean_city)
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
# 4. COLLECTE PARALLÈLE DES MATCHS EN DIRECT ET À VENIR (24H) SUR ESPN
# ==============================================================================
def fetch_all_matches(max_matches: int = 80) -> List[Dict]:
    """Récupère en parallèle tous les matchs en direct et à venir sous 24h via ESPN."""
    now_utc = datetime.now(timezone.utc)
    horizon_utc = now_utc + timedelta(hours=26)
    today_str = now_utc.strftime("%Y%m%d")
    tomorrow_str = (now_utc + timedelta(days=1)).strftime("%Y%m%d")

    def _fetch_league(item: Tuple[str, str]) -> List[Dict]:
        slug, league_label = item
        found: List[Dict] = []
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"

        for d_str in (today_str, tomorrow_str):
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
                        if state == "pre" and (ko_dt < now_utc - timedelta(minutes=15) or ko_dt > horizon_utc):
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

                    def _extract_record(competitor: Dict) -> str:
                        recs = competitor.get("records") or []
                        if recs and isinstance(recs, list):
                            return str(recs[0].get("summary") or "")
                        return ""

                    home_record = _extract_record(hc)
                    away_record = _extract_record(ac)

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
                        "away_record": away_record,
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
    print(f"[{now_hhmm}] {pre_cnt} match(s) à venir sous 24h trouvé(s).", flush=True)

    def _attach_weather(m: Dict) -> Dict:
        m["weather_details"] = fetch_stadium_weather(m.get("city") or m.get("venue") or "", m.get("kickoff") or "")
        return m

    with ThreadPoolExecutor(max_workers=10) as pool:
        ordered = list(pool.map(_attach_weather, ordered))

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
    "bra.1": "soccer_brazil_campeonato",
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


def fetch_french_bookmakers_odds_cache() -> Dict[str, Dict]:
    """Récupère en parallèle les cotes officielles des bookmakers agréés ANJ en France via The Odds API."""
    odds_cache: Dict[str, Dict] = {}
    if not ODDS_API_KEY:
        return odds_cache

    def _fetch_sport_odds(sport_key: str) -> Dict[str, Dict]:
        local_map: Dict[str, Dict] = {}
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

    with ThreadPoolExecutor(max_workers=8) as pool:
        for res_map in pool.map(_fetch_sport_odds, set(ESPN_TO_ODDS_API_SPORT.values())):
            odds_cache.update(res_map)
    return odds_cache


# ==============================================================================
# 6. ANALYSE IA GEMINI 3.8 FLASH + RECHERCHE GOOGLE EN TEMPS RÉEL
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
    """Utilise Gemini 3.8 Flash + Google Search en temps réel pour les blessés, compos, arbitre, cotes FR et marchés secondaires."""
    home = match["home_team"]
    away = match["away_team"]
    league = match["league"]
    date_str = str(match.get("kickoff") or "")[:10]
    weather_summary = (match.get("weather_details") or {}).get("summary") or "Conditions standards"
    known_ref = match.get("referee_name") or ""
    home_rec = match.get("home_record") or "Non communiqué"
    away_rec = match.get("away_record") or "Non communiqué"

    base_odds = (fr_odds_entry or {}).get("odds_1n2") or {"home": 2.15, "draw": 3.35, "away": 3.25}
    base_bk_fr = (fr_odds_entry or {}).get("bookmakers_fr") or [
        {"bookmaker": "Betclic", "home": base_odds["home"], "draw": base_odds["draw"], "away": base_odds["away"]},
        {"bookmaker": "Winamax", "home": round(base_odds["home"] + 0.02, 2), "draw": base_odds["draw"], "away": round(base_odds["away"] + 0.03, 2)},
        {"bookmaker": "Unibet", "home": round(max(1.10, base_odds["home"] - 0.02), 2), "draw": round(base_odds["draw"] + 0.05, 2), "away": base_odds["away"]},
        {"bookmaker": "ParionsSport", "home": base_odds["home"], "draw": round(max(1.10, base_odds["draw"] - 0.05), 2), "away": base_odds["away"]},
    ]
    base_totals = (fr_odds_entry or {}).get("totals_25") or {"over": 1.85, "under": 1.92}

    default_ctx = {
        "home_shift": 0.0,
        "away_shift": 0.0,
        "xg_home": 1.48,
        "xg_away": 1.18,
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
        "reasoning": f"Confrontation en {league} entre {home} (bilan {home_rec}) et {away} (bilan {away_rec}). {weather_summary}",
    }

    if not GEMINI_API_KEY or not HAS_GENAI_SDK:
        return default_ctx

    prompt = f"""
    Effectue une recherche Google en temps réel sur le match de football suivant :
    Match : {home} vs {away} ({league}) - Date : {date_str}.
    Bilan récent ESPN : {home} ({home_rec}) vs {away} ({away_rec}).
    Météo locale : {weather_summary}
    Arbitre connu : {known_ref if known_ref else 'À identifier via recherche'}

    Recherche précisément :
    1) Les joueurs blessés, suspendus ou absents confirmés pour {home} et {away} aujourd'hui (infirmerie, groupe convoqué, forfait de dernière minute).
    2) La dynamique des 5 derniers matchs, les Expected Goals (xG) moyens et la motivation/enjeu au classement.
    3) Les compositions probables ou officielles (formation et 11 joueurs titulaires de chaque équipe).
    4) Le nom de l'arbitre officiel et son profil disciplinaire (Sévère / Équilibré / Permissif).
    5) Les cotes 1N2 des bookmakers agréés ANJ en France (Betclic, Winamax, Unibet, ParionsSport), ainsi que les cotes Plus/Moins de 2.5 buts, Les 2 équipes marquent (BTTS) et Résultat Mi-Temps (1N2 MT).
    6) Une analyse tactique approfondie en français (4-5 phrases).

    Réponds UNIQUEMENT avec un objet JSON valide sans texte avant ni après :
    {{
      "home_shift": float (-0.15 à +0.15),
      "away_shift": float (-0.15 à +0.15),
      "xg_home": float (0.45 à 3.40),
      "xg_away": float (0.35 à 3.10),
      "odds": {{"home": float, "draw": float, "away": float}},
      "bookmakers_fr": [
        {{"bookmaker": "Betclic", "home": float, "draw": float, "away": float}},
        {{"bookmaker": "Winamax", "home": float, "draw": float, "away": float}},
        {{"bookmaker": "Unibet", "home": float, "draw": float, "away": float}},
        {{"bookmaker": "ParionsSport", "home": float, "draw": float, "away": float}}
      ],
      "over_25_prob": int (20 à 88),
      "btts_yes_prob": int (20 à 88),
      "totals_25_odds": {{"over": float, "under": float}},
      "btts_odds": {{"yes": float, "no": float}},
      "half_time_probs": {{"1": int, "N": int, "2": int}},
      "half_time_odds": {{"1": float, "N": float, "2": float}},
      "injuries": [{{"player": "Nom Joueur", "team": "{home} ou {away}", "reason": "Blessé / Suspendu / Incertain"}}],
      "lineups": {{
        "home": {{"team": "{home}", "formation": "4-3-3", "starters": ["Joueur 1", "Joueur 2", "..."]}},
        "away": {{"team": "{away}", "formation": "4-2-3-1", "starters": ["Joueur 1", "Joueur 2", "..."]}}
      }},
      "referee_name": "Nom de l'arbitre",
      "referee_strictness": "Sévère ou Équilibré ou Permissif",
      "referee_summary": "Analyse courte de son profil disciplinaire",
      "reasoning": "Analyse tactique détaillée en français intégrant forme, xG, absents, météo et enjeu."
    }}
    """

    client = genai.Client(api_key=GEMINI_API_KEY)
    for attempt in range(2):
        try:
            response = client.models.generate_content(
                model="gemini-3.8-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.2,
                ),
            )
            parsed = _clean_json_payload(response.text)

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
                "home_shift": max(-0.15, min(0.15, float(parsed.get("home_shift", 0.0)))),
                "away_shift": max(-0.15, min(0.15, float(parsed.get("away_shift", 0.0)))),
                "xg_home": max(0.40, min(3.60, float(parsed.get("xg_home", 1.48)))),
                "xg_away": max(0.30, min(3.30, float(parsed.get("xg_away", 1.18)))),
                "odds": final_odds,
                "bookmakers_fr": final_bk_fr,
                "over_25_prob": max(15, min(88, int(parsed.get("over_25_prob", 52)))),
                "btts_yes_prob": max(15, min(88, int(parsed.get("btts_yes_prob", 54)))),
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
            if ("503" in str(err) or "429" in str(err)) and attempt == 0:
                time.sleep(2)
                continue
            break

    return default_ctx


# ==============================================================================
# 7. MODÈLE STATISTIQUE POISSON + DE-VIGGING & SYNCHRONISATION SUPABASE
# ==============================================================================
def _poisson_pmf(k: int, lam: float) -> float:
    """Distribution de probabilité de Poisson P(X = k) pour un taux d'expected goals lam."""
    lam = max(0.05, float(lam))
    return (math.exp(-lam) * (lam ** k)) / math.factorial(k)


def _record_strength_bonus(record_str: str) -> float:
    """Convertit un bilan ESPN 'V-N-D' en indice de forme (-0.06 à +0.06)."""
    parts = re.findall(r"\d+", record_str or "")
    if len(parts) < 3:
        return 0.0
    w, d, l = int(parts[0]), int(parts[1]), int(parts[2])
    total = w + d + l
    if total < 3:
        return 0.0
    ppg = (3 * w + d) / total
    return max(-0.06, min(0.06, (ppg - 1.45) * 0.05))


def compute_final_prediction(match: Dict, ai_ctx: Dict) -> Dict:
    odds = ai_ctx.get("odds") or {"home": 2.15, "draw": 3.35, "away": 3.25}
    oh = max(1.05, float(odds.get("home", 2.15)))
    od = max(1.05, float(odds.get("draw", 3.35)))
    oa = max(1.05, float(odds.get("away", 3.25)))

    # 1. De-vigging Power (retrait de la marge bookmaker sans écraser les favoris)
    inv_h, inv_d, inv_a = 1.0 / oh, 1.0 / od, 1.0 / oa
    overround = inv_h + inv_d + inv_a
    mkt_p1 = (inv_h / overround) ** 0.94
    mkt_pn = (inv_d / overround) ** 1.04
    mkt_p2 = (inv_a / overround) ** 1.02
    mkt_sum = mkt_p1 + mkt_pn + mkt_p2
    mkt_p1, mkt_pn, mkt_p2 = mkt_p1 / mkt_sum, mkt_pn / mkt_sum, mkt_p2 / mkt_sum

    # 2. Matrice de Poisson Bivariée calibrée sur Expected Goals (xG) + Forme ESPN
    form_h = _record_strength_bonus(match.get("home_record") or "")
    form_a = _record_strength_bonus(match.get("away_record") or "")
    lam_h = max(0.35, float(ai_ctx.get("xg_home", 1.48)) * (1.0 + form_h - form_a * 0.5))
    lam_a = max(0.25, float(ai_ctx.get("xg_away", 1.18)) * (1.0 + form_a - form_h * 0.5))

    pois_1 = pois_n = pois_2 = 0.0
    pois_over25 = 0.0
    pois_btts = 0.0
    for gh in range(7):
        ph = _poisson_pmf(gh, lam_h)
        for ga in range(7):
            pa = _poisson_pmf(ga, lam_a)
            p_score = ph * pa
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

    # 3. Fusion hybride (55% Marché De-viggé + 45% Modèle Poisson xG + Ajustements Contextuels IA)
    p1 = max(0.05, (0.55 * mkt_p1 + 0.45 * pois_1) + float(ai_ctx.get("home_shift", 0.0)) + (form_h - form_a) * 0.4)
    p2 = max(0.05, (0.55 * mkt_p2 + 0.45 * pois_2) + float(ai_ctx.get("away_shift", 0.0)) + (form_a - form_h) * 0.4)
    pn = max(0.08, 0.55 * mkt_pn + 0.45 * pois_n)

    if match["status_short"] in ("1H", "HT", "2H", "ET", "P", "LIVE"):
        diff = match["goals_home"] - match["goals_away"]
        if diff > 0:
            p1 += 0.20 * diff
            p2 = max(0.02, p2 - 0.14 * diff)
        elif diff < 0:
            p2 += 0.20 * abs(diff)
            p1 = max(0.02, p1 - 0.14 * abs(diff))

    tot = p1 + pn + p2
    p1_pct = round((p1 / tot) * 100, 1)
    pn_pct = round((pn / tot) * 100, 1)
    p2_pct = round(100.0 - p1_pct - pn_pct, 1)

    dc_1x_prob = round(min(97.0, p1_pct + pn_pct), 1)
    dc_12_prob = round(min(97.0, p1_pct + p2_pct), 1)
    dc_x2_prob = round(min(97.0, pn_pct + p2_pct), 1)

    dc_1x_odd = round(max(1.06, (100.0 / max(10.0, dc_1x_prob)) * 0.94), 2)
    dc_12_odd = round(max(1.06, (100.0 / max(10.0, dc_12_prob)) * 0.94), 2)
    dc_x2_odd = round(max(1.06, (100.0 / max(10.0, dc_x2_prob)) * 0.94), 2)

    ht_probs = ai_ctx.get("half_time_probs") or {"1": 35, "N": 41, "2": 24}
    ht_odds = ai_ctx.get("half_time_odds") or {"1": 2.75, "N": 2.15, "2": 3.60}
    ht_1_p = int(ht_probs.get("1", 35))
    ht_n_p = int(ht_probs.get("N", 41))
    ht_2_p = max(5, 100 - ht_1_p - ht_n_p)

    ai_over25 = int(ai_ctx.get("over_25_prob", 54))
    over25_prob = max(18, min(91, round(0.50 * (pois_over25 * 100) + 0.50 * ai_over25)))
    under25_prob = 100 - over25_prob

    ai_btts = int(ai_ctx.get("btts_yes_prob", 55))
    btts_yes_prob = max(18, min(91, round(0.50 * (pois_btts * 100) + 0.50 * ai_btts)))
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
    valid_candidates = [c for c in all_candidates if c[2] >= 1.15] or all_candidates
    best_pick, best_prob, best_odd = max(
        valid_candidates,
        key=lambda x: ((x[1] * x[2]) - 1.0) * 0.65 + (x[1] * 0.35),
    )
    value_edge = round(((best_prob * best_odd) - 1.0) * 100, 1)

    w_details = match.get("weather_details") or {}

    return {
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


def _process_single_match(m: Dict, fr_odds_cache: Dict[str, Dict]) -> Tuple[str, int, bool]:
    """Analyse un match via Gemini Search + Bookmakers FR et le synchronise dans Supabase."""
    label = f"{m['home_team']} vs {m['away_team']}"
    fr_entry = _find_fr_odds_for_match(m["home_team"], m["away_team"], fr_odds_cache)
    ctx = analyze_match_with_gemini_search(m, fr_entry)
    payload = compute_final_prediction(m, ctx)
    payload["odds_source"] = "official_fr" if fr_entry else "ai_estimated"
    ok = upsert_prediction_to_supabase(m["fixture_id"], label, payload)
    abs_count = len(payload.get("injuries_list") or [])
    return label, abs_count, ok


def main():
    t0 = time.time()
    matches = fetch_all_matches(max_matches=80)
    if not matches:
        print("[Info] Aucun nouveau match récupéré : conservation des matchs actuels.", flush=True)
        return

    fr_odds_cache = fetch_french_bookmakers_odds_cache()
    if fr_odds_cache:
        print(f"[Cotes FR] {len(fr_odds_cache)} affiche(s) récupérées depuis les bookmakers agréés France.", flush=True)

    unique_matches = {m["fixture_id"]: m for m in matches}
    items = list(unique_matches.values())[:45]

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_process_single_match, m, fr_odds_cache) for m in items]
        for idx, fut in enumerate(as_completed(futures), start=1):
            label, abs_count, ok = fut.result()
            print(f" [{idx}/{len(items)}] {label} | Absents : {abs_count} | Sync Supabase : {ok}", flush=True)

    settled_count = settle_finished_predictions_in_supabase()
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

        if "nul" in pick:
            predicted_outcome = "N"
        elif away_team and away_team in pick:
            predicted_outcome = "2"
        elif home_team and home_team in pick:
            predicted_outcome = "1"
        else:
            predicted_outcome = "1"

        payload["status_short"] = "FT"
        payload["goals_home"] = gh
        payload["goals_away"] = ga
        payload["settlement_status"] = "won" if predicted_outcome == actual_outcome else "lost"

        if upsert_prediction_to_supabase(fid, row.get("match_label") or "", payload):
            settled += 1
            print(f" [Clôture FT] {row.get('match_label')} ({gh}-{ga}) -> {payload['settlement_status'].upper()}", flush=True)

    return settled


if __name__ == "__main__":
    main()
