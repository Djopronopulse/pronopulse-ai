"""
PronoPulse AI - Moteur Backend IA Ultra-Rapide (100 % ESPN Parallèle + Météo Open-Meteo + Gemini 3.8 Flash Search)
Analyse en parallèle les matchs en direct et à venir dans les 24h, récupère la météo exacte du stade,
extrait les absents, les compositions et l'arbitre officiel, puis synchronise dans Supabase.
"""

import json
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
# 1. CONFIGURATION DES CLÉS (ENVIRONNEMENT GITHUB SECRETS)
# ==============================================================================
SUPABASE_URL = (os.getenv("SUPABASE_URL") or "https://ydjqybqpgwdahfymydzp.supabase.co").strip().rstrip("/")
SUPABASE_SERVICE_KEY = (
    os.getenv("SUPABASE_SERVICE_KEY")
    or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    or os.getenv("SUPABASE_KEY")
    or os.getenv("SUPABASE_ANON_KEY")
    or ""
).strip()
GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip()

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
}

# ==============================================================================
# 2. LISTE EXACTE DES COMPÉTITIONS SUIVIES SUR ESPN
# ==============================================================================
ESPN_LEAGUES: List[Tuple[str, str]] = [
    # France
    ("fra.1", "Ligue 1 • France"),
    ("fra.2", "Ligue 2 • France"),
    ("fra.coupe_de_france", "Coupe de France • France"),
    ("fra.coupe_de_la_ligue", "Coupe de la Ligue • France"),
    # Angleterre
    ("eng.1", "Premier League • Angleterre"),
    ("eng.2", "Championship • Angleterre"),
    ("eng.3", "League One • Angleterre"),
    ("eng.fa", "FA Cup • Angleterre"),
    ("eng.league_cup", "EFL Cup • Angleterre"),
    # Espagne
    ("esp.1", "La Liga • Espagne"),
    ("esp.2", "Segunda División • Espagne"),
    ("esp.copa_del_rey", "Copa del Rey • Espagne"),
    # Italie
    ("ita.1", "Serie A • Italie"),
    ("ita.2", "Serie B • Italie"),
    ("ita.coppa_italia", "Coppa Italia • Italie"),
    # Allemagne
    ("ger.1", "Bundesliga • Allemagne"),
    ("ger.2", "2. Bundesliga • Allemagne"),
    ("ger.dfb_pokal", "DFB-Pokal • Allemagne"),
    # Portugal, Pays-Bas, Belgique, Écosse
    ("por.1", "Primeira Liga • Portugal"),
    ("por.taca.portugal", "Taça de Portugal • Portugal"),
    ("ned.1", "Eredivisie • Pays-Bas"),
    ("ned.cup", "KNVB Beker • Pays-Bas"),
    ("bel.1", "Jupiler Pro League • Belgique"),
    ("sco.1", "Premiership • Écosse"),
    # Turquie, Grèce, Suisse, Autriche, Scandinavie, Pologne
    ("tur.1", "Süper Lig • Turquie"),
    ("gre.1", "Super League • Grèce"),
    ("sui.1", "Super League • Suisse"),
    ("aut.1", "Bundesliga • Autriche"),
    ("den.1", "Superliga • Danemark"),
    ("nor.1", "Eliteserien • Norvège"),
    ("swe.1", "Allsvenskan • Suède"),
    ("pol.1", "Ekstraklasa • Pologne"),
    # Compétitions Européennes & Internationales
    ("uefa.champions", "UEFA Champions League"),
    ("uefa.europa", "UEFA Europa League"),
    ("uefa.europa.conf", "UEFA Conference League"),
    ("fifa.world", "Coupe du Monde FIFA"),
    ("uefa.euro", "Euro UEFA"),
    ("uefa.nations", "UEFA Nations League"),
    ("caf.nations", "Coupe d'Afrique des Nations"),
    ("conmebol.america", "Copa América"),
]

# ==============================================================================
# 3. CACHE MÉTÉO STADE & VILLES (OPEN-METEO GRATUIT ILLIMITÉ)
# ==============================================================================
_GEO_CACHE: Dict[str, Optional[Tuple[float, float, str]]] = {}

WMO_WEATHER_FR = {
    0: "Ciel parfaitement dégagé",
    1: "Ciel principalement dégagé",
    2: "Passages nuageux",
    3: "Ciel couvert",
    45: "Brouillard",
    48: "Brouillard givrant",
    51: "Bruine légère",
    53: "Bruine modérée",
    55: "Bruine dense",
    61: "Pluie faible",
    63: "Pluie modérée",
    65: "Forte pluie",
    71: "Chutes de neige légères",
    73: "Chutes de neige modérées",
    75: "Fortes chutes de neige",
    80: "Averses légères",
    81: "Averses modérées",
    82: "Averses violentes",
    95: "Orage",
    96: "Orage avec grêle légère",
    99: "Orage violent avec grêle",
}


def _geocode_location(query: str) -> Optional[Tuple[float, float, str]]:
    clean_q = re.sub(r"\(.*?\)", "", query or "").strip()
    if not clean_q or len(clean_q) < 3:
        return None
    if clean_q in _GEO_CACHE:
        return _GEO_CACHE[clean_q]

    try:
        res = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": clean_q, "count": 1, "language": "fr", "format": "json"},
            timeout=4,
        )
        if res.status_code == 200:
            results = res.json().get("results") or []
            if results:
                r0 = results[0]
                val = (float(r0["latitude"]), float(r0["longitude"]), r0.get("name") or clean_q)
                _GEO_CACHE[clean_q] = val
                return val
    except Exception:
        pass

    _GEO_CACHE[clean_q] = None
    return None


def fetch_venue_weather(venue: str, home_team: str, kickoff_iso: str) -> Dict:
    """Récupère les prévisions météo horaires exactes (Open-Meteo) au stade du match."""
    coords = _geocode_location(venue) or _geocode_location(home_team)
    if not coords:
        return {
            "temp_c": None,
            "wind_kmh": None,
            "humidity": None,
            "precip_mm": 0.0,
            "condition": "Conditions standards",
            "summary": "Conditions météo standards prévues au coup d’envoi.",
        }

    lat, lon, resolved_city = coords
    try:
        ko_dt = datetime.fromisoformat(kickoff_iso.replace("Z", "+00:00"))
    except Exception:
        ko_dt = datetime.now(timezone.utc)

    date_str = ko_dt.strftime("%Y-%m-%d")
    target_hour = ko_dt.hour

    try:
        res = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
                "start_date": date_str,
                "end_date": date_str,
                "timezone": "UTC",
            },
            timeout=4,
        )
        if res.status_code == 200:
            hourly = res.json().get("hourly") or {}
            temps = hourly.get("temperature_2m") or []
            hums = hourly.get("relative_humidity_2m") or []
            precips = hourly.get("precipitation") or []
            codes = hourly.get("weather_code") or []
            winds = hourly.get("wind_speed_10m") or []

            idx = min(target_hour, len(temps) - 1) if temps else -1
            if idx >= 0:
                temp_c = round(float(temps[idx]), 1)
                hum = int(hums[idx]) if idx < len(hums) else 60
                precip = round(float(precips[idx]), 1) if idx < len(precips) else 0.0
                w_code = int(codes[idx]) if idx < len(codes) else 1
                wind_kmh = round(float(winds[idx]), 1) if idx < len(winds) else 10.0
                cond_fr = WMO_WEATHER_FR.get(w_code, "Temps variable")

                impact_note = "Pelouse rapide et conditions idéales pour le jeu."
                if precip >= 1.5:
                    impact_note = "Pelouse humide/glissante : risque d'accélération du ballon et de duels engagés."
                elif wind_kmh >= 32:
                    impact_note = "Vent soutenu pouvant perturber les longs ballons et coups de pied arrêtés."
                elif temp_c <= 3:
                    impact_note = "Température fraîche exigeant une forte intensité physique dès l'entame."

                summary = f"{cond_fr} à {resolved_city} ({temp_c}°C, vent {wind_kmh} km/h, humidité {hum}%). {impact_note}"
                return {
                    "temp_c": temp_c,
                    "wind_kmh": wind_kmh,
                    "humidity": hum,
                    "precip_mm": precip,
                    "condition": cond_fr,
                    "summary": summary,
                }
    except Exception:
        pass

    return {
        "temp_c": None,
        "wind_kmh": None,
        "humidity": None,
        "precip_mm": 0.0,
        "condition": "Conditions standards",
        "summary": "Conditions météo standards prévues au coup d’envoi.",
    }


# ==============================================================================
# 4. RÉCUPÉRATION DES COMPOSITIONS, ABSENTS & ARBITRE SUR ESPN SUMMARY
# ==============================================================================
def fetch_espn_event_details(slug: str, event_id: str, home_name: str, away_name: str) -> Dict:
    """Interroge le résumé ESPN d'un match pour récupérer compositions, blessés et arbitre."""
    details = {"injuries": [], "lineups": {}, "referee": None}
    if not slug or not event_id:
        return details

    try:
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary"
        res = requests.get(url, params={"event": event_id}, headers=BROWSER_HEADERS, timeout=4)
        if res.status_code != 200:
            return details
        data = res.json()

        # 1. Arbitre officiel
        game_info = data.get("gameInfo") or {}
        officials = game_info.get("officials") or []
        if officials:
            details["referee"] = officials[0].get("fullName") or officials[0].get("displayName")

        # 2. Blessés / Absents officiels ESPN
        for team_inj in data.get("injuries") or []:
            t_name = (team_inj.get("team") or {}).get("displayName") or "Équipe"
            for item in team_inj.get("injuries") or []:
                athlete = item.get("athlete") or {}
                p_name = athlete.get("displayName") or athlete.get("shortName")
                status_txt = item.get("status") or (item.get("details") or {}).get("type") or "Absent"
                if p_name:
                    details["injuries"].append({
                        "player": p_name,
                        "team": t_name,
                        "reason": str(status_txt),
                    })

        # 3. Compositions (Rosters)
        rosters = data.get("rosters") or []
        for idx, r in enumerate(rosters[:2]):
            t_obj = r.get("team") or {}
            t_name = t_obj.get("displayName") or (home_name if idx == 0 else away_name)
            formation = r.get("formation") or "XI Titulaire"
            starters = []
            for entry in r.get("roster") or []:
                if entry.get("starter"):
                    ath = entry.get("athlete") or {}
                    nm = ath.get("shortName") or ath.get("displayName")
                    if nm:
                        starters.append(nm)
            side_key = "home" if (r.get("homeAway") == "home" or idx == 0) else "away"
            if starters:
                details["lineups"][side_key] = {
                    "team": t_name,
                    "formation": formation,
                    "starters": starters[:11],
                }
    except Exception:
        pass

    return details


# ==============================================================================
# 5. COLLECTE 100 % ESPN EN PARALLÈLE (EN DIRECT + À VENIR SOUS 24H)
# ==============================================================================
def _fetch_league_scoreboard(slug: str, league_label: str, tomorrow_str: str, now_utc: datetime, cutoff_24h: datetime) -> List[Dict]:
    """Interroge un championnat ESPN (aujourd'hui et demain) et enrichit ses matchs."""
    found = []
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
    seen_ids = set()

    for query_params in [None, {"dates": tomorrow_str}]:
        try:
            res = requests.get(url, params=query_params, headers=BROWSER_HEADERS, timeout=5)
            if res.status_code != 200:
                continue
            for ev in res.json().get("events") or []:
                ev_id_str = str(ev.get("id") or "")
                if not ev_id_str or ev_id_str in seen_ids:
                    continue
                seen_ids.add(ev_id_str)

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

                found.append({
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
                })
        except Exception:
            continue
    return found


def fetch_all_matches(max_matches: int = 80) -> List[Dict]:
    """Récupère en parallèle tous les matchs en direct et à venir dans les 24h via ESPN."""
    now_utc = datetime.now(timezone.utc)
    cutoff_24h = now_utc + timedelta(hours=24)
    tomorrow_str = (now_utc + timedelta(days=1)).strftime("%Y%m%d")

    collected: Dict[int, Dict] = {}

    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [
            pool.submit(_fetch_league_scoreboard, slug, league_label, tomorrow_str, now_utc, cutoff_24h)
            for slug, league_label in ESPN_LEAGUES
        ]
        for fut in as_completed(futures):
            for match_item in fut.result() or []:
                fid = match_item["fixture_id"]
                if fid not in collected and len(collected) < max_matches:
                    collected[fid] = match_item

    all_matches = list(collected.values())
    live_count = sum(1 for m in all_matches if m["status_short"] in ("1H", "HT", "2H", "ET", "P", "LIVE"))
    upcoming_count = len(all_matches) - live_count

    print(f"[{now_utc.strftime('%H:%M')}] {live_count} match(s) en direct détecté(s).", flush=True)
    print(f"[{now_utc.strftime('%H:%M')}] {upcoming_count} match(s) à venir sous 24h trouvé(s).", flush=True)
    return all_matches


# ==============================================================================
# 6. ANALYSE IA GEMINI 3.8 FLASH + RECHERCHE GOOGLE EN TEMPS RÉEL
# ==============================================================================
def _clean_json_payload(raw_text: str) -> Dict:
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def analyze_match_with_gemini_search(match: Dict) -> Dict:
    """Utilise Gemini 3.8 Flash + Google Search en temps réel pour les blessés, compos, arbitre et tactique."""
    home = match["home_team"]
    away = match["away_team"]
    league = match["league"]
    date_str = str(match.get("kickoff") or "")[:10]
    weather_summary = (match.get("weather_details") or {}).get("summary") or "Conditions standards"
    known_ref = match.get("referee_name") or ""

    default_ctx = {
        "home_shift": 0.0,
        "away_shift": 0.0,
        "odds": {"home": 2.15, "draw": 3.35, "away": 3.25},
        "injuries": match.get("injuries_raw") or [],
        "lineups": match.get("lineups") or {},
        "referee_name": known_ref or "Arbitre officiel désigné",
        "referee_strictness": "Équilibré",
        "referee_summary": "Profil disciplinaire équilibré, gestion classique des duels et cartons.",
        "reasoning": f"Confrontation équilibrée en {league} entre {home} et {away}. {weather_summary}",
    }

    if not GEMINI_API_KEY or not HAS_GENAI_SDK:
        return default_ctx

    prompt = f"""
    Effectue une recherche Google en temps réel sur le match de football suivant :
    Match : {home} vs {away} ({league}) - Date : {date_str}.
    Météo locale : {weather_summary}
    Arbitre connu : {known_ref if known_ref else 'À identifier via recherche'}

    Recherche précisément :
    1) Les joueurs blessés, suspendus ou absents confirmés pour {home} et {away} aujourd'hui (infirmerie, groupe convoqué, forfait de dernière minute).
    2) Les compositions probables ou officielles (formation et 11 joueurs titulaires de chaque équipe).
    3) Le nom de l'arbitre officiel et son profil disciplinaire (Sévère / Équilibré / Permissif).
    4) Les cotes 1N2 moyennes du marché et une analyse tactique approfondie en français (4-5 phrases).

    Réponds UNIQUEMENT avec un objet JSON valide sans texte avant ni après :
    {{
      "home_shift": float (-0.12 à +0.12),
      "away_shift": float (-0.12 à +0.12),
      "odds": {{"home": float, "draw": float, "away": float}},
      "injuries": [{{"player": "Nom Joueur", "team": "{home} ou {away}", "reason": "Blessé / Suspendu / Incertain"}}],
      "lineups": {{
        "home": {{"team": "{home}", "formation": "4-3-3", "starters": ["Joueur 1", "Joueur 2", "..."]}},
        "away": {{"team": "{away}", "formation": "4-2-3-1", "starters": ["Joueur 1", "Joueur 2", "..."]}}
      }},
      "referee_name": "Nom de l'arbitre",
      "referee_strictness": "Sévère ou Équilibré ou Permissif",
      "referee_summary": "Analyse courte de son profil disciplinaire",
      "reasoning": "Analyse tactique détaillée en français intégrant forme, absents, météo et enjeu."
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

            # Fusion des absents ESPN + Gemini sans doublons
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

            # Conserver les compositions officielles ESPN si déjà présentes, sinon celles de Gemini
            final_lineups = match.get("lineups") if match.get("lineups") else (parsed.get("lineups") or {})

            return {
                "home_shift": max(-0.12, min(0.12, float(parsed.get("home_shift", 0.0)))),
                "away_shift": max(-0.12, min(0.12, float(parsed.get("away_shift", 0.0)))),
                "odds": parsed.get("odds") or default_ctx["odds"],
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
# 7. CALCUL PROBABILITÉS & SYNCHRONISATION SUPABASE
# ==============================================================================
def compute_final_prediction(match: Dict, ai_ctx: Dict) -> Dict:
    odds = ai_ctx.get("odds") or {"home": 2.15, "draw": 3.35, "away": 3.25}
    oh = max(1.05, float(odds.get("home", 2.15)))
    od = max(1.05, float(odds.get("draw", 3.35)))
    oa = max(1.05, float(odds.get("away", 3.25)))

    inv_sum = (1.0 / oh) + (1.0 / od) + (1.0 / oa)
    base_p1 = (1.0 / oh) / inv_sum
    base_pn = (1.0 / od) / inv_sum
    base_p2 = (1.0 / oa) / inv_sum

    p1 = max(0.05, base_p1 + float(ai_ctx.get("home_shift", 0.0)))
    p2 = max(0.05, base_p2 + float(ai_ctx.get("away_shift", 0.0)))
    pn = max(0.08, base_pn)

    if match["status_short"] in ("1H", "HT", "2H", "ET", "P", "LIVE"):
        diff = match["goals_home"] - match["goals_away"]
        if diff > 0:
            p1 += 0.18 * diff
            p2 = max(0.03, p2 - 0.12 * diff)
        elif diff < 0:
            p2 += 0.18 * abs(diff)
            p1 = max(0.03, p1 - 0.12 * abs(diff))

    tot = p1 + pn + p2
    p1_pct = round((p1 / tot) * 100, 1)
    pn_pct = round((pn / tot) * 100, 1)
    p2_pct = round(100.0 - p1_pct - pn_pct, 1)

    candidates = [
        (f"Victoire {match['home_team']}", p1_pct / 100.0, oh),
        ("Match Nul", pn_pct / 100.0, od),
        (f"Victoire {match['away_team']}", p2_pct / 100.0, oa),
    ]
    best_pick, best_prob, best_odd = max(candidates, key=lambda x: (x[1] * x[2]) - 1.0)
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
    except Exception as exc:
        print(f"[Erreur réseau Supabase] {exc}", flush=True)
        return False


def _process_single_match(m: Dict) -> Tuple[str, int, bool]:
    """Analyse un match via Gemini Search et le synchronise immédiatement dans Supabase."""
    label = f"{m['home_team']} vs {m['away_team']}"
    ctx = analyze_match_with_gemini_search(m)
    payload = compute_final_prediction(m, ctx)
    ok = upsert_prediction_to_supabase(m["fixture_id"], label, payload)
    abs_count = len(payload.get("injuries_list") or [])
    return label, abs_count, ok


def main():
    t0 = time.time()
    matches = fetch_all_matches(max_matches=80)
    if not matches:
        print("[Info] Aucun nouveau match récupéré : conservation des matchs actuels.", flush=True)
        return

    unique_matches = {m["fixture_id"]: m for m in matches}
    items = list(unique_matches.values())[:45]

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_process_single_match, m) for m in items]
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

    # Récupère les scores finaux des matchs terminés sur ESPN (aujourd'hui et hier)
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
