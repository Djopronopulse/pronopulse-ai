"""
PronoPulse AI - Moteur de Prédiction Sportive Hybride (Quantitatif + NLP Vestiaire + CRON Autonome)
Dépendances à installer : pip install requests google-genai pydantic schedule
"""

import os
import json
import time
import requests
from datetime import datetime, timedelta
from typing import List, Dict
from urllib.parse import urlparse
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# Configuration des clés API (définies dans les Secrets GitHub Actions)
API_FOOTBALL_KEY = os.getenv("API_FOOTBALL_KEY", "VOTRE_CLE_API_FOOTBALL").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "VOTRE_CLE_API_GEMINI").strip()
_RAW_SB_URL = os.getenv("SUPABASE_URL", "https://votre-projet.supabase.co").strip()
_PARSED_SB = urlparse(_RAW_SB_URL if _RAW_SB_URL.startswith("http") else f"https://{_RAW_SB_URL}")
SUPABASE_URL = f"{_PARSED_SB.scheme}://{_PARSED_SB.netloc}".rstrip("/")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "VOTRE_CLE_SERVICE_ROLE_SUPABASE").strip()

# Initialisation du client officiel Google GenAI
client = genai.Client(api_key=GEMINI_API_KEY)

# IDs des compétitions couvertes (Coupes d'Europe, Top 5, Ligue 2, Championship, Serie B, etc.)
TOP_LEAGUE_IDS = {
    2,    # UEFA Champions League
    3,    # UEFA Europa League
    848,  # UEFA Conference League
    39,   # Premier League (Angleterre)
    40,   # Championship (Angleterre D2)
    61,   # Ligue 1 (France)
    62,   # Ligue 2 (France D2)
    140,  # La Liga (Espagne)
    141,  # La Liga 2 (Espagne D2)
    135,  # Serie A (Italie)
    136,  # Serie B (Italie D2)
    78,   # Bundesliga (Allemagne)
    79,   # 2. Bundesliga (Allemagne D2)
    94,   # Primeira Liga (Portugal)
    88,   # Eredivisie (Pays-Bas)
    144,  # Jupiler Pro League (Belgique)
    203,  # Süper Lig (Turquie)
    253,  # MLS (États-Unis)
    71,   # Serie A (Brésil)
    128,  # Liga Profesional (Argentine)
}


class AbsenceItem(BaseModel):
    team: str = Field(description="Nom de l'équipe concernée")
    player: str = Field(description="Nom du joueur absent ou incertain")
    reason: str = Field(description="Motif court (ex: Blessure musculaire, Suspendu)")


class ContextAnalysisResult(BaseModel):
    """Schéma JSON structuré retourné par Gemini pour l'analyse du match."""
    home_injury_impact: int = Field(description="Impact négatif des absences domicile entre -25 et 0")
    away_injury_impact: int = Field(description="Impact négatif des absences extérieur entre -25 et 0")
    home_locker_room_score: int = Field(description="Climat vestiaire domicile entre -15 et +15")
    away_locker_room_score: int = Field(description="Climat vestiaire extérieur entre -15 et +15")
    reported_absences: List[AbsenceItem] = Field(default_factory=list, description="Liste des joueurs blessés ou suspendus identifiés pour les deux équipes")
    key_signals_summary: str = Field(description="Résumé concis en français des facteurs clés du match")


def fetch_today_real_fixtures(max_matches: int = 80) -> List[Dict]:
    """
    Récupère TOUS les vrais matchs du jour et de demain (timezone Europe/Paris)
    depuis API-Football (jusqu'à 80 matchs) en priorisant les 20 compétitions majeures.
    """
    if "VOTRE_CLE" in API_FOOTBALL_KEY or not API_FOOTBALL_KEY:
        print("[Avertissement] API_FOOTBALL_KEY manquante ou invalide.")
        return []

    today_dt = datetime.utcnow()
    dates_to_check = [
        today_dt.strftime("%Y-%m-%d"),
        (today_dt + timedelta(days=1)).strftime("%Y-%m-%d"),
    ]
    headers = {
        "x-rapidapi-host": "v3.football.api-sports.io",
        "x-rapidapi-key": API_FOOTBALL_KEY,
    }
    all_fixtures = []
    seen_ids = set()

    for d_str in dates_to_check:
        try:
            url = f"https://v3.football.api-sports.io/fixtures?date={d_str}&timezone=Europe/Paris"
            resp = requests.get(url, headers=headers, timeout=15).json()
            if resp.get("errors"):
                print(f"[Info API-Football {d_str}] {resp.get('errors')}")
            for f in resp.get("response", []):
                fid = f.get("fixture", {}).get("id")
                status_short = f.get("fixture", {}).get("status", {}).get("short", "")
                if fid and fid not in seen_ids and status_short in {"NS", "TBD", "1H", "HT", "2H"}:
                    seen_ids.add(fid)
                    all_fixtures.append(f)
        except Exception as e:
            print(f"[Erreur récupération calendrier API-Football {d_str}] {e}")

    print(f"[Calendrier API-Football] {len(all_fixtures)} matchs bruts trouvés sur J et J+1.")

    # Prioriser les 20 ligues sélectionnées (dont Portugal 94 et Turquie 203), puis compléter
    top_fixtures = [f for f in all_fixtures if f.get("league", {}).get("id") in TOP_LEAGUE_IDS]
    other_fixtures = [f for f in all_fixtures if f.get("league", {}).get("id") not in TOP_LEAGUE_IDS]
    combined = top_fixtures + other_fixtures
    return combined[:max_matches]


def fetch_live_fixtures_snapshot() -> List[Dict]:
    """
    Récupère en 1 seule requête API officielle tous les matchs actuellement en direct
    (scores, minute de jeu, statut mi-temps) pour alimenter l'onglet Live du site.
    """
    if "VOTRE_CLE" in API_FOOTBALL_KEY or not API_FOOTBALL_KEY:
        return []
    headers = {
        "x-rapidapi-host": "v3.football.api-sports.io",
        "x-rapidapi-key": API_FOOTBALL_KEY,
    }
    try:
        resp = requests.get("https://v3.football.api-sports.io/fixtures?live=all", headers=headers, timeout=15).json()
        live_list = resp.get("response", [])
        top_live = [f for f in live_list if f.get("league", {}).get("id") in TOP_LEAGUE_IDS]
        other_live = [f for f in live_list if f.get("league", {}).get("id") not in TOP_LEAGUE_IDS]
        return (top_live + other_live)[:25]
    except Exception as e:
        print(f"[Info Live Snapshot] {e}")
        return []


def fetch_live_match_statistics(fixture_id: int) -> Dict:
    """
    Récupère les statistiques en direct d'un match en cours (possession, tirs,
    tirs cadrés, corners, fautes, cartons) via API-Football.
    """
    default_stats = {
        "possession": {"home": 50, "away": 50},
        "shots_total": {"home": 0, "away": 0},
        "shots_on_goal": {"home": 0, "away": 0},
        "corners": {"home": 0, "away": 0},
        "fouls": {"home": 0, "away": 0},
        "yellow_cards": {"home": 0, "away": 0},
        "red_cards": {"home": 0, "away": 0},
    }
    if "VOTRE_CLE" in API_FOOTBALL_KEY or not API_FOOTBALL_KEY:
        return default_stats

    headers = {
        "x-rapidapi-host": "v3.football.api-sports.io",
        "x-rapidapi-key": API_FOOTBALL_KEY,
    }
    try:
        url = f"https://v3.football.api-sports.io/fixtures/statistics?fixture={fixture_id}"
        resp = requests.get(url, headers=headers, timeout=10).json()
        teams_stats = resp.get("response", [])
        if len(teams_stats) < 2:
            return default_stats

        def parse_stat_map(team_entry: Dict) -> Dict:
            mapping = {}
            for s in team_entry.get("statistics", []):
                val = s.get("value")
                if isinstance(val, str) and val.endswith("%"):
                    val = int(val.replace("%", "").strip() or 0)
                elif val is None:
                    val = 0
                mapping[s.get("type", "")] = val
            return mapping

        h_map = parse_stat_map(teams_stats[0])
        a_map = parse_stat_map(teams_stats[1])

        return {
            "possession": {"home": int(h_map.get("Ball Possession", 50)), "away": int(a_map.get("Ball Possession", 50))},
            "shots_total": {"home": int(h_map.get("Total Shots", 0)), "away": int(a_map.get("Total Shots", 0))},
            "shots_on_goal": {"home": int(h_map.get("Shots on Goal", 0)), "away": int(a_map.get("Shots on Goal", 0))},
            "corners": {"home": int(h_map.get("Corner Kicks", 0)), "away": int(a_map.get("Corner Kicks", 0))},
            "fouls": {"home": int(h_map.get("Fouls", 0)), "away": int(a_map.get("Fouls", 0))},
            "yellow_cards": {"home": int(h_map.get("Yellow Cards", 0)), "away": int(a_map.get("Yellow Cards", 0))},
            "red_cards": {"home": int(h_map.get("Red Cards", 0)), "away": int(a_map.get("Red Cards", 0))},
        }
    except Exception as e:
        print(f"[Info Stats Live API-Football] {e}")
        return default_stats


def fetch_match_quantitative_data(fixture_obj: Dict, fetch_injuries: bool = True, fetch_live_stats: bool = False) -> Dict:
    """
    Extrait les informations officielles d'un match et interroge API-Football
    pour récupérer la liste des joueurs blessés/suspendus ainsi que le score et les stats live.
    """
    fixture_id = fixture_obj["fixture"]["id"]
    home_team = fixture_obj["teams"]["home"]["name"]
    away_team = fixture_obj["teams"]["away"]["name"]
    league_name = f"{fixture_obj['league']['name']} • {fixture_obj['league']['country']}"
    kickoff_iso = fixture_obj["fixture"]["date"]
    venue_name = fixture_obj["fixture"].get("venue", {}).get("name") or "Stade officiel"
    status_short = fixture_obj["fixture"].get("status", {}).get("short", "NS")
    elapsed_min = fixture_obj["fixture"].get("status", {}).get("elapsed") or 0
    goals_home = fixture_obj.get("goals", {}).get("home")
    goals_away = fixture_obj.get("goals", {}).get("away")

    headers = {
        "x-rapidapi-host": "v3.football.api-sports.io",
        "x-rapidapi-key": API_FOOTBALL_KEY,
    }

    injuries_raw = []
    base_prob = {"home": 0.42, "draw": 0.28, "away": 0.30}
    bookmaker_odds = {"home": 2.15, "draw": 3.40, "away": 3.25}

    if fetch_injuries:
        try:
            inj_url = f"https://v3.football.api-sports.io/injuries?fixture={fixture_id}"
            inj_resp = requests.get(inj_url, headers=headers, timeout=10).json()
            raw_items = inj_resp.get("response", [])

            seen_players = set()
            for item in raw_items[:10]:
                p_name = item.get("player", {}).get("name", "")
                if p_name and p_name not in seen_players:
                    seen_players.add(p_name)
                    injuries_raw.append({
                        "team": item.get("team", {}).get("name", ""),
                        "player": p_name,
                        "reason": item.get("player", {}).get("reason") or "Blessé / Suspendu",
                    })
        except Exception as e:
            print(f"[Info blessures API-Football] {e}")

    live_stats = fetch_live_match_statistics(fixture_id) if fetch_live_stats else None

    return {
        "fixture_id": fixture_id,
        "league": league_name,
        "kickoff": kickoff_iso,
        "venue": venue_name,
        "status_short": status_short,
        "elapsed": elapsed_min,
        "goals_home": goals_home if goals_home is not None else 0,
        "goals_away": goals_away if goals_away is not None else 0,
        "home_team": home_team,
        "away_team": away_team,
        "base_prob": base_prob,
        "bookmaker_odds": bookmaker_odds,
        "injuries_raw": injuries_raw,
        "live_stats": live_stats,
    }


def analyze_context_with_gemini(home_team: str, away_team: str, injuries: List[Dict]) -> ContextAnalysisResult:
    """
    Utilise Gemini 2.5 Flash avec recherche web intégrée pour récupérer les derniers
    blessés et suspendus annoncés avant le match et évaluer leur impact réel.
    """
    prompt = f"""
    Tu es un analyste sportif expert spécialisé dans la détection de signaux faibles avant-match.
    Analyse la rencontre : {home_team} (Domicile) vs {away_team} (Extérieur).

    Liste officielle connue des absents via flux API :
    {json.dumps(injuries, ensure_ascii=False)}

    1. Recherche les informations récentes d'avant-match (blessures, suspensions, forfaits de dernière minute) pour {home_team} et {away_team}, et liste tous les joueurs absents ou très incertains dans `reported_absences` (sans inventer de faux joueurs : uniquement des joueurs réels de l'effectif actuel).
    2. Évalue l'impact tactique et psychologique des absents et du contexte de cette affiche, puis retourne le résultat au format JSON structuré.
    """

    try:
        structured_response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[{"google_search": {}}],
                response_mime_type="application/json",
                response_schema=ContextAnalysisResult,
                temperature=0.2,
            ),
        )
        return ContextAnalysisResult.model_validate_json(structured_response.text)
    except Exception as e:
        print(f"[Info IA - Bascule calcul mathématique local] {e}")
        home_abs = sum(1 for i in injuries if i.get("team") == home_team)
        away_abs = sum(1 for i in injuries if i.get("team") == away_team)
        return ContextAnalysisResult(
            home_injury_impact=-min(20, home_abs * 4),
            away_injury_impact=-min(20, away_abs * 4),
            home_locker_room_score=3,
            away_locker_room_score=0,
            reported_absences=[AbsenceItem(**i) for i in injuries if "player" in i],
            key_signals_summary="Analyse statistique et impact des absences calculés automatiquement.",
        )


def compute_final_prediction(fixture_obj: Dict, fetch_injuries: bool = True, fetch_live_stats: bool = False) -> Dict:
    """
    Orchestre le calcul final en combinant probabilités mathématiques,
    analyse IA des absences et détection de Value Bet.
    """
    quant_data = fetch_match_quantitative_data(
        fixture_obj,
        fetch_injuries=fetch_injuries,
        fetch_live_stats=fetch_live_stats,
    )
    if not quant_data:
        return {"error": "Impossible de récupérer les données du match."}

    context = analyze_context_with_gemini(
        home_team=quant_data["home_team"],
        away_team=quant_data["away_team"],
        injuries=quant_data["injuries_raw"],
    )

    injury_diff = (abs(context.away_injury_impact) - abs(context.home_injury_impact)) * 0.0035
    locker_diff = (context.home_locker_room_score - context.away_locker_room_score) * 0.0025

    prob_home = round(min(0.85, max(0.10, quant_data["base_prob"]["home"] + injury_diff + locker_diff)), 3)
    prob_away = round(min(0.85, max(0.10, quant_data["base_prob"]["away"] - (injury_diff + locker_diff) * 0.85)), 3)
    prob_draw = round(max(0.05, 1.0 - prob_home - prob_away), 3)

    odds_home = quant_data["bookmaker_odds"]["home"]
    implied_prob_home = 1 / odds_home
    value_edge_home = round((prob_home - implied_prob_home) * 100, 2)

    merged_injuries = list(quant_data["injuries_raw"])
    seen_names = {x.get("player", "").lower() for x in merged_injuries}
    for abs_item in context.reported_absences:
        if abs_item.player and abs_item.player.lower() not in seen_names:
            seen_names.add(abs_item.player.lower())
            merged_injuries.append({
                "team": abs_item.team,
                "player": abs_item.player,
                "reason": abs_item.reason,
            })

    return {
        "fixture_id": quant_data["fixture_id"],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "league": quant_data["league"],
        "kickoff": quant_data["kickoff"],
        "venue": quant_data["venue"],
        "status_short": quant_data["status_short"],
        "elapsed": quant_data["elapsed"],
        "goals_home": quant_data["goals_home"],
        "goals_away": quant_data["goals_away"],
        "live_stats": quant_data["live_stats"],
        "home_team": quant_data["home_team"],
        "away_team": quant_data["away_team"],
        "match": f"{quant_data['home_team']} vs {quant_data['away_team']}",
        "bookmaker_odds": quant_data["bookmaker_odds"],
        "final_probabilities": {
            "1": f"{prob_home * 100:.1f}%",
            "N": f"{prob_draw * 100:.1f}%",
            "2": f"{prob_away * 100:.1f}%",
        },
        "recommended_pick": f"Victoire {quant_data['home_team']}" if prob_home >= prob_away else f"Victoire {quant_data['away_team']}",
        "bookmaker_odd": odds_home if prob_home >= prob_away else quant_data["bookmaker_odds"]["away"],
        "fair_ai_odd": round(1 / max(prob_home, prob_away), 2),
        "value_edge_pct": f"+{value_edge_home}%" if value_edge_home > 0 else f"{value_edge_home}%",
        "injuries_impact": context.away_injury_impact - context.home_injury_impact,
        "locker_impact": context.home_locker_room_score - context.away_locker_room_score,
        "injuries_list": merged_injuries,
        "ai_reasoning": context.key_signals_summary,
    }


def sync_prediction_to_supabase(fixture_id: int, prediction: Dict) -> bool:
    """
    Envoie automatiquement la prédiction mise à jour vers la table `predictions`
    de Supabase via son API REST officielle.
    """
    if "votre-projet.supabase.co" in SUPABASE_URL or not SUPABASE_URL:
        print("[Erreur Config] SUPABASE_URL manquant ou vide dans les Secrets GitHub.")
        return False

    if not SUPABASE_SERVICE_KEY or "VOTRE_CLE" in SUPABASE_SERVICE_KEY:
        print("[Erreur Config] SUPABASE_SERVICE_KEY manquant ou vide dans les Secrets GitHub.")
        return False

    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates",
    }
    payload = {
        "fixture_id": fixture_id,
        "match_label": prediction.get("match"),
        "payload": prediction,
        "updated_at": datetime.utcnow().isoformat(),
    }
    try:
        resp = requests.post(f"{SUPABASE_URL}/rest/v1/predictions", headers=headers, json=payload, timeout=10)
        if resp.status_code not in (200, 201):
            print(f"[Erreur HTTP Supabase {resp.status_code}] {resp.text}")
        return resp.status_code in (200, 201)
    except Exception as e:
        print(f"[Erreur Sync Supabase] {e}")
        return False


def cleanup_old_predictions_in_supabase(active_fixture_ids: List[int]) -> None:
    """
    Supprime de Supabase les matchs anciens ou terminés qui ne font plus partie
    des rencontres en cours ou à venir, afin de garder la liste légère.
    """
    if not active_fixture_ids or "votre-projet.supabase.co" in SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return
    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "Content-Type": "application/json",
    }
    try:
        ids_csv = ",".join(str(fid) for fid in active_fixture_ids)
        del_url = f"{SUPABASE_URL}/rest/v1/predictions?fixture_id=not.in.({ids_csv})"
        requests.delete(del_url, headers=headers, timeout=10)
    except Exception as e:
        print(f"[Info Nettoyage Supabase] {e}")


if __name__ == "__main__":
    active_ids = []
    live_fixture_ids = set()

    # 1. Mise à jour rapide des matchs en direct avec leurs statistiques live
    live_now = fetch_live_fixtures_snapshot()
    print(f"[{datetime.now().strftime('%H:%M')}] {len(live_now)} match(s) en direct détecté(s).")
    for idx_live, lfx in enumerate(live_now):
        lfid = lfx["fixture"]["id"]
        active_ids.append(lfid)
        live_fixture_ids.add(lfid)
        lres = compute_final_prediction(lfx, fetch_injuries=False, fetch_live_stats=(idx_live < 20))
        sync_prediction_to_supabase(fixture_id=lfid, prediction=lres)

    # 2. Analyse des matchs du jour et de demain (sans écraser les matchs déjà traités en Live)
    today_fixtures = fetch_today_real_fixtures(max_matches=40)
    pending_fixtures = [fx for fx in today_fixtures if fx["fixture"]["id"] not in live_fixture_ids]
    total = len(pending_fixtures)
    print(f"[{datetime.now().strftime('%H:%M')}] {total} match(s) à venir trouvé(s).")

    for idx, fx in enumerate(pending_fixtures):
        fid = fx["fixture"]["id"]
        if fid not in active_ids:
            active_ids.append(fid)
        result = compute_final_prediction(fx, fetch_injuries=(idx < 12))
        saved = sync_prediction_to_supabase(fixture_id=fid, prediction=result)
        print(f" [{idx + 1}/{total}] {result.get('match')} | Absents : {len(result.get('injuries_list', []))} | Sync Supabase : {saved}")

        # Pause courte (2.5s) pour respecter le quota Gemini tout en finissant en ~2 minutes
        if total > 10 and idx < total - 1:
            time.sleep(2.5)

    # 3. Nettoyage automatique uniquement si de nouveaux matchs ont bien été récupérés
    if len(active_ids) > 0:
        cleanup_old_predictions_in_supabase(active_ids)
    else:
        print("[Info] Aucun nouveau match récupéré (quota API-Football atteint ?) : conservation des matchs actuels.")
