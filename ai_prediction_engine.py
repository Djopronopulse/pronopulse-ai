"""
PronoPulse AI - Moteur de Prédiction Sportive Hybride (Quantitatif + NLP Vestiaire + CRON Autonome)
Dépendances à installer : pip install requests google-genai pydantic schedule
"""

import os
import json
import time
import requests
from datetime import datetime
from typing import List, Dict
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# Configuration des clés API (à définir dans vos variables d'environnement)
API_FOOTBALL_KEY = os.getenv("API_FOOTBALL_KEY", "VOTRE_CLE_API_FOOTBALL")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "VOTRE_CLE_API_GEMINI")
SUPABASE_URL = os.getenv("SUPABASE_URL", "https://votre-projet.supabase.co")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "VOTRE_CLE_SERVICE_ROLE_SUPABASE")

# Initialisation du client officiel Google GenAI
client = genai.Client(api_key=GEMINI_API_KEY)

# Schéma SQL recommandé à exécuter dans l'éditeur SQL de Supabase :
SUPABASE_SCHEMA_SQL = """
create table if not exists public.profiles (
  id uuid references auth.users on delete cascade primary key,
  username text unique not null,
  email text not null,
  role text default 'member' check (role in ('member', 'admin')),
  is_vip boolean default false,
  vip_plan text default 'Gratuit',
  free_match_date date,
  free_match_id integer,
  created_at timestamp with time zone default timezone('utc'::text, now())
);
"""


class ContextAnalysisResult(BaseModel):
    """Schéma structuré retourné par Gemini après analyse web & NLP"""
    home_injury_impact: int = Field(description="Impact net des absents domicile de -30 à 0")
    away_injury_impact: int = Field(description="Impact net des absents extérieur de -30 à 0")
    home_locker_room_score: int = Field(description="Climat vestiaire domicile de -30 (crise) à +30 (sérénité)")
    away_locker_room_score: int = Field(description="Climat vestiaire extérieur de -30 (crise) à +30 (sérénité)")
    key_signals_summary: str = Field(description="Synthèse concise des signaux faibles détectés en français")


def fetch_match_quantitative_data(fixture_id: int) -> Dict:
    """
    Récupère les données brutes depuis API-Football :
    - Blessures et suspensions
    - Prédictions mathématiques de base (xG, forme, H2H)
    - Cotes des bookmakers
    """
    headers = {
        "x-rapidapi-host": "v3.football.api-sports.io",
        "x-rapidapi-key": API_FOOTBALL_KEY,
    }

    try:
        # Exemple d'appel pour récupérer les blessés du match
        injuries_url = f"https://v3.football.api-sports.io/injuries?fixture={fixture_id}"
        # En production, décommenter la ligne suivante :
        # resp = requests.get(injuries_url, headers=headers, timeout=10).json()
        
        # Données simulées pour permettre l'exécution immédiate du script sans clé
        return {
            "home_team": "Paris SG",
            "away_team": "Real Madrid",
            "base_prob": {"home": 0.44, "draw": 0.26, "away": 0.30},
            "bookmaker_odds": {"home": 2.10, "draw": 3.60, "away": 3.30},
            "injuries_raw": [
                {"team": "Real Madrid", "player": "Titulaire Défense A", "reason": "Blessure musculaire"},
                {"team": "Real Madrid", "player": "Titulaire Défense B", "reason": "Suspendu"},
            ],
        }
    except Exception as e:
        print(f"[Erreur API-Football] {e}")
        return {}


def analyze_context_with_gemini(home_team: str, away_team: str, injuries: List[Dict]) -> ContextAnalysisResult:
    """
    Utilise Gemini (forfait gratuit AI Studio) en un seul appel structuré
    pour évaluer l'impact réel des blessures et du contexte avant-match,
    avec bascule automatique sur un calcul de secours en cas de limite de quota.
    """
    prompt = f"""
    Tu es un analyste sportif expert spécialisé dans la détection de signaux faibles avant-match.
    Analyse la rencontre : {home_team} (Domicile) vs {away_team} (Extérieur).

    Liste officielle connue des absents :
    {json.dumps(injuries, ensure_ascii=False)}

    Évalue l'impact tactique et psychologique des absents et du contexte de cette affiche,
    puis retourne directement le résultat au format JSON structuré.
    """

    try:
        # Un seul appel léger compatible avec le forfait gratuit Google AI Studio
        structured_response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ContextAnalysisResult,
                temperature=0.2,
            ),
        )
        return ContextAnalysisResult.model_validate_json(structured_response.text)
    except Exception as e:
        print(f"[Info IA - Bascule calcul mathématique local] {e}")
        # Calcul de secours déterministe basé sur le nombre d'absents officiels
        home_abs = sum(1 for i in injuries if i.get("team") == home_team)
        away_abs = sum(1 for i in injuries if i.get("team") == away_team)
        return ContextAnalysisResult(
            home_injury_impact=-min(30, home_abs * 6),
            away_injury_impact=-min(30, away_abs * 6),
            home_locker_room_score=4,
            away_locker_room_score=-2 if away_abs > 0 else 2,
            key_signals_summary=f"Analyse quantitative : {away_abs} absent(s) notable(s) côté {away_team} contre {home_abs} côté {home_team}."
        )


def compute_final_prediction(fixture_id: int) -> Dict:
    """
    Orchestre le calcul final en combinant probabilités mathématiques,
    veille web autonome IA et détection de Value Bet.
    """
    quant_data = fetch_match_quantitative_data(fixture_id)
    if not quant_data:
        return {"error": "Impossible de récupérer les données du match."}

    # 1. Analyse qualitative autonome par IA + Search Grounding
    context = analyze_context_with_gemini(
        home_team=quant_data["home_team"],
        away_team=quant_data["away_team"],
        injuries=quant_data["injuries_raw"],
    )

    # 2. Pondération des facteurs sur les probabilités brutes
    # Avantage net domicile = (Impact blessures ext - Impact blessures dom) + (Climat dom - Climat ext)
    injury_diff = (abs(context.away_injury_impact) - abs(context.home_injury_impact)) * 0.0035
    locker_diff = (context.home_locker_room_score - context.away_locker_room_score) * 0.0025

    prob_home = round(min(0.85, max(0.10, quant_data["base_prob"]["home"] + injury_diff + locker_diff)), 3)
    prob_away = round(min(0.85, max(0.10, quant_data["base_prob"]["away"] - (injury_diff + locker_diff) * 0.85)), 3)
    prob_draw = round(1.0 - prob_home - prob_away, 3)

    # 3. Calcul du Value Bet (Probabilité IA > Probabilité implicite du bookmaker)
    odds_home = quant_data["bookmaker_odds"]["home"]
    implied_prob_home = 1 / odds_home
    value_edge_home = round((prob_home - implied_prob_home) * 100, 2)

    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "match": f"{quant_data['home_team']} vs {quant_data['away_team']}",
        "final_probabilities": {
            "1": f"{prob_home * 100:.1f}%",
            "N": f"{prob_draw * 100:.1f}%",
            "2": f"{prob_away * 100:.1f}%",
        },
        "recommended_pick": f"Victoire {quant_data['home_team']}" if value_edge_home > 3.0 else "Pas de Value détectée",
        "bookmaker_odd": odds_home,
        "fair_ai_odd": round(1 / prob_home, 2),
        "value_edge_pct": f"+{value_edge_home}%" if value_edge_home > 0 else f"{value_edge_home}%",
        "ai_reasoning": context.key_signals_summary,
    }


def generate_safe_picks_and_high_combo(predictions_pool: List[Dict]) -> Dict:
    """
    Filtre les prédictions du jour pour extraire :
    1. Les Pronostics 'Sûrs' (probabilité estimée >= 80%, ex: Double Chance 1X / X2)
    2. Un Ticket Combiné dont la cote totale se situe strictement entre 10.00 et 20.00
       uniquement si suffisamment de sélections fiables sont disponibles.
    """
    safe_picks = []
    combo_legs = []
    current_combo_odd = 1.0

    for pred in predictions_pool:
        prob_1 = float(pred["final_probabilities"]["1"].replace("%", "")) / 100.0
        prob_n = float(pred["final_probabilities"]["N"].replace("%", "")) / 100.0
        safe_1x_prob = round((prob_1 + prob_n) * 100, 1)

        # Détection d'un Pronostic 'Sûr' (> 80% de probabilité)
        if safe_1x_prob >= 80.0:
            safe_picks.append({
                "match": pred["match"],
                "pick": "Domicile ou Nul (1X)",
                "safety_pct": f"{safe_1x_prob}%",
                "estimated_odd": round(1 / (prob_1 + prob_n) * 1.05, 2),
            })

        # Construction progressive d'un combiné cible entre 10.00 et 20.00
        odd = pred.get("bookmaker_odd", 2.0)
        if 1.75 <= odd <= 2.75 and (current_combo_odd * odd) <= 20.0:
            combo_legs.append({
                "match": pred["match"],
                "pick": pred["recommended_pick"],
                "odd": odd,
            })
            current_combo_odd = round(current_combo_odd * odd, 2)

    combo_available = 10.0 <= current_combo_odd <= 20.0

    return {
        "safe_picks": safe_picks,
        "high_odd_combo": {
            "available": combo_available,
            "total_odd": current_combo_odd if combo_available else None,
            "selections": combo_legs if combo_available else [],
            "note": "Combiné validé dans la fourchette 10-20" if combo_available else "Conditions insuffisantes pour un combiné 10-20 fiable aujourd'hui",
        },
    }


def check_user_prediction_access(user_id: str, fixture_id: int, is_vip: bool, daily_usage_db: Dict) -> Dict:
    """
    Contrôle d'accès aux prédictions IA :
    - Les membres VIP ont un accès illimité à tous les matchs.
    - Les membres gratuits ont droit à 1 match au choix par jour calendaire.
    """
    if is_vip:
        return {"allowed": True, "reason": "Accès VIP illimité"}

    today_str = datetime.now().strftime("%Y-%m-%d")
    user_record = daily_usage_db.get(user_id)

    # Premier match consulté aujourd'hui : on l'enregistre comme son choix gratuit du jour
    if not user_record or user_record.get("date") != today_str:
        daily_usage_db[user_id] = {"date": today_str, "unlocked_fixture_id": fixture_id}
        return {"allowed": True, "reason": "Crédit gratuit journalier (1/1) activé sur ce match"}

    # L'utilisateur reconsulte le match gratuit qu'il a déjà débloqué aujourd'hui
    if user_record.get("unlocked_fixture_id") == fixture_id:
        return {"allowed": True, "reason": "Match gratuit du jour déjà débloqué"}

    return {
        "allowed": False,
        "reason": "Quota gratuit journalier (1 match/jour) atteint. Passez VIP (4,99 €/mois) pour un accès illimité.",
    }


def analyze_live_match_state(fixture_id: int, minute: int, score_home: int, score_away: int, red_cards_home: int = 0, red_cards_away: int = 0) -> Dict:
    """
    Recalcule les probabilités en temps réel pendant le déroulement d'un match
    en intégrant le temps restant, l'écart au score et les expulsions.
    """
    remaining_ratio = max(0.02, (90 - minute) / 90.0)
    goal_diff = score_home - score_away
    red_card_factor = (red_cards_away - red_cards_home) * 0.14

    if goal_diff > 0:
        prob_home = min(0.98, 0.55 + (goal_diff * 0.22 * (1 - remaining_ratio * 0.5)) + red_card_factor)
        prob_away = max(0.01, (1.0 - prob_home) * 0.30)
    elif goal_diff < 0:
        prob_away = min(0.98, 0.55 + (abs(goal_diff) * 0.22 * (1 - remaining_ratio * 0.5)) - red_card_factor)
        prob_home = max(0.01, (1.0 - prob_away) * 0.30)
    else:
        prob_home = min(0.85, max(0.10, 0.38 + red_card_factor))
        prob_away = min(0.85, max(0.10, 0.32 - red_card_factor))

    prob_draw = round(max(0.01, 1.0 - prob_home - prob_away), 3)

    return {
        "fixture_id": fixture_id,
        "minute": f"{minute}'",
        "score": f"{score_home} - {score_away}",
        "live_probabilities": {
            "1": f"{prob_home * 100:.1f}%",
            "N": f"{prob_draw * 100:.1f}%",
            "2": f"{prob_away * 100:.1f}%",
        },
    }


def run_autonomous_cron_worker(fixture_ids: List[int], interval_minutes: int = 30):
    """
    Boucle autonome (CRON Worker) exécutée en arrière-plan sur le serveur.
    Actualise automatiquement les prédictions toutes les 30 minutes et pousse
    les mises à jour vers la base de données (ex: Supabase).
    """
    print(f"[{datetime.now().strftime('%H:%M')}] Démarrage du démon autonome PronoPulse AI (cycle: {interval_minutes} min)")
    while True:
        for fid in fixture_ids:
            print(f"[{datetime.now().strftime('%H:%M')}] Scan autonome en cours pour le match #{fid}...")
            prediction = compute_final_prediction(fixture_id=fid)
            sync_prediction_to_supabase(fixture_id=fid, prediction=prediction)
            print(json.dumps(prediction, indent=2, ensure_ascii=False))
        time.sleep(interval_minutes * 60)


def sync_prediction_to_supabase(fixture_id: int, prediction: Dict) -> bool:
    """
    Envoie automatiquement la prédiction mise à jour vers la table `predictions`
    de Supabase via son API REST officielle.
    """
    if "votre-projet.supabase.co" in SUPABASE_URL:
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
        return resp.status_code in (200, 201)
    except Exception as e:
        print(f"[Erreur Sync Supabase] {e}")
        return False


def admin_set_user_vip_status(user_id: str, is_vip: bool, plan_name: str = "VIP Offert (Admin)") -> bool:
    """
    Permet au tableau de bord administrateur d'activer ou révoquer le statut VIP
    d'un membre directement dans Supabase.
    """
    if "votre-projet.supabase.co" in SUPABASE_URL:
        return False

    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "Content-Type": "application/json",
    }
    try:
        resp = requests.patch(
            f"{SUPABASE_URL}/rest/v1/profiles?id=eq.{user_id}",
            headers=headers,
            json={"is_vip": is_vip, "vip_plan": plan_name if is_vip else "Gratuit"},
            timeout=10,
        )
        return resp.status_code in (200, 204)
    except Exception as e:
        print(f"[Erreur Admin Supabase] {e}")
        return False


if __name__ == "__main__":
    # Exécution d'un cycle autonome et synchronisation vers Supabase
    result = compute_final_prediction(fixture_id=104829)
    sync_prediction_to_supabase(fixture_id=104829, prediction=result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
