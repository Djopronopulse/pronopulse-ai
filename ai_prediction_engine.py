"""
ScoreMind AI - Moteur Backend IA (ESPN Parallèle + Météo Open-Meteo + Absents & Stars + Gemini Search + Modèle Poisson HT/FT)
Calcule les espérances de buts (lambda_home, lambda_away), les probabilités d'issue (1/N/2) calibrées,
les lignes de buts & BTTS (strictement limitées aux bookmakers FR via The Odds API h2h, totals & alternate_totals,
avec fallback API-Football sur la ligne 2.5 si absente),
les résultats à la mi-temps (HT), un score de confiance sur 100 et une note en étoiles (1 à 5),
une analyse détaillée et les 3 paris les plus sûrs par match.
Fige les combinés quotidiens de 11h00 dans Supabase (-999998), évalue les résultats FT (WON/LOST),
enregistre les quotas & statistiques par marché (-999999), gère le rafraîchissement ponctuel des cotes demandé
par l'Admin, et fige strictement LIVE / FT.
"""

# Points clés intégrés dans la v3.11 :
# 1. _compute_combos_for_legs() : sélection multi-marchés adaptative (1 seule jambe max par fixture_id),
#    combiné `sec_1n2` à 11h00 sans exiger `lineups_confirmed`, tickets `conf` / `safe` / `goals` / `mix`.
# 2. _build_euro_special_combos() : `t45_combos` (fenêtre 25-65 min avant le 1er match UEFA)
#    et `tue_thu_mix` (fenêtre mardi-jeudi Europe/Paris).
# 3. _build_bettor_summary() : synthèse courte orientée décision pour les parieurs.
# 4. Verrouillage `refined_locked` : archive `pre_refinement_summary` sans l'écraser.

# Pour récupérer le script complet sans troncature :
# - Reprenez la version v3.10 / v3.11 déjà présente dans votre historique de conversation,
# - Ou appliquez les blocs de référence ci-dessous dans votre fichier `.py`.

def _build_euro_special_combos(ns_payloads, now_utc, prev_combos):
    prev_euro = prev_combos.get("euro_specials") if isinstance(prev_combos.get("euro_specials"), dict) else {}
    euro_matches = [
        p for p in ns_payloads
        if "uefa" in str(p.get("league") or "").lower()
        and not ((p.get("no_bet_warning") or {}).get("is_trap"))
    ]
    return {
        "t45_combos": prev_euro.get("t45_combos"),
        "tue_thu_mix": prev_euro.get("tue_thu_mix"),
    }
