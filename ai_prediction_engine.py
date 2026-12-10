elif (h_full and (h_full in oc_raw or oc_raw in h_full)) or (len(h_n) >= 3 and (oc_norm in h_n or h_n in oc_norm)):
                                        h_list.append(float(price))
                                    elif (a_full and (a_full in oc_raw or oc_raw in a_full)) or (len(a_n) >= 3 and (oc_norm in a_n or a_n in oc_norm)):
                                        a_list.append(float(price))
                            elif m_key == "totals":
                                for oc in mkt.get("outcomes") or []:
                                    pt = oc.get("point")
                                    price = oc.get("price")
                                    if pt is None or not isinstance(price, (int, float)) or price <= 1.01:
                                        continue
                                    pt_key = f"{float(pt):.1f}"
                                    if pt_key not in ALLOWED_GOAL_LINES:
                                        continue
                                    side = (oc.get("name") or "").strip().lower()
                                    slot = totals_buckets.setdefault(pt_key, {"over": [], "under": []})
                                    if side == "over":
                                        slot["over"].append(float(price))
                                    elif side == "under":
                                        slot["under"].append(float(price))

                    totals_real: Dict[str, Dict[str, float]] = {}
                    for pt_key, sides in totals_buckets.items():
                        entry_t: Dict[str, float] = {}
                        if sides["over"]:
                            entry_t["over"] = round(sum(sides["over"]) / len(sides["over"]), 2)
                        if sides["under"]:
                            entry_t["under"] = round(sum(sides["under"]) / len(sides["under"]), 2)
                        if entry_t:
                            totals_real[pt_key] = entry_t

                    ev_odd_id = str(ev_o.get("id") or "")
                    is_soon = True
                    try:
                        ko_dt = datetime.fromisoformat(str(m.get("kickoff") or "").replace("Z", "+00:00"))
                        is_soon = (ko_dt - datetime.now(timezone.utc)).total_seconds() <= 24 * 3600
                    except Exception:
                        pass

                    btts_real: Dict[str, float] = {}
                    if ev_odd_id and is_soon and alt_calls_used < max_alt_calls_per_run:
                        alt_calls_used += 1
                        alt_lines, btts_real = _fetch_fr_event_markets(sp_key, ev_odd_id)
                        for pt_k, slot_v in alt_lines.items():
                            totals_real[pt_k] = slot_v

                    totals_real = _maybe_apply_apifootball_fallback(m, totals_real)

                    if h_list and a_list:
                        avg_h = sum(h_list) / len(h_list)
                        avg_d = (sum(d_list) / len(d_list)) if d_list else 3.50
                        avg_a = sum(a_list) / len(a_list)
                        # Dispersion des cotes entre bookmakers FR (indice de désaccord du marché)
                        spread_h = (max(h_list) - min(h_list)) / avg_h if len(h_list) >= 2 and avg_h > 0 else 0.0
                        spread_a = (max(a_list) - min(a_list)) / avg_a if len(a_list) >= 2 and avg_a > 0 else 0.0
                        dispersion_pct = round(max(spread_h, spread_a) * 100.0, 1)

                        odds_obj = {
                            "home": round(avg_h, 2),
                            "draw": round(avg_d, 2),
                            "away": round(avg_a, 2),
                        }
                        m["bookmaker_odds_real"] = odds_obj
                        if sharp_odds_obj:
                            m["sharp_odds_real"] = sharp_odds_obj
                        m["bookmaker_dispersion_pct"] = dispersion_pct
                        m["bookmaker_count"] = len(selected_bms)
                        m["bookmaker_totals_real"] = totals_real
                        if btts_real:
                            m["bookmaker_btts_real"] = btts_real
                        if totals_real:
                            totals_applied += 1
                        m["odds_cache"] = {
                            "cached_at": datetime.now(timezone.utc).isoformat(),
                            "source_region": "fr_alt",
                            **odds_obj,
                            "sharp_odds": sharp_odds_obj,
                            "dispersion_pct": dispersion_pct,
                            "bookmaker_count": len(selected_bms),
                            "totals": totals_real,
                            "btts": btts_real,
                        }
                        real_odds_applied += 1
                    break

    for m in prematch_matches:
        if m.get("odds_cache"):
            continue
        cur_totals = dict(m.get("bookmaker_totals_real") or {})
        updated_totals = _maybe_apply_apifootball_fallback(m, cur_totals)
        if updated_totals != cur_totals:
            m["bookmaker_totals_real"] = updated_totals
            if not m.get("bookmaker_odds_real"):
                m["bookmaker_odds_real"] = {"home": 2.10, "draw": 3.40, "away": 3.30}
            m["odds_cache"] = {
                "cached_at": datetime.now(timezone.utc).isoformat(),
                "source_region": "fr_alt",
                **m["bookmaker_odds_real"],
                "totals": updated_totals,
            }
            totals_applied += 1

    print(
        f"[Odds API Résumé] {real_odds_applied} match(s) avec cotes FR (totals: {totals_applied} | cache hits: {API_USAGE_STATS['odds_cache_hits']}) | "
        f"Requêtes utilisées ce run: {API_USAGE_STATS['odds_api_calls']} | Restantes: {API_USAGE_STATS['odds_requests_remaining']} | "
        f"API-Football fallback: {API_FOOTBALL_QUOTA['used_this_run']} req (+{API_FOOTBALL_QUOTA['matches_enriched']} matchs 2.5)",
        flush=True,
    )
    return ordered


def _poisson_pmf(k: int, lam: float) -> float:
    lam_safe = max(0.01, float(lam))
    return math.exp(-lam_safe) * (lam_safe ** k) / math.factorial(k)


def _dixon_coles_tau(i: int, j: int, lam_h: float, lam_a: float, rho: float = -0.10) -> float:
    """Facteur de correction Dixon-Coles pour les scores faibles (0-0, 1-0, 0-1, 1-1)."""
    if i == 0 and j == 0:
        return max(0.05, 1.0 - lam_h * lam_a * rho)
    if i == 0 and j == 1:
        return max(0.05, 1.0 + lam_h * rho)
    if i == 1 and j == 0:
        return max(0.05, 1.0 + lam_a * rho)
    if i == 1 and j == 1:
        return max(0.05, 1.0 - rho)
    return 1.0


def _devig_power(odds_list: List[float]) -> List[float]:
    """
    Dé-margination méthode Power (corrige le favorite-longshot bias).
    Résout sum((1 / o_i)^k) = 1 par dichotomie pour obtenir les probabilités réelles.
    """
    raw_inv = [1.0 / max(1.01, float(o)) for o in odds_list]
    s_raw = sum(raw_inv)
    if s_raw <= 1.0:
        return [p / s_raw for p in raw_inv]

    lo, hi = 1.0, 3.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        val = sum(p ** mid for p in raw_inv)
        if val > 1.0:
            lo = mid
        else:
            hi = mid
    k_opt = 0.5 * (lo + hi)
    probs = [p ** k_opt for p in raw_inv]
    s_p = sum(probs)
    return [p / s_p for p in probs]


def _bivariate_poisson_matrix(
    lam_h: float,
    lam_a: float,
    lam_shared: float = 0.08,
    rho: float = -0.10,
    max_g: int = 10,
) -> List[List[float]]:
    """
    Calcule la matrice jointe de scores (i, j) par modèle Poisson bivarié
    (composante commune lam_shared capturant l'ouverture du jeu) combiné
    au raffinement Dixon-Coles sur les petits scores.
    """
    l3 = max(0.0, min(0.22, float(lam_shared), 0.35 * lam_h, 0.35 * lam_a))
    l1 = max(0.05, lam_h - l3)
    l2 = max(0.05, lam_a - l3)

    pmf1 = [_poisson_pmf(k, l1) for k in range(max_g + 1)]
    pmf2 = [_poisson_pmf(k, l2) for k in range(max_g + 1)]
    pmf3 = [_poisson_pmf(k, l3) for k in range(max_g + 1)] if l3 > 0 else [1.0] + [0.0] * max_g

    mat = [[0.0] * (max_g + 1) for _ in range(max_g + 1)]
    total = 0.0
    for i in range(max_g + 1):
        for j in range(max_g + 1):
            p_ij = 0.0
            lim_k = min(i, j)
            for k in range(lim_k + 1):
                p_ij += pmf1[i - k] * pmf2[j - k] * pmf3[k]
            p_ij *= _dixon_coles_tau(i, j, lam_h, lam_a, rho=rho)
            mat[i][j] = p_ij
            total += p_ij

    if total > 0:
        inv_tot = 1.0 / total
        for i in range(max_g + 1):
            for j in range(max_g + 1):
                mat[i][j] *= inv_tot
    return mat


def _compute_team_elo_ratings(existing_predictions: Dict[int, Dict]) -> Dict[str, Dict[str, float]]:
    """
    Calcule un classement Elo dynamique (base 1500) + indices attaque/défense relatifs
    à partir de l'historique chronologique des matchs FT dans Supabase (force du calendrier).
    """
    ft_rows = []
    for fid, pl in (existing_predictions or {}).items():
        if fid in (QUOTA_STATUS_FIXTURE_ID, DAILY_COMBOS_FIXTURE_ID) or not isinstance(pl, dict):
            continue
        if pl.get("status_short") != "FT":
            continue
        h_n = _norm_team(pl.get("home_team") or "")
        a_n = _norm_team(pl.get("away_team") or "")
        if not h_n or not a_n:
            continue
        ft_rows.append((str(pl.get("kickoff") or ""), h_n, a_n, int(pl.get("goals_home") or 0), int(pl.get("goals_away") or 0)))

    ft_rows.sort(key=lambda x: x[0])
    ratings: Dict[str, Dict[str, float]] = {}

    for _, h_n, a_n, gh, ga in ft_rows:
        rh = ratings.setdefault(h_n, {"elo": 1500.0, "att": 1.0, "def": 1.0, "matches": 0})
        ra = ratings.setdefault(a_n, {"elo": 1500.0, "att": 1.0, "def": 1.0, "matches": 0})

        exp_h = 1.0 / (1.0 + 10.0 ** ((ra["elo"] - (rh["elo"] + 55.0)) / 400.0))
        score_h = 1.0 if gh > ga else (0.5 if gh == ga else 0.0)
        goal_diff = abs(gh - ga)
        k_val = 22.0 * (1.0 + 0.25 * min(3, max(0, goal_diff - 1)))

        rh["elo"] = round(rh["elo"] + k_val * (score_h - exp_h), 1)
        ra["elo"] = round(ra["elo"] + k_val * ((1.0 - score_h) - (1.0 - exp_h)), 1)

        # Mise à jour douce de l'indice attaque/défense pondéré par la force adverse
        opp_a_strength = max(0.75, min(1.30, ra["elo"] / 1500.0))
        opp_h_strength = max(0.75, min(1.30, rh["elo"] / 1500.0))
        rh["att"] = round(0.85 * rh["att"] + 0.15 * max(0.5, min(1.8, (gh / 1.35) * opp_a_strength)), 3)
        rh["def"] = round(0.85 * rh["def"] + 0.15 * max(0.5, min(1.8, (ga / 1.15) / opp_a_strength)), 3)
        ra["att"] = round(0.85 * ra["att"] + 0.15 * max(0.5, min(1.8, (ga / 1.15) * opp_h_strength)), 3)
        ra["def"] = round(0.85 * ra["def"] + 0.15 * max(0.5, min(1.8, (gh / 1.35) / opp_h_strength)), 3)
        rh["matches"] += 1
        ra["matches"] += 1

    return ratings


def _compute_adaptive_market_biases(existing_predictions: Dict[int, Dict]) -> Dict[str, float]:
    """
    Auto-optimise MARKET_BIAS_OVERRIDES à partir des performances réelles FT en base Supabase
    dès qu'un marché dépasse 12 pronostics clôturés (borné dans [-6.0, +6.0]).
    """
    biases = dict(MARKET_BIAS_OVERRIDES)
    ft_payloads = [
        pl for fid, pl in (existing_predictions or {}).items()
        if fid not in (QUOTA_STATUS_FIXTURE_ID, DAILY_COMBOS_FIXTURE_ID) and isinstance(pl, dict) and pl.get("status_short") == "FT"
    ]
    perf = _compute_market_performance_summary(ft_payloads)
    mkt_map = {
        "Issue du match (1N2)": "Issue du match (1N2)",
        "Double Chance": "Double Chance",
        "Nombre de buts (FT)": "Nombre de buts (FT)",
        "BTTS": "Les 2 équipes marquent (BTTS)",
        "Mi-Temps (HT)": "Résultat Mi-Temps (HT)",
    }
    for p_key, b_key in mkt_map.items():
        st = perf.get(p_key)
        if not st:
            continue
        n_tot = int(st.get("won", 0)) + int(st.get("lost", 0))
        if n_tot < 12:
            continue
        roi = float(st.get("profit_units", 0.0)) / n_tot
        win_rate = float(st.get("won", 0)) / n_tot
        adj = max(-2.5, min(2.5, roi * 12.0 + (win_rate - 0.58) * 5.0))
        biases[b_key] = round(max(-6.0, min(6.0, biases.get(b_key, 0.0) + adj)), 2)
    return biases


def _compute_absent_penalty(
    absents: List[str],
    scorers: List[Dict],
    lineup: List[str],
    goalkeepers: Optional[List[str]] = None,
    defenders: Optional[List[str]] = None,
) -> Tuple[float, float, List[str], List[str]]:
    """
    Calcule l'impact offensif (malus attaque de l'équipe) ET défensif (hausse xG adverse
    en cas d'absence du gardien n°1 ou de défenseurs clés), en distinguant forfaits confirmés
    et simples incertitudes.
    Retourne (off_mult, def_leak_mult, flagged_stars, flagged_defenders).
    """
    if not absents:
        return 1.0, 1.0, [], []

    star_norms = {_norm_player(s.get("player")) for s in (scorers or []) if s.get("player")}
    star_norms.discard("")
    top_star_norms = {_norm_player((scorers[0] or {}).get("player"))} if scorers else set()
    top_star_norms.discard("")
    starter_norms = {_norm_player(p) for p in (lineup or []) if p}
    starter_norms.discard("")
    gk_norms = {_norm_player(p) for p in (goalkeepers or []) if p}
    gk_norms.discard("")
    def_norms = {_norm_player(p) for p in (defenders or []) if p}
    def_norms.discard("")

    star_keywords = (
        "haaland", "mbappe", "mbappé", "salah", "bellingham", "vinicius", "vinícius",
        "lewandowski", "kane", "saka", "palmer", "yamal", "foden", "odegaard", "ødegård",
        "dembele", "dembélé", "barcola", "martinez", "lautaro", "osimhen", "gyokeres",
        "gyökeres", "wirtz", "musiala", "isak", "rodri", "valverde", "griezmann",
    )
    gk_keywords = ("gardien", "goalkeeper", "keeper", "courtois", "alisson", "donnarumma", "maignan", "neuer", "ederson", "oblak", "terstegen", "chevalier")
    def_keywords = ("défenseur", "defenseur", "defender", "saliba", "vandijk", "rudiger", "rüdiger", "marquinhos", "hakimi", "bastoni", "araujo", "gabriel", "dias")

    doubt_keywords = ("incertain", "doubt", "questionable", "reprise", "ménagé", "rotation")
    confirmed_keywords = ("blessé", "forfait", "suspendu", "carton rouge", "out", "injured", "suspended", "absent")

    total_off_drop = 0.0
    total_def_leak = 0.0
    flagged_stars: List[str] = []
    flagged_defenders: List[str] = []

    for raw_abs in absents[:8]:
        txt = str(raw_abs or "").strip()
        if not txt:
            continue
        low_txt = txt.lower()
        p_norm = _norm_player(txt)
        is_top_star = bool(p_norm and (p_norm in top_star_norms or any(sk in p_norm for sk in star_keywords)))
        is_key_scorer = bool(p_norm and p_norm in star_norms)
        is_gk = bool((p_norm and p_norm in gk_norms) or any(gk in low_txt or gk in p_norm for gk in gk_keywords))
        is_def = bool((p_norm and p_norm in def_norms) or any(dk in low_txt or dk in p_norm for dk in def_keywords))
        is_starter = bool(p_norm and p_norm in starter_norms)

        is_doubt_only = any(dk in low_txt for dk in doubt_keywords) and not any(ck in low_txt for ck in confirmed_keywords)
        certainty_weight = 0.45 if is_doubt_only else 1.0

        if is_top_star:
            total_off_drop += 0.13 * certainty_weight
            if not is_doubt_only:
                flagged_stars.append(f"{txt} [Star/Buteur clé]")
        elif is_key_scorer:
            total_off_drop += 0.08 * certainty_weight
            if not is_doubt_only:
                flagged_stars.append(f"{txt} [Attaquant/Buteur]")
        elif is_gk:
            total_def_leak += 0.10 * certainty_weight
            if not is_doubt_only:
                flagged_defenders.append(f"{txt} [Gardien]")
        elif is_def:
            total_def_leak += 0.055 * certainty_weight
            if not is_doubt_only:
                flagged_defenders.append(f"{txt} [Défenseur clé]")
        elif is_starter:
            total_off_drop += 0.035 * certainty_weight
            total_def_leak += 0.02 * certainty_weight
        else:
            total_off_drop += 0.015 * certainty_weight

    capped_off_drop = min(0.30, total_off_drop)
    capped_def_leak = min(0.20, total_def_leak)
    return round(1.0 - capped_off_drop, 4), round(1.0 + capped_def_leak, 4), flagged_stars, flagged_defenders


def _compute_motivation_multiplier(standing: Dict, is_cup: bool) -> Tuple[float, str]:
    """Estime le niveau d'enjeu (course au titre, Europe, maintien ou ventre mou en fin de saison)."""
    if is_cup:
        return 1.0, ""
    rank = int(standing.get("rank") or 0)
    total = int(standing.get("total_teams") or 0)
    gp = int(standing.get("games_played") or 0)
    if rank <= 0 or total < 10 or gp < 20:
        return 1.0, ""
    if rank <= 2:
        return 1.03, "Course au titre"
    if rank >= total - 3:
        return 1.035, "Lutte pour le maintien"
    if rank <= 5:
        return 1.015, "Course à l'Europe"
    if gp >= 26 and 7 <= rank <= total - 6:
        return 0.97, "Ventre mou (enjeu limité)"
    return 1.0, ""


def _compute_brier_calibration(existing_predictions: Dict[int, Dict]) -> Dict:
    """
    Calcule le Brier Score multi-classes (1N2) sur l'historique FT de Supabase
    et ajuste automatiquement le poids Modèle / Marché dans une plage sécurisée [0.30, 0.45].
    """
    brier_sum = 0.0
    sample_count = 0
    for fid, pl in (existing_predictions or {}).items():
        if fid in (QUOTA_STATUS_FIXTURE_ID, DAILY_COMBOS_FIXTURE_ID) or not isinstance(pl, dict):
            continue
        if pl.get("status_short") != "FT":
            continue
        fp = pl.get("final_probabilities")
        if not isinstance(fp, dict):
            continue
        try:
            p1 = float(str(fp.get("1") or "0").replace("%", "")) / 100.0
            pn = float(str(fp.get("N") or "0").replace("%", "")) / 100.0
            p2 = float(str(fp.get("2") or "0").replace("%", "")) / 100.0
            if (p1 + pn + p2) < 0.5:
                continue
            gh = int(pl.get("goals_home") or 0)
            ga = int(pl.get("goals_away") or 0)
            y1 = 1.0 if gh > ga else 0.0
            yn = 1.0 if gh == ga else 0.0
            y2 = 1.0 if ga > gh else 0.0
            brier_sum += (p1 - y1) ** 2 + (pn - yn) ** 2 + (p2 - y2) ** 2
            sample_count += 1
        except Exception:
            continue

    if sample_count < 10:
        return {"brier_score": None, "sample_size": sample_count, "active_model_weight": 0.38}

    brier_avg = round(brier_sum / sample_count, 4)
    if brier_avg <= 0.55:
        weight = 0.43
    elif brier_avg <= 0.60:
        weight = 0.38
    elif brier_avg <= 0.65:
        weight = 0.34
    else:
        weight = 0.30
    return {"brier_score": brier_avg, "sample_size": sample_count, "active_model_weight": weight}


def _calibrate_totals_scale_from_market(lam_h: float, lam_a: float, real_totals: Dict[str, Dict[str, float]], max_g: int = 12) -> float:
    """
    Ajuste le facteur d'échelle des buts (lam_h + lam_a) par dichotomie afin que
    la probabilité Poisson du seuil fourni par le bookmaker corresponde à sa cote réelle.
    """
    if not real_totals:
        return 1.0

    chosen_pt: Optional[float] = None
    chosen_ov_odd: Optional[float] = None
    for pref_key in ("2.5", "3.5", "1.5", "4.5", "3.0", "5.5"):
        slot = real_totals.get(pref_key) or {}
        if slot.get("over"):
            chosen_pt = float(pref_key)
            chosen_ov_odd = float(slot["over"])
            break
    if chosen_pt is None:
        for k_str in sorted(real_totals.keys(), key=lambda x: float(x)):
            slot = real_totals.get(k_str) or {}
            if isinstance(slot, dict) and slot.get("over"):
                try:
                    chosen_pt = float(k_str)
                    chosen_ov_odd = float(slot["over"])
                    break
                except Exception:
                    continue

    if chosen_pt is None or not chosen_ov_odd or chosen_ov_odd <= 1.01:
        return 1.0

    target_prob = max(0.05, min(0.96, 0.945 / chosen_ov_odd))

    def _prob_over_threshold(scale: float) -> float:
        lh = max(0.05, lam_h * scale)
        la = max(0.05, lam_a * scale)
        ph = [_poisson_pmf(i, lh) for i in range(max_g + 1)]
        pa = [_poisson_pmf(j, la) for j in range(max_g + 1)]
        p_strict_gt = 0.0
        p_eq = 0.0
        is_half = abs((chosen_pt * 2) % 2 - 1) < 1e-6
        int_pt = int(round(chosen_pt))
        for i in range(max_g + 1):
            for j in range(max_g + 1):
                g = i + j
                pr = ph[i] * pa[j]
                if g > chosen_pt:
                    p_strict_gt += pr
                elif not is_half and g == int_pt:
                    p_eq += pr
        if not is_half and p_eq < 0.95:
            return p_strict_gt / max(0.05, 1.0 - p_eq)
        return p_strict_gt

    lo, hi = 0.45, 2.50
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if _prob_over_threshold(mid) < target_prob:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 4)


def compute_basic_payload(m: Dict, model_weight: float = 0.38, elo_ratings: Optional[Dict[str, Dict[str, float]]] = None, market_biases: Optional[Dict[str, float]] = None) -> Dict:
    """
    Calcule les espérances de buts (lambda_home, lambda_away), les probabilités FT/HT/Buts/BTTS/Double Chance,
    intègre les vraies cotes bookmakers français ('h2h', 'totals' et 'alternate_totals' + fallback API-Football)
    lorsqu'elles sont disponibles, et n'expose dans goals_lines que les seuils réellement ouverts, triés croissant.
    """
    home = m["home_team"]
    away = m["away_team"]
    h_st = m.get("home_standing") or {}
    a_st = m.get("away_standing") or {}
    h_rank = int(h_st.get("rank") or 10)
    a_rank = int(a_st.get("rank") or 10)
    is_cup = any(k in (m.get("espn_slug") or "").lower() for k in ("coupe", "cup", "pokal", "copa", "coppa"))

    real_odds = m.get("bookmaker_odds_real")
    has_real_odds = bool(real_odds and real_odds.get("home") and real_odds.get("away"))

    league_prof = LEAGUE_PROFILES.get(m.get("espn_slug") or "", DEFAULT_LEAGUE_PROFILE)
    league_avg_goals = float(league_prof["avg_goals"])
    league_rho = float(league_prof["rho"])
    league_home_adv = float(league_prof["home_adv"])

    # Splits Domicile / Extérieur (réels si fournis par ESPN, sinon ajustés domicile/extérieur)
    gf_h = h_st.get("home_gf_per_game") if h_st.get("home_gf_per_game") is not None else h_st.get("gf_per_game")
    ga_h = h_st.get("home_ga_per_game") if h_st.get("home_ga_per_game") is not None else h_st.get("ga_per_game")
    gf_a = a_st.get("away_gf_per_game") if a_st.get("away_gf_per_game") is not None else a_st.get("gf_per_game")
    ga_a = a_st.get("away_ga_per_game") if a_st.get("away_ga_per_game") is not None else a_st.get("ga_per_game")

    avg_goals_pool = [v for v in (gf_h, ga_h, gf_a, ga_a) if v is not None]
    mean_scoring_rate = (sum(float(x) for x in avg_goals_pool) / len(avg_goals_pool)) if avg_goals_pool else (league_avg_goals / 2.0)
    is_low_scoring_tie = mean_scoring_rate < 1.05

    sharp_odds = m.get("sharp_odds_real") if isinstance(m.get("sharp_odds_real"), dict) else None
    has_sharp_odds = bool(sharp_odds and sharp_odds.get("home") and sharp_odds.get("away"))

    if has_real_odds:
        # Utilise la dé-margination méthode Power sur les cotes Sharp (Pinnacle/Betfair) si disponibles, sinon FR
        if has_sharp_odds:
            ref_h = float(sharp_odds["home"])
            ref_d = float(sharp_odds.get("draw") or 3.50)
            ref_a = float(sharp_odds["away"])
        else:
            ref_h = float(real_odds["home"])
            ref_d = float(real_odds.get("draw") or 3.50)
            ref_a = float(real_odds["away"])
        base_p1, base_pn, base_p2 = _devig_power([ref_h, ref_d, ref_a])
        scoring_adj = -0.18 if is_low_scoring_tie else (0.14 if mean_scoring_rate > 1.65 else 0.0)
        total_xg = max(1.85, min(4.05, league_avg_goals + scoring_adj + (0.20 if (base_p1 > 0.54 or base_p2 > 0.54) else 0.0)))
        lam_h = max(0.35, total_xg * (base_p1 + 0.30 * base_pn))
        lam_a = max(0.30, total_xg * (base_p2 + 0.30 * base_pn))
    else:
        rank_diff = (a_rank - h_rank) * 0.040
        gd_h = int(h_st.get("gd") or 0)
        gd_a = int(a_st.get("gd") or 0)
        gd_diff = max(-0.55, min(0.55, (gd_h - gd_a) * 0.017))
        base_h = (league_avg_goals * 0.52) * (league_home_adv / 1.12)
        base_a = league_avg_goals - base_h
        lam_h = max(0.42, min(3.40, base_h + rank_diff + gd_diff))
        lam_a = max(0.32, min(3.10, base_a - rank_diff - gd_diff))

    if gf_h is not None and ga_a is not None:
        att_def_h = max(0.42, min(3.45, (float(gf_h) + float(ga_a)) * 0.52))
        lam_h = 0.60 * lam_h + 0.40 * att_def_h
    if gf_a is not None and ga_h is not None:
        att_def_a = max(0.38, min(3.20, (float(gf_a) + float(ga_h)) * 0.52))
        lam_a = 0.60 * lam_a + 0.40 * att_def_a

    # Pondération par récence (forme sur les 5 derniers matchs)
    h_form = float(h_st.get("form_delta") or 0.0)
    a_form = float(a_st.get("form_delta") or 0.0)
    form_scale = 0.65 if has_real_odds else 0.95
    lam_h *= max(0.84, min(1.16, 1.0 + h_form * form_scale))
    lam_a *= max(0.84, min(1.16, 1.0 + a_form * form_scale))

    # Ajustement Elo dynamique (Force du calendrier : attaque/défense pondérées par les adversaires)
    elo_map = elo_ratings or {}
    h_elo_obj = elo_map.get(_norm_team(home))
    a_elo_obj = elo_map.get(_norm_team(away))
    elo_diff_val = None
    if h_elo_obj and a_elo_obj and h_elo_obj.get("matches", 0) >= 2 and a_elo_obj.get("matches", 0) >= 2:
        elo_diff_val = round(float(h_elo_obj["elo"]) - float(a_elo_obj["elo"]), 1)
        elo_mult_h = max(0.90, min(1.10, 1.0 + (elo_diff_val / 1000.0) * 0.25))
        elo_mult_a = max(0.90, min(1.10, 1.0 - (elo_diff_val / 1000.0) * 0.25))
        lam_h *= elo_mult_h
        lam_a *= elo_mult_a

    # Impact des absences offensives (stars/buteurs) ET défensives (gardien/défenseurs)
    h_abs = m.get("home_absents") or []
    a_abs = m.get("away_absents") or []
    home_scorers = m.get("home_scorers") or []
    away_scorers = m.get("away_scorers") or []

    h_abs_mult, h_def_leak, h_star_flags, h_def_flags = _compute_absent_penalty(
        h_abs, home_scorers, m.get("home_lineup") or [],
        m.get("home_goalkeepers"), m.get("home_defenders"),
    )
    a_abs_mult, a_def_leak, a_star_flags, a_def_flags = _compute_absent_penalty(
        a_abs, away_scorers, m.get("away_lineup") or [],
        m.get("away_goalkeepers"), m.get("away_defenders"),
    )

    if a_star_flags:
        lam_h *= 1.03
    if h_star_flags:
        lam_a *= 1.03

    lam_h *= h_abs_mult * a_def_leak
    lam_a *= a_abs_mult * h_def_leak

    # Fatigue & jours de repos (calendrier)
    h_rest = m.get("home_rest_days")
    a_rest = m.get("away_rest_days")
    fatigue_notes: List[str] = []
    if h_rest is not None and float(h_rest) <= 3.2:
        penalty_f = 0.94 if (a_rest is not None and float(a_rest) >= 6.0) else 0.97
        lam_h *= penalty_f
        lam_a *= 1.03
        fatigue_notes.append(f"{home} en enchaînement court ({h_rest}j de repos)")
    if a_rest is not None and float(a_rest) <= 3.2:
        penalty_f = 0.94 if (h_rest is not None and float(h_rest) >= 6.0) else 0.97
        lam_a *= penalty_f
        lam_h *= 1.03
        fatigue_notes.append(f"{away} en enchaînement court ({a_rest}j de repos)")

    # Effet "Match d'après" (Look-Ahead Spot : match européen ou enchaînement proche à venir)
    h_la = m.get("home_lookahead") if isinstance(m.get("home_lookahead"), dict) else None
    a_la = m.get("away_lookahead") if isinstance(m.get("away_lookahead"), dict) else None
    lookahead_notes: List[str] = []
    if h_la:
        la_pen = 0.93 if h_la.get("severity") == "high" else 0.97
        lam_h *= la_pen
        lookahead_notes.append(f"{home} joue {h_la.get('league', 'un match')} dans {h_la.get('days')}j (rotation possible)")
    if a_la:
        la_pen = 0.93 if a_la.get("severity") == "high" else 0.97
        lam_a *= la_pen
        lookahead_notes.append(f"{away} joue {a_la.get('league', 'un match')} dans {a_la.get('days')}j (rotation possible)")

    # Spécificité Stade : Altitude extrême ou Pelouse synthétique
    venue_search_txt = f"{m.get('venue', '')} {m.get('city', '')} {home}".lower()
    venue_special_label = ""
    for v_key, v_cfg in SPECIAL_VENUES.items():
        if v_key in venue_search_txt:
            lam_h *= float(v_cfg["home_mult"])
            lam_a *= float(v_cfg["away_mult"])
            venue_special_label = str(v_cfg["label"])
            break

    # Enjeu du match (motivation classement)
    h_mot_mult, h_mot_label = _compute_motivation_multiplier(h_st, is_cup)
    a_mot_mult, a_mot_label = _compute_motivation_multiplier(a_st, is_cup)
    lam_h *= h_mot_mult
    lam_a *= a_mot_mult

    # Profil de l'arbitre (strict/haché vs fluide/ouvert)
    referee_name = str(m.get("referee") or "").strip()
    referee_profile_info = None
    if referee_name:
        ref_low = referee_name.lower()
        for rk, rcfg in REFEREE_PROFILES.items():
            if rk in ref_low or ref_low in rk:
                r_mult = float(rcfg["goals_mult"])
                lam_h *= r_mult
                lam_a *= r_mult
                referee_profile_info = {"name": referee_name, "style": rcfg["style"], "label": rcfg["label"]}
                break
        if not referee_profile_info:
            referee_profile_info = {"name": referee_name, "style": "neutral", "label": "Profil arbitre standard"}

    # Effet "Nouvel entraîneur" (New Manager Bounce : choc psychologique & discipline défensive)
    press_and_tact_low = f"{m.get('press_tension_summary', '')} {m.get('gemini_tactical_note', '')}".lower()
    nm_keywords = ("nouvel entraîneur", "nouvel entraineur", "nouveau coach", "intérimaire", "interim", "new manager", "nommé sur le banc")
    h_new_mgr = bool(m.get("home_new_manager")) or (home.lower() in press_and_tact_low and any(k in press_and_tact_low for k in nm_keywords))
    a_new_mgr = bool(m.get("away_new_manager")) or (away.lower() in press_and_tact_low and any(k in press_and_tact_low for k in nm_keywords))
    new_mgr_notes: List[str] = []
    if h_new_mgr:
        lam_a *= 0.92
        lam_h *= 1.03
        new_mgr_notes.append(f"{home} (effet nouvel entraîneur : discipline défensive accrue)")
    if a_new_mgr:
        lam_h *= 0.92
        lam_a *= 1.03
        new_mgr_notes.append(f"{away} (effet nouvel entraîneur : discipline défensive accrue)")

    # Clash de styles (Double bloc bas vs Duel ouvert + Coups de pied arrêtés)
    style_clash_label = ""
    rho_style_adj = 0.0
    h_gf_v = float(gf_h) if gf_h is not None else 1.35
    h_ga_v = float(ga_h) if ga_h is not None else 1.25
    a_gf_v = float(gf_a) if gf_a is not None else 1.25
    a_ga_v = float(ga_a) if ga_a is not None else 1.35

    if h_gf_v <= 1.15 and h_ga_v <= 1.10 and a_gf_v <= 1.15 and a_ga_v <= 1.15:
        lam_h *= 0.94
        lam_a *= 0.94
        rho_style_adj = -0.04
        style_clash_label = "Double bloc bas (match fermé, forte probabilité de petits scores)"
    elif h_gf_v >= 1.65 and h_ga_v >= 1.30 and a_gf_v >= 1.50 and a_ga_v >= 1.35:
        lam_h *= 1.04
        lam_a *= 1.04
        rho_style_adj = 0.02
        style_clash_label = "Duel ouvert / transitions rapides (favorable buts & BTTS)"

    sp_keywords = ("coup de pied arrêté", "coups de pied arrêtés", "corner", "jeu aérien", "set piece", "set-piece")
    if any(k in press_and_tact_low for k in sp_keywords):
        if h_gf_v >= a_gf_v:
            lam_h *= 1.03
        else:
            lam_a *= 1.03
        style_clash_label = (style_clash_label + " • " if style_clash_label else "") + "Facteur coups de pied arrêtés / jeu aérien détecté"

    # Régression à la moyenne (Sur/Sous-performance xG récente pour éviter les faux favoris)
    h_xg_ov = m.get("home_xg_overperf")
    a_xg_ov = m.get("away_xg_overperf")
    regression_notes: List[str] = []
    if h_xg_ov is not None:
        if float(h_xg_ov) >= 2.2:
            lam_h *= 0.95
            regression_notes.append(f"{home} en sur-régime xG (+{h_xg_ov} buts vs xG -> régression attendue)")
        elif float(h_xg_ov) <= -2.2:
            lam_h *= 1.04
            regression_notes.append(f"{home} en sous-régime xG ({h_xg_ov} buts vs xG -> rebond attendu)")
    elif h_form >= 0.10 and h_gf_v < 1.25:
        lam_h *= 0.96
        regression_notes.append(f"{home} sur-performe ses stats offensives (régression prudente)")

    if a_xg_ov is not None:
        if float(a_xg_ov) >= 2.2:
            lam_a *= 0.95
            regression_notes.append(f"{away} en sur-régime xG (+{a_xg_ov} buts vs xG -> régression attendue)")
        elif float(a_xg_ov) <= -2.2:
            lam_a *= 1.04
            regression_notes.append(f"{away} en sous-régime xG ({a_xg_ov} buts vs xG -> rebond attendu)")
    elif a_form >= 0.10 and a_gf_v < 1.15:
        lam_a *= 0.96
        regression_notes.append(f"{away} sur-performe ses stats offensives (régression prudente)")

    # Suivi cote d'ouverture (Opening Odds) & détection de chute de cote (Steam >= 8%)
    opening_odds = m.get("opening_odds") if isinstance(m.get("opening_odds"), dict) else None
    if not opening_odds and has_real_odds:
        opening_odds = {
            "home": round(float(real_odds["home"]), 2),
            "draw": round(float(real_odds.get("draw") or 3.50), 2),
            "away": round(float(real_odds["away"]), 2),
        }
    steam_side = None
    steam_drop_pct = 0.0
    if has_real_odds and opening_odds and opening_odds.get("home") and opening_odds.get("away"):
        op_h = float(opening_odds["home"])
        op_a = float(opening_odds["away"])
        cur_h = float(real_odds["home"])
        cur_a = float(real_odds["away"])
        drop_h = ((op_h - cur_h) / op_h) * 100.0 if op_h > 1.01 else 0.0
        drop_a = ((op_a - cur_a) / op_a) * 100.0 if op_a > 1.01 else 0.0
        if drop_h >= 8.0 and drop_h >= drop_a:
            steam_side = "home"
            steam_drop_pct = round(drop_h, 1)
            lam_h *= 1.035
        elif drop_a >= 8.0 and drop_a > drop_h:
            steam_side = "away"
            steam_drop_pct = round(drop_a, 1)
            lam_a *= 1.035

    h_morale = int(m.get("home_morale_delta") or 0)
    a_morale = int(m.get("away_morale_delta") or 0)
    morale_scale = 0.022 if has_real_odds else 0.040
    lam_h *= max(0.82, min(1.18, 1.0 + h_morale * morale_scale))
    lam_a *= max(0.82, min(1.18, 1.0 + a_morale * morale_scale))

    weather_details = m.get("weather_details") or {}
    precip_mm = float(weather_details.get("precip_mm") or 0.0)
    wind_kmh = float(weather_details.get("wind_kmh") or 0.0)
    weather_mult = 1.0
    if precip_mm > 2.5 or wind_kmh > 32.0:
        weather_mult = 0.94
    elif precip_mm > 0.8 or wind_kmh > 25.0:
        weather_mult = 0.97

    travel_km = int(m.get("travel_distance_km") or 0)
    away_travel_mult = 1.0
    if travel_km >= 800:
        away_travel_mult = 0.94
    elif travel_km >= 450:
        away_travel_mult = 0.97

    lam_h = max(0.25, min(3.85, lam_h * weather_mult))
    lam_a = max(0.20, min(3.65, lam_a * weather_mult * away_travel_mult))

    max_g = 10
    eff_rho = max(-0.18, min(-0.04, league_rho + rho_style_adj))
    # Composante de corrélation bivariée (plus forte sur matchs ouverts, plus faible sur doubles blocs bas)
    lam_shared_corr = 0.11 if rho_style_adj > 0 else (0.04 if rho_style_adj < 0 else 0.075)
    joint_mat = _bivariate_poisson_matrix(lam_h, lam_a, lam_shared=lam_shared_corr, rho=eff_rho, max_g=max_g)

    p1 = 0.0
    pn = 0.0
    p2 = 0.0
    for i in range(max_g + 1):
        for j in range(max_g + 1):
            prob_ij = joint_mat[i][j]
            if i > j:
                p1 += prob_ij
            elif i == j:
                pn += prob_ij
            else:
                p2 += prob_ij

    if has_real_odds:
        w_mod = max(0.30, min(0.45, float(model_weight)))
        w_mkt = 1.0 - w_mod
        p1 = w_mod * p1 + w_mkt * base_p1
        pn = w_mod * pn + w_mkt * base_pn
        p2 = w_mod * p2 + w_mkt * base_p2

    p1, pn, p2 = sharpen_three_way(p1, pn, p2, gamma=1.04)

    real_totals = m.get("bookmaker_totals_real") or {}
    market_goals_scale = _calibrate_totals_scale_from_market(lam_h, lam_a, real_totals, max_g=max_g)
    lam_h_goals = lam_h * market_goals_scale
    lam_a_goals = lam_a * market_goals_scale
    joint_mat_goals = _bivariate_poisson_matrix(lam_h_goals, lam_a_goals, lam_shared=lam_shared_corr, rho=eff_rho, max_g=max_g)
    pmf_h_goals = [_poisson_pmf(i, lam_h_goals) for i in range(max_g + 1)]
    pmf_a_goals = [_poisson_pmf(j, lam_a_goals) for j in range(max_g + 1)]

    p_btts_model = 0.0
    for i in range(max_g + 1):
        for j in range(max_g + 1):
            if i >= 1 and j >= 1:
                p_btts_model += joint_mat_goals[i][j]
    p_btts_model = max(0.06, min(0.94, p_btts_model))

    real_btts = m.get("bookmaker_btts_real") if isinstance(m.get("bookmaker_btts_real"), dict) else {}
    has_real_btts_pair = bool(real_btts.get("yes") and real_btts.get("no"))
    if has_real_btts_pair:
        p_yes_mkt, p_no_mkt = _devig_power([float(real_btts["yes"]), float(real_btts["no"])])
        p_btts_yes = max(0.06, min(0.94, 0.35 * p_btts_model + 0.65 * p_yes_mkt))
        p_btts_no = 1.0 - p_btts_yes
    elif real_btts.get("yes"):
        p_yes_mkt = max(0.06, min(0.94, 0.925 / float(real_btts["yes"])))
        p_btts_yes = max(0.06, min(0.94, 0.35 * p_btts_model + 0.65 * p_yes_mkt))
        p_btts_no = 1.0 - p_btts_yes
    elif real_btts.get("no"):
        p_no_mkt = max(0.06, min(0.94, 0.925 / float(real_btts["no"])))
        p_btts_no = max(0.06, min(0.94, 0.35 * p_btts_model + 0.65 * p_no_mkt))
        p_btts_yes = 1.0 - p_btts_no
    else:
        p_btts_yes = p_btts_model
        p_btts_no = 1.0 - p_btts_yes

    comb_xg = lam_h_goals + lam_a_goals
    ht_ratio = 0.45 + max(-0.04, min(0.04, (comb_xg - 2.65) * 0.025)) - (0.015 if is_cup else 0.0)
    ht_ratio = max(0.39, min(0.50, ht_ratio))
    lam_h_ht = max(0.10, lam_h_goals * ht_ratio)
    lam_a_ht = max(0.08, lam_a_goals * ht_ratio)
    pmf_h_ht = [_poisson_pmf(i, lam_h_ht) for i in range(6)]
    pmf_a_ht = [_poisson_pmf(j, lam_a_ht) for j in range(6)]

    ht_p1 = 0.0
    ht_pn = 0.0
    ht_p2 = 0.0
    ht_over_05 = 0.0
    ht_over_15 = 0.0

    for i in range(6):
        for j in range(6):
            pr = pmf_h_ht[i] * pmf_a_ht[j]
            if i > j:
                ht_p1 += pr
            elif i == j:
                ht_pn += pr
            else:
                ht_p2 += pr
            if (i + j) > 0.5:
                ht_over_05 += pr
            if (i + j) > 1.5:
                ht_over_15 += pr

    ht_p1, ht_pn, ht_p2 = sharpen_three_way(ht_p1, ht_pn, ht_p2, gamma=1.16)
    ht_over_05 = max(0.08, min(0.95, ht_over_05))
    ht_over_15 = max(0.03, min(0.85, ht_over_15))

    if ht_p1 >= ht_p2 and ht_p1 >= ht_pn:
        ht_pick, ht_best_prob = f"MT : {home}", ht_p1
    elif ht_p2 > ht_p1 and ht_p2 >= ht_pn:
        ht_pick, ht_best_prob = f"MT : {away}", ht_p2
    else:
        ht_pick, ht_best_prob = "MT : Nul", ht_pn

    if has_real_odds:
        oh = round(float(real_odds["home"]), 2)
        od = round(float(real_odds.get("draw") or 3.50), 2)
        oa = round(float(real_odds["away"]), 2)
    else:
        oh = round(max(1.15, min(8.50, 0.94 / max(0.08, p1))), 2)
        od = round(max(2.50, min(7.00, 0.94 / max(0.08, pn))), 2)
        oa = round(max(1.15, min(9.50, 0.94 / max(0.08, p2))), 2)

    if p1 >= p2 and p1 >= pn:
        pick_1n2, odd_1n2, prob_1n2, side_1n2 = f"Victoire {home}", oh, p1, "home"
    elif p2 > p1 and p2 >= pn:
        pick_1n2, odd_1n2, prob_1n2, side_1n2 = f"Victoire {away}", oa, p2, "away"
    else:
        pick_1n2, odd_1n2, prob_1n2, side_1n2 = "Match Nul", od, pn, "draw"

    dc_1x_prob = round(min(95.5, (p1 + pn) * 100), 1)
    dc_x2_prob = round(min(95.5, (pn + p2) * 100), 1)
    dc_12_prob = round(min(95.5, (p1 + p2) * 100), 1)

    goals_lines_payload: Dict[str, Dict] = {}
    if real_totals:
        sorted_real_pts = sorted(
            [k for k in real_totals.keys() if str(k) in ALLOWED_GOAL_LINES],
            key=lambda x: float(x),
        )
        for pt_str in sorted_real_pts:
            real_line = real_totals.get(pt_str) or {}
            pt_val = float(pt_str)
            p_ov_est = 0.0
            for i in range(max_g + 1):
                for j in range(max_g + 1):
                    if (i + j) > pt_val:
                        p_ov_est += pmf_h_goals[i] * pmf_a_goals[j]

            line_entry: Dict = {}
            if real_line.get("over") and real_line.get("under"):
                ov_odd = round(float(real_line["over"]), 2)
                un_odd = round(float(real_line["under"]), 2)
                p_ov_pw, p_un_pw = _devig_power([ov_odd, un_odd])
                line_entry["over"] = ov_odd
                line_entry["over_prob"] = round(max(0.02, min(0.98, p_ov_pw)) * 100, 1)
                line_entry["under"] = un_odd
                line_entry["under_prob"] = round(max(0.02, min(0.98, p_un_pw)) * 100, 1)
            else:
                if real_line.get("over"):
                    ov_odd = round(float(real_line["over"]), 2)
                    pov_clamped = max(0.02, min(0.99, round(0.945 / ov_odd, 3)))
                    line_entry["over"] = ov_odd
                    line_entry["over_prob"] = round(pov_clamped * 100, 1)
                else:
                    line_entry["over_prob"] = round(max(0.02, min(0.99, p_ov_est)) * 100, 1)

                if real_line.get("under"):
                    un_odd = round(float(real_line["under"]), 2)
                    pun_clamped = max(0.02, min(0.99, round(0.945 / un_odd, 3)))
                    line_entry["under"] = un_odd
                    line_entry["under_prob"] = round(pun_clamped * 100, 1)
                else:
                    line_entry["under_prob"] = round(max(0.01, 1.0 - p_ov_est) * 100, 1)

            goals_lines_payload[pt_str] = line_entry
    elif not has_real_odds:
        p_over_all = {line: 0.0 for line in (0.5, 1.5, 2.5, 3.5, 4.5)}
        for i in range(max_g + 1):
            for j in range(max_g + 1):
                pr_g = pmf_h_goals[i] * pmf_a_goals[j]
                tot_g = i + j
                for line in p_over_all:
                    if tot_g > line:
                        p_over_all[line] += pr_g
        for line, p_ov in p_over_all.items():
            pov_clamped = max(0.03, min(0.985, p_ov))
            pun_clamped = max(0.015, 1.0 - pov_clamped)
            goals_lines_payload[str(line)] = {
                "over_prob": round(pov_clamped * 100, 1),
                "under_prob": round(pun_clamped * 100, 1),
                "over": round(max(1.01, 0.945 / pov_clamped), 2),
                "under": round(max(1.03, 0.945 / pun_clamped), 2),
            }

    btts_odd_yes = round(float(real_btts["yes"]), 2) if real_btts.get("yes") else round(max(1.10, 0.925 / p_btts_yes), 2)
    btts_odd_no = round(float(real_btts["no"]), 2) if real_btts.get("no") else round(max(1.10, 0.925 / p_btts_no), 2)

    dc_best_prob = max(dc_1x_prob, dc_x2_prob)
    dc_best_sel = f"Double Chance {home} ou Nul (1X)" if dc_1x_prob >= dc_x2_prob else f"Double Chance Nul ou {away} (X2)"
    dc_best_odd = round(max(1.05, 0.93 / max(0.10, dc_best_prob / 100.0)), 2)

    min_odd_floor = 1.30
    goals_candidate: Optional[Dict] = None
    if goals_lines_payload:
        eligible_goal_opts = []
        fallback_goal_opts = []
        for pt_str, entry in goals_lines_payload.items():
            if entry.get("over"):
                opt_ov = {
                    "selection": f"Plus de {pt_str} buts",
                    "probability_pct": float(entry.get("over_prob", 50.0)),
                    "odd": float(entry["over"]),
                }
                fallback_goal_opts.append(opt_ov)
                if opt_ov["odd"] >= min_odd_floor:
                    eligible_goal_opts.append(opt_ov)
            if entry.get("under"):
                opt_un = {
                    "selection": f"Moins de {pt_str} buts",
                    "probability_pct": float(entry.get("under_prob", 50.0)),
                    "odd": float(entry["under"]),
                }
                fallback_goal_opts.append(opt_un)
                if opt_un["odd"] >= min_odd_floor:
                    eligible_goal_opts.append(opt_un)

        pool_goals = eligible_goal_opts if eligible_goal_opts else fallback_goal_opts
        if pool_goals:
            best_goal_opt = max(pool_goals, key=lambda x: x["probability_pct"])
            goals_candidate = {
                "market": "Nombre de buts (FT)",
                "selection": best_goal_opt["selection"],
                "probability_pct": best_goal_opt["probability_pct"],
                "odd": best_goal_opt["odd"],
                "context_bias": (2.0 if is_low_scoring_tie else 0.5),
            }

    btts_best_prob = round(max(p_btts_yes, p_btts_no) * 100, 1)
    btts_best_sel = "Les 2 équipes marquent : Oui" if p_btts_yes >= p_btts_no else "Les 2 équipes marquent : Non"
    btts_best_odd = btts_odd_yes if p_btts_yes >= p_btts_no else btts_odd_no

    ht_best_pct = round(ht_best_prob * 100, 1)
    ht_best_odd = round(max(1.25, 0.90 / max(0.12, ht_best_prob)), 2)

    sorted_1n2 = sorted([p1, pn, p2], reverse=True)
    is_tight_match = (sorted_1n2[0] - sorted_1n2[1]) < 0.11

    has_elo_pair = bool(elo_diff_val is not None)
    data_completeness_factor = 1.0 if (m.get("lineups_confirmed") and has_elo_pair) else (0.85 if (m.get("lineups_confirmed") or has_elo_pair) else 0.72)

    def _value_evaluation(prob_pct: float, odd_val: float) -> Tuple[float, float]:
        if not has_real_odds or odd_val <= 1.05:
            return 0.0, 0.0
        implied_pct = (1.0 / odd_val) * 100.0
        edge = round(prob_pct - implied_pct, 1)
        # Jamais de bonus de value si l'edge est négatif ou quasi nul (< 1.5%)
        if edge < 1.5:
            return edge, 0.0
        odd_sweet_spot = 1.2 if (1.45 <= odd_val <= 2.35) else 0.0
        if edge >= 10.0:
            raw_b = 6.0 + odd_sweet_spot
        elif edge >= 6.0:
            raw_b = 4.2 + odd_sweet_spot
        elif edge >= 3.0:
            raw_b = 2.4 + odd_sweet_spot
        else:
            raw_b = 1.0 + odd_sweet_spot
        return edge, round(raw_b * data_completeness_factor, 1)

    raw_candidates = [
        {
            "market": "Issue du match (1N2)",
            "selection": pick_1n2,
            "probability_pct": round(prob_1n2 * 100, 1),
            "odd": odd_1n2,
            "context_bias": (3.0 if (prob_1n2 >= 0.72 and not is_tight_match) else (-3.5 if is_tight_match else 0.0)),
        },
        {
            "market": "Double Chance",
            "selection": dc_best_sel,
            "probability_pct": dc_best_prob,
            "odd": dc_best_odd,
            "context_bias": (1.0 if is_tight_match else 0.0),
        },
    ]
    if goals_candidate:
        if is_tight_match:
            goals_candidate["context_bias"] += 1.5
        raw_candidates.append(goals_candidate)

    raw_candidates.extend([
        {
            "market": "Les 2 équipes marquent (BTTS)",
            "selection": btts_best_sel,
            "probability_pct": btts_best_prob,
            "odd": btts_best_odd,
            "context_bias": (1.0 if is_tight_match else 0.0),
        },
        {
            "market": "Résultat Mi-Temps (HT)",
            "selection": ht_pick,
            "probability_pct": ht_best_pct,
            "odd": ht_best_odd,
            "context_bias": 0.0,
        },
    ])

    all_prono_candidates = []
    for c in raw_candidates:
        edge_pct, v_bon = _value_evaluation(c["probability_pct"], c["odd"])
        active_biases = market_biases or MARKET_BIAS_OVERRIDES
        m_bias = float(active_biases.get(c["market"], 0.0))
        safety_bonus = 4.0 if c["probability_pct"] >= 72.0 else (2.0 if c["probability_pct"] >= 65.0 else 0.0)
        variance_penalty = -3.0 if (c["probability_pct"] < 55.0 and float(c.get("odd") or 0.0) > 2.20) else 0.0
        trust_score = round(c["probability_pct"] + c["context_bias"] + m_bias + v_bon + safety_bonus + variance_penalty, 1)
        bet_profile = "Value" if (edge_pct >= 3.0 and float(c.get("odd") or 0.0) >= 1.55) else "Sécurité"
        all_prono_candidates.append({
            **c,
            "edge_pct": edge_pct,
            "value_bonus": v_bon,
            "trust_score": trust_score,
            "bet_profile": bet_profile,
        })
    eligible_main = [c for c in all_prono_candidates if float(c.get("odd") or 0.0) >= min_odd_floor]
    pool_main = eligible_main if eligible_main else all_prono_candidates

    best_prono = max(pool_main, key=lambda x: x["trust_score"])
    pick = best_prono["selection"]
    odd = best_prono["odd"]
    best_raw_prob_pct = best_prono["probability_pct"]
    best_edge_pct = best_prono["edge_pct"]

    signal_bonus = 0.0
    if has_real_odds:
        signal_bonus += 1.5
        if best_edge_pct >= 6.0:
            signal_bonus += 2.0
        elif best_edge_pct >= 3.0:
            signal_bonus += 1.0
    else:
        signal_bonus -= 4.5

    if (h_star_flags and side_1n2 == "away") or (a_star_flags and side_1n2 == "home"):
        signal_bonus += 2.5
    if (h_def_flags and side_1n2 == "away") or (a_def_flags and side_1n2 == "home"):
        signal_bonus += 2.0
    if steam_side and steam_side == side_1n2:
        signal_bonus += 2.0
    if m.get("lineups_confirmed"):
        signal_bonus += 1.5
    if (h_morale <= -1 and side_1n2 == "away") or (a_morale <= -1 and side_1n2 == "home"):
        signal_bonus += 2.0
    if is_tight_match:
        signal_bonus -= 3.5
    if is_cup:
        signal_bonus -= 5.0

    # Indice de dispersion entre bookmakers FR (consensus fort vs incertitude marché)
    dispersion_pct = float(m.get("bookmaker_dispersion_pct") or 0.0)
    bookmaker_count = int(m.get("bookmaker_count") or 0)
    if has_real_odds and bookmaker_count >= 2:
        if dispersion_pct <= 3.0:
            signal_bonus += 1.5
        elif dispersion_pct >= 10.0:
            signal_bonus -= 4.0
        elif dispersion_pct >= 7.0:
            signal_bonus -= 2.0

    signal_bonus = max(-12.0, min(8.0, signal_bonus))
    confidence_score = int(max(42, min(92, round(best_raw_prob_pct + signal_bonus))))

    if is_cup and confidence_score > 74:
        confidence_score = 74
    if not has_real_odds and confidence_score > 72:
        confidence_score = 72
    if not m.get("lineups_confirmed") and not has_elo_pair and confidence_score > 76:
        confidence_score = 76

    # Détection "Match Piège / No-Bet" (forte entropie, désaccord bookmakers, ou écart extrême modèle/marché)
    trap_reasons: List[str] = []
    if is_tight_match and best_raw_prob_pct < 62.0:
        trap_reasons.append("Issue très indécise (forte entropie)")
    if dispersion_pct >= 9.0:
        trap_reasons.append(f"Fort désaccord entre bookmakers FR ({dispersion_pct}%)")
    if has_real_odds and abs(best_edge_pct) >= 16.0:
        trap_reasons.append(f"Écart extrême modèle/marché ({best_edge_pct:+.1f}%)")
    if is_cup and not m.get("lineups_confirmed") and confidence_score < 64:
        trap_reasons.append("Coupe nationale sans compositions confirmées")
    is_no_bet_trap = len(trap_reasons) >= 2 or (confidence_score < 52)
    if is_no_bet_trap and confidence_score > 56:
        confidence_score = 56

    match_stars = stars_from_confidence(confidence_score)

    if is_no_bet_trap:
        conf_grade = "C"
    elif confidence_score >= 70 and not is_cup and has_real_odds:
        conf_grade = "A+"
    elif confidence_score >= 58:
        conf_grade = "A"
    else:
        conf_grade = "B"

    candidate_bets_for_top3 = [
        {
            "market": c["market"],
            "selection": c["selection"],
            "probability_pct": c["probability_pct"],
            "odd": c["odd"],
            "edge_pct": c["edge_pct"],
            "confidence_score": int(max(42, min(95, round(c["probability_pct"])))),
            "stars": stars_from_confidence(c["probability_pct"]),
        }
        for c in all_prono_candidates
    ]

    seen_sels = set()
    unique_bets = []
    for cb in sorted(candidate_bets_for_top3, key=lambda x: x["probability_pct"], reverse=True):
        key_s = cb["selection"].lower()
        if key_s not in seen_sels:
            seen_sels.add(key_s)
            unique_bets.append(cb)
    top_3_safe_bets = unique_bets[:3]

    h_div = f" [{h_st['division']}]" if h_st.get("division") else ""
    a_div = f" [{a_st['division']}]" if a_st.get("division") else ""
    h_rank_txt = f"{h_rank}e{h_div} ({h_st.get('points', '--')} pts)" if h_st.get("rank") else ("coupe nationale" if is_cup else "classement intermédiaire")
    a_rank_txt = f"{a_rank}e{a_div} ({a_st.get('points', '--')} pts)" if a_st.get("rank") else ("coupe nationale" if is_cup else "classement intermédiaire")
    weather_txt = weather_details.get("summary") or "Conditions standards prévues au coup d’envoi."
    travel_txt = f" Déplacement visiteur estimé à ~{travel_km} km." if travel_km >= 150 else ""
    cup_note = " Compétition à élimination directe (rotations et scénario ouvert possibles)." if is_cup else ""
    tempo_note = " Rythme bas/fermé anticipé." if is_low_scoring_tie else (" Rencontre équilibrée." if is_tight_match else "")
    if has_real_odds:
        edge_sign = "+" if best_edge_pct >= 0 else ""
        sharp_tag = " + benchmark Sharp Pinnacle/Betfair" if has_sharp_odds else ""
        odds_mode_note = f" Cotes réelles FR intégrées{sharp_tag} (value estimée : {edge_sign}{best_edge_pct}%)."
    else:
        odds_mode_note = " Cotes estimées (sans flux bookmaker FR)."
    press_txt = str(m.get("press_tension_summary") or "").strip()
    press_note = f" Actualité / vestiaire : {press_txt}" if press_txt and press_txt.lower() != "ras" else ""
    stars_note = ""
    all_key_abs = h_star_flags + a_star_flags + h_def_flags + a_def_flags
    if all_key_abs:
        stars_note = f" Absences majeures détectées : {', '.join(all_key_abs)}."
    if fatigue_notes:
        stars_note += f" Fatigue calendrier : {' ; '.join(fatigue_notes)}."
    if lookahead_notes:
        stars_note += f" Match à venir (Look-Ahead) : {' ; '.join(lookahead_notes)}."
    if venue_special_label:
        stars_note += f" Facteur stade : {venue_special_label}."
    if referee_profile_info and referee_profile_info.get("style") != "neutral":
        stars_note += f" Arbitre ({referee_profile_info['name']}) : {referee_profile_info['label']}."
    if new_mgr_notes:
        stars_note += f" Banc : {' ; '.join(new_mgr_notes)}."
    if style_clash_label:
        stars_note += f" Profil tactique : {style_clash_label}."
    if regression_notes:
        stars_note += f" Régression xG : {' ; '.join(regression_notes)}."
    if steam_side:
        steam_team = home if steam_side == "home" else away
        stars_note += f" Chute de cote détectée sur {steam_team} (-{steam_drop_pct}%)."
    if is_no_bet_trap:
        stars_note += f" ⚠️ Match à risque élevé (No-Bet conseillé) : {' ; '.join(trap_reasons) or 'confiance faible'}."
    gemini_note = f" {m['gemini_tactical_note']}" if m.get("gemini_tactical_note") else ""
    lineup_note = f" {m['gemini_lineup_note']}" if m.get("gemini_lineup_note") else ""

    first_gl_key = next(iter(goals_lines_payload.keys()), None)
    first_gl_entry = goals_lines_payload.get(first_gl_key) if first_gl_key else None
    goals_summary_txt = (
        f"Buts FT (ligne {first_gl_key}) : Over à {first_gl_entry.get('over_prob', '--')}% (@{first_gl_entry.get('over', '--')}) et BTTS Oui à {round(p_btts_yes*100, 1)}%."
        if (first_gl_entry and first_gl_entry.get("over"))
        else f"BTTS Oui estimé à {round(p_btts_yes*100, 1)}%."
    )

    detailed_reasoning = (
        f"En {m['league']}, {home} ({h_rank_txt}) reçoit {away} ({a_rank_txt}) au {m['venue']}. "
        f"L'espérance de buts ajustée est de {lam_h_goals:.2f} pour {home} et {lam_a_goals:.2f} pour {away}, "
        f"soit {round(p1*100, 1)}% (1), {round(pn*100, 1)}% (N) et {round(p2*100, 1)}% (2). "
        f"Pronostic principal sélectionné (meilleur taux de confiance : {best_raw_prob_pct}%) : {pick} (@{odd}, confiance {match_stars}/5 étoiles [{confidence_score}/100], note {conf_grade}).{odds_mode_note}{tempo_note}{stars_note}{press_note}"
    )
    tactical_txt = (
        f"Mi-temps (HT, ratio {ht_ratio:.2f}) : {ht_pick} ({round(ht_best_prob*100, 1)}%), +0.5 but MT à {round(ht_over_05*100, 1)}%. "
        f"{goals_summary_txt} "
        f"{weather_txt}{travel_txt}{cup_note}{gemini_note}{lineup_note}"
    )

    secondary_mkts: Dict = {
        "double_chance": {
            "1X": {"prob": dc_1x_prob, "odd": round(max(1.05, 0.93 / max(0.10, dc_1x_prob / 100.0)), 2)},
            "12": {"prob": dc_12_prob, "odd": round(max(1.05, 0.93 / max(0.10, dc_12_prob / 100.0)), 2)},
            "X2": {"prob": dc_x2_prob, "odd": round(max(1.05, 0.93 / max(0.10, dc_x2_prob / 100.0)), 2)},
        },
        "goals_lines": goals_lines_payload,
        "btts": {
            "yes": {"prob": round(p_btts_yes * 100, 1), "odd": btts_odd_yes},
            "no": {"prob": round(p_btts_no * 100, 1), "odd": btts_odd_no},
        },
    }
    if "2.5" in goals_lines_payload:
        secondary_mkts["goals_25"] = {
            "over": {"prob": goals_lines_payload["2.5"].get("over_prob", 50.0), "odd": goals_lines_payload["2.5"].get("over")},
            "under": {"prob": goals_lines_payload["2.5"].get("under_prob", 50.0), "odd": goals_lines_payload["2.5"].get("under")},
        }

    out = {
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
        "expected_goals": {
            "home": round(lam_h_goals, 2),
            "away": round(lam_a_goals, 2),
            "total": round(lam_h_goals + lam_a_goals, 2),
        },
        "half_time": {
            "ratio": round(ht_ratio, 3),
            "expected_goals": {"home": round(lam_h_ht, 2), "away": round(lam_a_ht, 2)},
            "probabilities": {
                "1": f"{round(ht_p1*100, 1)}%",
                "N": f"{round(ht_pn*100, 1)}%",
                "2": f"{round(ht_p2*100, 1)}%",
            },
            "over_05_prob": round(ht_over_05 * 100, 1),
            "over_15_prob": round(ht_over_15 * 100, 1),
            "recommended_ht_pick": ht_pick,
        },
        "final_probabilities": {
            "1": f"{round(p1*100, 1)}%",
            "N": f"{round(pn*100, 1)}%",
            "2": f"{round(p2*100, 1)}%",
        },
        "confidence_score": confidence_score,
        "stars": match_stars,
        "confidence_grade": conf_grade,
        "value_edge_pct": best_edge_pct,
        "top_3_safe_bets": top_3_safe_bets,
        "detailed_breakdown": {
            "main_analysis": detailed_reasoning,
            "tactical_and_ht": tactical_txt,
            "key_absents_impact": h_star_flags + a_star_flags,
            "press_and_morale": {
                "home_delta": h_morale,
                "away_delta": a_morale,
                "summary": press_txt or "Aucune tension majeure signalée dans la presse récente.",
            },
        },
        "bookmaker_odds": {"home": oh, "draw": od, "away": oa},
        "opening_odds": opening_odds or {"home": oh, "draw": od, "away": oa},
        "steam_signal": {"side": steam_side, "drop_pct": steam_drop_pct} if steam_side else None,
        "rest_days": {"home": h_rest, "away": a_rest},
        "motivation": {"home": h_mot_label or "Standard", "away": a_mot_label or "Standard"},
        "recalculated_on_lineup": bool(m.get("lineup_just_confirmed")),
        "bookmaker_dispersion_pct": dispersion_pct if has_real_odds else None,
        "venue_special": venue_special_label or None,
        "lookahead": {"home": h_la, "away": a_la} if (h_la or a_la) else None,
        "no_bet_warning": {"is_trap": is_no_bet_trap, "reasons": trap_reasons},
        "referee": referee_profile_info,
        "new_manager_bounce": {"home": h_new_mgr, "away": a_new_mgr} if (h_new_mgr or a_new_mgr) else None,
        "style_clash": style_clash_label or None,
        "xg_regression": {"home_overperf": h_xg_ov, "away_overperf": a_xg_ov} if (h_xg_ov is not None or a_xg_ov is not None) else None,
        "sharp_benchmark": sharp_odds if has_sharp_odds else None,
        "elo_diff": elo_diff_val,
        "initial_pick": m.get("initial_pick") or pick,
        "initial_pick_odd": float(m.get("initial_pick_odd") or odd),
        "closing_odd": float(odd),
        "clv_pct": round(((float(m.get("initial_pick_odd") or odd) / max(1.01, float(odd))) - 1.0) * 100.0, 2) if (m.get("initial_pick") == pick and m.get("initial_pick_odd")) else 0.0,
        "secondary_markets": secondary_mkts,
        "bet_profile": best_prono.get("bet_profile") or "Sécurité",
        "data_completeness": round(data_completeness_factor, 2),
        "recommended_pick": pick,
        "bookmaker_odd": odd,
        "ai_reasoning": detailed_reasoning,
        "tactical_context": tactical_txt,
        "weather_details": weather_details,
        "travel_distance_km": travel_km,
        "home_standing": h_st,
        "away_standing": a_st,
        "home_absents": h_abs,
        "away_absents": a_abs,
        "home_lineup": m.get("home_lineup") or [],
        "away_lineup": m.get("away_lineup") or [],
        "lineups_confirmed": bool(m.get("lineups_confirmed")),
    }
    if m.get("gemini_cache"):
        out["gemini_cache"] = m["gemini_cache"]
    if m.get("odds_cache"):
        out["odds_cache"] = m["odds_cache"]
    return out


def evaluate_pick_against_score(pick_str: str, home_team: str, away_team: str, gh: int, ga: int) -> str:
    """Évalue un pronostic FT à partir du score final (WON / LOST / PENDING)."""
    pick = str(pick_str or "").lower().strip()
    if not pick:
        return "PENDING"
    h_low = str(home_team or "").lower().strip()
    a_low = str(away_team or "").lower().strip()
    tot = int(gh) + int(ga)

    m_ov = re.search(r"(?:plus de|over)\s*(\d+(?:[.,]\d+)?)", pick)
    if m_ov:
        return "WON" if tot > float(m_ov.group(1).replace(",", ".")) else "LOST"
    m_un = re.search(r"(?:moins de|under)\s*(\d+(?:[.,]\d+)?)", pick)
    if m_un:
        return "WON" if tot < float(m_un.group(1).replace(",", ".")) else "LOST"

    if "les 2 équipes marquent" in pick or "btts" in pick:
        if "non" in pick or pick.endswith(": no"):
            return "WON" if (gh == 0 or ga == 0) else "LOST"
        return "WON" if (gh > 0 and ga > 0) else "LOST"

    if "double chance" in pick or " ou nul" in pick:
        if re.search(r"\b1x\b", pick):
            return "WON" if gh >= ga else "LOST"
        if re.search(r"\bx2\b", pick):
            return "WON" if ga >= gh else "LOST"
        if re.search(r"\b12\b", pick):
            return "WON" if gh != ga else "LOST"
        if h_low and h_low in pick and "nul" in pick:
            return "WON" if gh >= ga else "LOST"
        if a_low and a_low in pick and "nul" in pick:
            return "WON" if ga >= gh else "LOST"

    if "mt" not in pick and "mi-temps" not in pick:
        if "match nul" in pick:
            return "WON" if gh == ga else "LOST"
        if h_low and h_low in pick:
            return "WON" if gh > ga else "LOST"
        if a_low and a_low in pick:
            return "WON" if ga > gh else "LOST"

    return "PENDING"


def build_frozen_live_or_ft_payload(m: Dict, prev_payload: Optional[Dict]) -> Dict:
    if prev_payload and isinstance(prev_payload, dict):
        frozen = dict(prev_payload)
        frozen["status_short"] = m["status_short"]
        frozen["elapsed"] = m.get("elapsed", frozen.get("elapsed", 0))
        gh = int(m.get("goals_home", frozen.get("goals_home", 0)) or 0)
        ga = int(m.get("goals_away", frozen.get("goals_away", 0)) or 0)
        frozen["goals_home"] = gh
        frozen["goals_away"] = ga
        frozen["prematch_locked"] = True
        frozen["prediction_frozen"] = True
        if m.get("status_short") == "FT" and frozen.get("recommended_pick"):
            res_eval = evaluate_pick_against_score(
                frozen.get("recommended_pick"),
                frozen.get("home_team") or m.get("home_team"),
                frozen.get("away_team") or m.get("away_team"),
                gh,
                ga,
            )
            if res_eval in ("WON", "LOST"):
                frozen["pick_result"] = res_eval
                odd_v = float(frozen.get("bookmaker_odd") or 1.65)
                frozen["profit_units"] = round(odd_v - 1.0, 2) if res_eval == "WON" else -1.0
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
        "confidence_score": None,
        "stars": None,
        "top_3_safe_bets": [],
        "final_probabilities": None,
        "confidence_grade": None,
        "ai_reasoning": "Aucun pronostic d'avant-match n'avait été enregistré avant le coup d'envoi ; aucun pronostic n'est généré en cours de match.",
        "tactical_context": "",
        "home_absents": [],
        "away_absents": [],
        "home_lineup": [],
        "away_lineup": [],
    }


def _get_daily_9am_cycle_info(now_utc: datetime) -> Tuple[str, str]:
    """Retourne (cycle_key, cycle_date_iso) aligné sur la publication quotidienne de 09h00."""
    cycle_dt = now_utc
    if now_utc.hour < 8:
        cycle_dt = now_utc - timedelta(days=1)
    date_iso = cycle_dt.strftime("%Y-%m-%d")
    return f"{date_iso}_09h00", date_iso


def _compute_combos_for_legs(ns_payloads: List[Dict], legs_count: int) -> Dict[str, List[Dict]]:
    def _best_prob(pl: Dict) -> float:
        fp = pl.get("final_probabilities") or {}
        vals = [float(str(fp.get(k) or "0").replace("%", "") or 0.0) for k in ("1", "N", "2")]
        return max(vals + [0.0])

    conf_cands = []
    for pl in ns_payloads:
        odd = float(pl.get("bookmaker_odd") or 0.0)
        best_p = _best_prob(pl)
        is_high = pl.get("confidence_grade") in ("A+", "A") or best_p >= 58.0
        if is_high and 1.18 <= odd <= 1.90:
            g_bon = 30.0 if pl.get("confidence_grade") == "A+" else (18.0 if pl.get("confidence_grade") == "A" else 0.0)
            v_bon = 6.0 if 1.35 <= odd <= 1.85 else 0.0
            conf_cands.append({
                "fixture_id": pl.get("fixture_id"),
                "kickoff": pl.get("kickoff") or "",
                "match": f"{pl.get('home_team')} - {pl.get('away_team')}",
                "pick": pl.get("recommended_pick") or f"Victoire {pl.get('home_team')}",
                "odd": odd,
                "grade": pl.get("confidence_grade") or "A",
                "score": g_bon + best_p + v_bon,
            })
    conf_cands.sort(key=lambda x: x["score"], reverse=True)
    conf_legs = conf_cands[:legs_count]

    safe_legs = []
    for pl in ns_payloads:
        dc = ((pl.get("secondary_markets") or {}).get("double_chance") or {})
        dc1x = float((dc.get("1X") or {}).get("odd") or 1.25)
        dcx2 = float((dc.get("X2") or {}).get("odd") or 1.35)
        pick_home = dc1x <= dcx2
        chosen_odd = dc1x if pick_home else dcx2
        if 1.15 <= chosen_odd <= 1.75:
            safe_legs.append({
                "fixture_id": pl.get("fixture_id"),
                "kickoff": pl.get("kickoff") or "",
                "match": f"{pl.get('home_team')} - {pl.get('away_team')}",
                "pick": f"Double Chance {pl.get('home_team')} ou Nul" if pick_home else f"Double Chance Nul ou {pl.get('away_team')}",
                "odd": chosen_odd,
                "grade": pl.get("confidence_grade") or "A",
            })
    safe_legs = safe_legs[:legs_count]

    goals_legs = []
    for pl in ns_payloads:
        sec = pl.get("secondary_markets") or {}
        g_lines = sec.get("goals_lines") or {}
        if not g_lines:
            continue
        first_pt = sorted(g_lines.keys(), key=lambda x: float(x))[0]
        g_entry = g_lines.get(first_pt) or {}
        btts_y = (sec.get("btts") or {}).get("yes") or {}
        use_ov = float(g_entry.get("over_prob") or 55.0) >= float(btts_y.get("prob") or 54.0)
        goals_legs.append({
            "fixture_id": pl.get("fixture_id"),
            "kickoff": pl.get("kickoff") or "",
            "match": f"{pl.get('home_team')} - {pl.get('away_team')}",
            "pick": f"Plus de {first_pt} buts" if use_ov else "Les 2 équipes marquent : Oui",
            "odd": float(g_entry.get("over") or 1.78) if use_ov else float(btts_y.get("odd") or 1.75),
            "grade": pl.get("confidence_grade") or "B",
        })
    goals_legs = goals_legs[:legs_count]

    mix_legs = []
    for pl in ns_payloads:
        odd = float(pl.get("bookmaker_odd") or 1.80)
        if 1.55 <= odd <= 2.50:
            mix_legs.append({
                "fixture_id": pl.get("fixture_id"),
                "kickoff": pl.get("kickoff") or "",
                "match": f"{pl.get('home_team')} - {pl.get('away_team')}",
                "pick": pl.get("recommended_pick") or f"Victoire {pl.get('home_team')}",
                "odd": odd,
                "grade": pl.get("confidence_grade") or "B",
            })
    mix_legs = mix_legs[:legs_count]

    return {"conf": conf_legs, "safe": safe_legs, "goals": goals_legs, "mix": mix_legs}


def sync_daily_combos_to_supabase(existing_predictions: Dict[int, Dict], synced_payloads: List[Dict]) -> None:
    """Fige les 4 combinés quotidiens dans Supabase (-999998) une fois par cycle de 09h00."""
    now_utc = datetime.now(timezone.utc)
    cycle_key, cycle_date = _get_daily_9am_cycle_info(now_utc)
    prev_combos = existing_predictions.get(DAILY_COMBOS_FIXTURE_ID) or {}

    if prev_combos.get("cycle_key") == cycle_key and isinstance(prev_combos.get("by_legs"), dict):
        return

    ns_items = [p for p in synced_payloads if p.get("status_short") == "NS" and p.get("recommended_pick") and not ((p.get("no_bet_warning") or {}).get("is_trap"))]
    if not ns_items:
        return

    by_legs = {str(n): _compute_combos_for_legs(ns_items, n) for n in (2, 3, 4)}
    payload = {
        "system_combos": True,
        "league": "__SYSTEM_COMBOS__",
        "status_short": "SYS",
        "cycle_key": cycle_key,
        "cycle_date": cycle_date,
        "published_at_utc": now_utc.isoformat(),
        "by_legs": by_legs,
    }
    upsert_prediction_to_supabase(DAILY_COMBOS_FIXTURE_ID, "SYSTEM_DAILY_COMBOS", payload)


def fetch_existing_predictions_map() -> Dict[int, Dict]:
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


def _compute_market_performance_summary(all_payloads: List[Dict]) -> Dict[str, Dict]:
    """Calcule la réussite et le profit net par marché à partir des matchs FT évalués."""
    stats: Dict[str, Dict] = {}
    for pl in all_payloads:
        if pl.get("status_short") != "FT":
            continue
        res = pl.get("pick_result")
        if res not in ("WON", "LOST"):
            continue
        pick_low = str(pl.get("recommended_pick") or "").lower()
        if "double chance" in pick_low or " ou nul" in pick_low:
            mkt = "Double Chance"
        elif "buts" in pick_low or "over" in pick_low or "under" in pick_low:
            mkt = "Nombre de buts (FT)"
        elif "btts" in pick_low or "équipes marquent" in pick_low:
            mkt = "BTTS"
        elif pick_low.startswith("mt "):
            mkt = "Mi-Temps (HT)"
        else:
            mkt = "Issue du match (1N2)"

        entry = stats.setdefault(mkt, {"won": 0, "lost": 0, "profit_units": 0.0})
        odd = float(pl.get("bookmaker_odd") or 1.65)
        if res == "WON":
            entry["won"] += 1
            entry["profit_units"] = round(entry["profit_units"] + (odd - 1.0), 2)
        else:
            entry["lost"] += 1
            entry["profit_units"] = round(entry["profit_units"] - 1.0, 2)
    return stats


def save_api_quota_telemetry(existing_predictions: Dict[int, Dict], synced_count: int, all_payloads: Optional[List[Dict]] = None, calibration_metrics: Optional[Dict] = None) -> None:
    now_utc = datetime.now(timezone.utc)
    month_key = now_utc.strftime("%Y-%m")
    day_key = now_utc.strftime("%Y-%m-%d")
    prev_quota = existing_predictions.get(QUOTA_STATUS_FIXTURE_ID) or {}
    prev_month = prev_quota.get("month_key")
    prev_day = prev_quota.get("apifootball_day_key")

    prev_gemini_month = int(prev_quota.get("gemini_calls_month") or 0) if prev_month == month_key else 0
    prev_odds_month = int(prev_quota.get("odds_calls_month") or 0) if prev_month == month_key else 0
    prev_apifb_day = int(prev_quota.get("apifootball_calls_day") or 0) if prev_day == day_key else 0

    gemini_calls_month = prev_gemini_month + int(API_USAGE_STATS["gemini_calls"])
    odds_calls_month = prev_odds_month + int(API_USAGE_STATS["odds_api_calls"])
    apifb_calls_day = prev_apifb_day + int(API_FOOTBALL_QUOTA["used_this_run"])

    rem_raw = str(API_USAGE_STATS.get("odds_requests_remaining") or prev_quota.get("odds_requests_remaining") or "N/A")
    rem_int: Optional[int] = None
    try:
        if rem_raw.isdigit():
            rem_int = int(rem_raw)
    except Exception:
        rem_int = None

    apifb_rem_day = API_FOOTBALL_QUOTA["remaining_daily"]
    if apifb_rem_day is None and prev_day == day_key and prev_quota.get("apifootball_remaining_daily") is not None:
        apifb_rem_day = prev_quota.get("apifootball_remaining_daily")

    alerts: List[str] = []
    if GEMINI_QUOTA_EXHAUSTED:
        alerts.append("Quota Gemini épuisé (erreur 429 détectée)")
    elif gemini_calls_month >= 4500:
        alerts.append(f"Gemini : {gemini_calls_month}/5000 recherches gratuites consommées ce mois")

    if rem_int is not None and rem_int <= 2000:
        alerts.append(f"The Odds API : seulement {rem_int} crédits restants sur 20 000")
    elif odds_calls_month >= 18000:
        alerts.append(f"The Odds API : {odds_calls_month}/20 000 crédits estimés consommés")

    if API_FOOTBALL_KEY and apifb_rem_day is not None and int(apifb_rem_day) <= 500:
        alerts.append(f"API-Football : seulement {apifb_rem_day} requêtes restantes aujourd'hui sur 7 500")
    if API_FOOTBALL_QUOTA["last_error"]:
        alerts.append(f"API-Football : {API_FOOTBALL_QUOTA['last_error']}")

    telemetry_payload = {
        "system_telemetry": True,
        "league": "__SYSTEM_QUOTA__",
        "status_short": "SYS",
        "month_key": month_key,
        "last_run_utc": now_utc.isoformat(),
        "synced_matches": synced_count,
        "odds_monthly_limit": 20000,
        "odds_requests_remaining": rem_raw,
        "odds_calls_last_run": int(API_USAGE_STATS["odds_api_calls"]),
        "odds_calls_month": odds_calls_month,
        "odds_cache_hits": int(API_USAGE_STATS["odds_cache_hits"]),
        "gemini_monthly_budget_eur": 15,
        "gemini_free_search_limit": 5000,
        "gemini_calls_last_run": int(API_USAGE_STATS["gemini_calls"]),
        "gemini_calls_month": gemini_calls_month,
        "gemini_cache_hits": int(API_USAGE_STATS["gemini_cache_hits"]),
        "gemini_quota_exhausted": bool(GEMINI_QUOTA_EXHAUSTED),
        "apifootball_enabled": bool(API_FOOTBALL_KEY),
        "apifootball_day_key": day_key,
        "apifootball_daily_limit": 7500,
        "apifootball_used_this_run": int(API_FOOTBALL_QUOTA["used_this_run"]),
        "apifootball_calls_day": apifb_calls_day,
        "apifootball_remaining_daily": apifb_rem_day,
        "apifootball_limit_per_minute": API_FOOTBALL_QUOTA["limit_per_minute"],
        "apifootball_remaining_per_minute": API_FOOTBALL_QUOTA["remaining_per_minute"],
        "apifootball_matches_enriched": int(API_FOOTBALL_QUOTA["matches_enriched"]),
        "apifootball_last_error": API_FOOTBALL_QUOTA["last_error"],
        "alerts": alerts,
        "market_performance": _compute_market_performance_summary(all_payloads or []),
        "calibration_metrics": calibration_metrics or {},
        "clv_summary": (lambda pls: {
            "tracked_matches": len([x for x in pls if x.get("clv_pct") is not None]),
            "avg_clv_pct": round(sum(float(x.get("clv_pct") or 0.0) for x in pls if x.get("clv_pct") is not None) / max(1, len([x for x in pls if x.get("clv_pct") is not None])), 2),
        })(all_payloads or []),
        "force_odds_refresh_until": None,
    }
    if prev_quota.get("bilan_reset_at"):
        telemetry_payload["bilan_reset_at"] = prev_quota["bilan_reset_at"]
    upsert_prediction_to_supabase(QUOTA_STATUS_FIXTURE_ID, "SYSTEM_API_QUOTA", telemetry_payload)


def cleanup_unsupported_leagues_from_supabase() -> int:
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
            if fid is None or int(fid) in (QUOTA_STATUS_FIXTURE_ID, DAILY_COMBOS_FIXTURE_ID):
                continue
            pl = row.get("payload") or {}
            league_name = str(pl.get("league") or "").strip().lower()
            if not league_name:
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
        f"API_FOOTBALL_KEY={'OK' if API_FOOTBALL_KEY else 'ABSENTE'} | "
        f"MODEL={detected_model} | HAS_GENAI_SDK={HAS_GENAI_SDK} | SUPABASE={'OK' if SUPABASE_URL else 'ABSENT'}",
        flush=True,
    )
    removed = cleanup_unsupported_leagues_from_supabase()
    if removed:
        print(f"[Nettoyage] {removed} ancien(s) match(s) hors compétitions officielles supprimé(s).", flush=True)

    existing_predictions = fetch_existing_predictions_map()
    calibration_metrics = _compute_brier_calibration(existing_predictions)
    active_model_weight = float(calibration_metrics.get("active_model_weight") or 0.38)
    elo_ratings = _compute_team_elo_ratings(existing_predictions)
    adaptive_biases = _compute_adaptive_market_biases(existing_predictions)
    calibration_metrics["adaptive_market_biases"] = adaptive_biases
    calibration_metrics["elo_teams_tracked"] = len(elo_ratings)
    print(
        f"[Calibration Pro] Brier={calibration_metrics.get('brier_score')} "
        f"(n={calibration_metrics.get('sample_size')}) | poids modèle={active_model_weight} | "
        f"Elo équipes={len(elo_ratings)} | Biais actifs={adaptive_biases}",
        flush=True,
    )

    try:
        matches = fetch_all_matches(max_matches=400, existing_predictions=existing_predictions)
    except Exception as exc:
        print(f"[Erreur fetch_all_matches] {exc}", flush=True)
        return

    if not matches:
        print("[Info] Aucun match récupéré sur 48h.", flush=True)
        save_api_quota_telemetry(existing_predictions, 0, [], calibration_metrics)
        return

    synced = 0
    locked_live_or_ft = 0
    synced_payloads: List[Dict] = []
    for m in matches:
        try:
            fid = int(m["fixture_id"])
            label = f"{m['home_team']} vs {m['away_team']}"
            prev_payload = existing_predictions.get(fid)

            if m.get("status_short") in ("LIVE", "FT"):
                payload = build_frozen_live_or_ft_payload(m, prev_payload)
                locked_live_or_ft += 1
            else:
                payload = compute_basic_payload(m, model_weight=active_model_weight, elo_ratings=elo_ratings, market_biases=adaptive_biases)

            payload["fixture_id"] = fid
            if upsert_prediction_to_supabase(fid, label, payload):
                synced += 1
                synced_payloads.append(payload)
        except Exception as exc:
            print(f"[Erreur match {m.get('fixture_id')}] {exc}", flush=True)

    sync_daily_combos_to_supabase(existing_predictions, synced_payloads)
    save_api_quota_telemetry(existing_predictions, synced, synced_payloads, calibration_metrics)

    print(
        f"[Terminé] {synced}/{len(matches)} match(s) synchronisés en {round(time.time() - t0, 1)}s "
        f"({locked_live_or_ft} pronostic(s) d'avant-match figés LIVE/FT | "
        f"Gemini calls: {API_USAGE_STATS['gemini_calls']} [cache: {API_USAGE_STATS['gemini_cache_hits']}] | "
        f"Odds calls: {API_USAGE_STATS['odds_api_calls']} [cache: {API_USAGE_STATS['odds_cache_hits']}] | "
        f"API-Football calls: {API_FOOTBALL_QUOTA['used_this_run']} [+{API_FOOTBALL_QUOTA['matches_enriched']} 2.5])",
        flush=True,
    )


if __name__ == "__main__":
    main()
