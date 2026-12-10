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
    press_note = f" Actual
