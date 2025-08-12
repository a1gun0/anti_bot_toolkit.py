#!/usr/bin/env python3
"""
Anti-Bot X Toolkit (defensivo)
--------------------------------
Analiza interacciones en X (Twitter) para puntuar cuentas sospechosas de ser bots
basado en señales de perfil, actividad y contenido repetitivo. Genera un ranking
para bloquear/mutar manualmente y un informe explicable.

Entrada esperada: un CSV con, idealmente, estas columnas (cabeceras flexibles):
- username (str)                      -> @handle sin "@"
- user_id (str/int)
- text (str)                          -> texto del reply/mention a analizar
- created_at (str, ISO-8601)          -> fecha del reply/mention
- author_created_at (str, ISO-8601)   -> fecha de creación de la cuenta
- followers_count (int)
- following_count (int)
- tweet_count (int)
- verified (bool/int 0/1)
- default_profile_image (bool/int)    -> True si usa el huevo/sin avatar real
- bio (str)                           -> descripción del perfil
- language (str)                      -> código de idioma

Si no tienes todos los campos, el script calcula con lo disponible (degrada con gracia).

Uso:
    python anti-bot-x-toolkit.py --csv interactions.csv --out outdir

Salida:
- outdir/suspicious_accounts.csv      -> ranking con puntuación y razones
- outdir/blocklist_usernames.txt      -> lista de @handles sospechosos (uno por línea)
- outdir/feature_summary.csv          -> resumen estadístico de features

Notas éticas/legales:
- Este script es para mitigación defensiva, auditoría y reporte. Respeta los TOS de X.
- Evita automatizar acciones en la plataforma; usa el resultado para bloquear manualmente.
"""

import argparse
import os
import sys
import math
from datetime import datetime, timezone
from collections import defaultdict, Counter

import numpy as np
import pandas as pd

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:
    TfidfVectorizer = None
    cosine_similarity = None

ISO_FORMATS = [
    "%Y-%m-%dT%H:%M:%S.%fZ",
    "%Y-%m-%dT%H:%M:%SZ",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
]


def parse_dt(s: str):
    if pd.isna(s):
        return None
    for fmt in ISO_FORMATS:
        try:
            return datetime.strptime(str(s), fmt).replace(tzinfo=timezone.utc)
        except Exception:
            continue
    # último intento con pandas
    try:
        dt = pd.to_datetime(s, utc=True)
        return dt.to_pydatetime()
    except Exception:
        return None


def safe_ratio(a: float, b: float) -> float:
    return float(a) / float(b) if b not in (0, 0.0, None) else 0.0


def shannon_entropy(proportions):
    # proportions: iterable de frecuencias normalizadas (suma=1)
    eps = 1e-12
    p = np.array(proportions, dtype=float)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    return float(-(p * np.log2(p + eps)).sum())


def normalize_score(x, lo, hi):
    if hi <= lo:
        return 0.0
    return max(0.0, min(1.0, (x - lo) / (hi - lo)))


def username_digit_tail_ratio(u: str) -> float:
    if not isinstance(u, str) or not u:
        return 0.0
    tail = 0
    for ch in reversed(u):
        if ch.isdigit():
            tail += 1
        else:
            break
    return tail / len(u)


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    now = datetime.now(timezone.utc)

    # Preprocesar fechas
    df["reply_dt"] = df.get("created_at").apply(parse_dt) if "created_at" in df.columns else None
    df["acct_dt"] = df.get("author_created_at").apply(parse_dt) if "author_created_at" in df.columns else None

    # Agrupar por usuario
    rows = []
    for user, g in df.groupby(df.get("username", pd.Series([None]*len(df)))):
        if pd.isna(user) or user is None:
            continue

        followers = int(g.get("followers_count", pd.Series([0])).iloc[0] or 0)
        following = int(g.get("following_count", pd.Series([0])).iloc[0] or 0)
        tweets_total = int(g.get("tweet_count", pd.Series([0])).iloc[0] or 0)
        verified = int(g.get("verified", pd.Series([0])).iloc[0] or 0)
        default_pfp = int(g.get("default_profile_image", pd.Series([0])).iloc[0] or 0)
        bio = str(g.get("bio", pd.Series([""])).iloc[0] or "")
        acct_dt = g.get("acct_dt", pd.Series([None])).iloc[0]

        acct_age_days = (now - acct_dt).days if isinstance(acct_dt, datetime) else None
        tweets_per_day = safe_ratio(tweets_total, max(1, acct_age_days or 0))
        follow_ratio = safe_ratio(followers, (following or 1))

        # Horas de actividad del usuario dentro del dataset
        hours = [dt.hour for dt in g.get("reply_dt", pd.Series([])).dropna().tolist() if isinstance(dt, datetime)]
        hour_counts = np.zeros(24, dtype=float)
        for h in hours:
            hour_counts[h] += 1
        total_msgs = hour_counts.sum()
        hour_entropy = shannon_entropy(hour_counts / total_msgs) if total_msgs > 0 else 0.0
        active_hours = int((hour_counts > 0).sum())

        # Métricas de contenido
        texts = [str(t) for t in g.get("text", pd.Series([""])).fillna("").tolist()]
        avg_len = float(np.mean([len(t) for t in texts])) if texts else 0.0
        url_ratio = np.mean([1.0 if "http://" in t or "https://" in t else 0.0 for t in texts]) if texts else 0.0
        hashtag_ratio = np.mean([min(t.count('#'), 5)/5.0 for t in texts]) if texts else 0.0
        mention_ratio = np.mean([min(t.count('@'), 5)/5.0 for t in texts]) if texts else 0.0

        # Similitud interna (repetición de plantillas)
        repetitiveness = None
        if TfidfVectorizer is not None and len(texts) >= 2:
            try:
                tfidf = TfidfVectorizer(min_df=1, max_df=0.9, ngram_range=(1, 2))
                mat = tfidf.fit_transform(texts)
                sim = cosine_similarity(mat)
                # promedio de similitud fuera de la diagonal
                n = sim.shape[0]
                repetitiveness = float((sim.sum() - np.trace(sim)) / max(1, n*(n-1)))
            except Exception:
                repetitiveness = None

        uname = str(user)
        uname_tail_ratio = username_digit_tail_ratio(uname)
        bio_len = len(bio)

        rows.append({
            "username": uname,
            "followers": followers,
            "following": following,
            "follow_ratio": follow_ratio,
            "tweets_total": tweets_total,
            "tweets_per_day": tweets_per_day,
            "verified": verified,
            "default_pfp": default_pfp,
            "acct_age_days": acct_age_days if acct_age_days is not None else -1,
            "avg_reply_len": avg_len,
            "url_ratio": url_ratio,
            "hashtag_ratio": hashtag_ratio,
            "mention_ratio": mention_ratio,
            "hour_entropy": hour_entropy,
            "active_hours": active_hours,
            "msgs_sampled": int(total_msgs),
            "repetitiveness": repetitiveness if repetitiveness is not None else -1,
            "uname_digit_tail_ratio": uname_tail_ratio,
            "bio_len": bio_len,
        })

    feat = pd.DataFrame(rows)
    if feat.empty:
        return feat

    # Rellenos
    for c in ["acct_age_days", "repetitiveness"]:
        if c in feat.columns:
            feat[c] = feat[c].replace({-1: np.nan})

    # Normalizaciones heurísticas (robustas)
    # Rango esperado para cada feature (lo-hi) enfocado a señales bot
    ranges = {
        "acct_age_days": (0, 365*3),          # cuentas muy jóvenes puntúan más
        "tweets_per_day": (0, 100),           # >50-100 es sospechoso
        "follow_ratio": (0, 10),              # ratios extremos son raros
        "default_pfp": (0, 1),
        "verified": (0, 1),
        "avg_reply_len": (0, 200),
        "url_ratio": (0, 1),
        "hashtag_ratio": (0, 1),
        "mention_ratio": (0, 1),
        "hour_entropy": (0, 4.58),            # máx ~log2(24)
        "active_hours": (0, 24),
        "repetitiveness": (0, 1),
        "uname_digit_tail_ratio": (0, 0.6),
        "bio_len": (0, 160),
    }

    def nz(x):
        return 0.0 if pd.isna(x) else float(x)

    # Score compuesto (0-1): mayor = más sospechoso
    scores = []
    reasons = []
    for _, r in feat.iterrows():
        rcs = {}
        # Señales "malas" (a mayor valor, peor)
        bad = {}
        bad["tweets_per_day"] = normalize_score(nz(r.get("tweets_per_day")), 10, 80)
        bad["url_ratio"] = normalize_score(nz(r.get("url_ratio")), 0.2, 0.8)
        bad["hashtag_ratio"] = normalize_score(nz(r.get("hashtag_ratio")), 0.2, 0.8)
        bad["mention_ratio"] = normalize_score(nz(r.get("mention_ratio")), 0.2, 0.8)
        bad["repetitiveness"] = normalize_score(nz(r.get("repetitiveness")), 0.3, 0.9)
        bad["uname_digit_tail_ratio"] = normalize_score(nz(r.get("uname_digit_tail_ratio")), 0.2, 0.6)

        # Señales inversas (a menor valor, peor) → invertimos
        acct_age = nz(r.get("acct_age_days"))
        bad["acct_young"] = 1.0 - normalize_score(acct_age, 30, 365*2)
        bio_len = nz(r.get("bio_len"))
        bad["thin_bio"] = 1.0 - normalize_score(bio_len, 20, 120)
        entropy = nz(r.get("hour_entropy"))
        bad["low_entropy"] = 1.0 - normalize_score(entropy, 2.0, 4.2)
        active_hours = nz(r.get("active_hours"))
        bad["too_many_hours"] = normalize_score(active_hours, 16, 24)  # activo casi todas las horas

        # Binarias
        bad["default_pfp"] = 1.0 if nz(r.get("default_pfp")) >= 1 else 0.0
        bad["unverified"] = 1.0 if nz(r.get("verified")) < 1 else 0.0

        # Pesos heurísticos (ajusta a tu gusto)
        weights = {
            "tweets_per_day": 0.12,
            "url_ratio": 0.08,
            "hashtag_ratio": 0.05,
            "mention_ratio": 0.05,
            "repetitiveness": 0.18,
            "uname_digit_tail_ratio": 0.08,
            "acct_young": 0.14,
            "thin_bio": 0.06,
            "low_entropy": 0.10,
            "too_many_hours": 0.06,
            "default_pfp": 0.05,
            "unverified": 0.03,
        }

        score = 0.0
        for k, v in bad.items():
            score += weights.get(k, 0.0) * v
            if v >= 0.6 and weights.get(k, 0.0) > 0:
                rcs[k] = round(v, 2)
        scores.append(min(1.0, max(0.0, score)))

        # razones compactas
        if not rcs:
            reasons.append("mixed-signals")
        else:
            tags = []
            tagmap = {
                "tweets_per_day": "alto_volumen",
                "url_ratio": "muchos_links",
                "hashtag_ratio": "muchos_hashtags",
                "mention_ratio": "exceso_menciones",
                "repetitiveness": "plantillas_repetidas",
                "uname_digit_tail_ratio": "usuario_numerico",
                "acct_young": "cuenta_joven",
                "thin_bio": "bio_escasa",
                "low_entropy": "horario_robotico",
                "too_many_hours": "activo_24h",
                "default_pfp": "sin_avatar",
                "unverified": "no_verificado",
            }
            for k in sorted(rcs.keys(), key=lambda x: -rcs[x]):
                tags.append(tagmap.get(k, k))
            reasons.append(";".join(tags[:5]))

    feat["bot_score"] = scores
    feat["reasons"] = reasons

    # Sugerencia de acción
    def suggest_action(s):
        if s >= 0.8:
            return "block"
        if s >= 0.6:
            return "mute"
        if s >= 0.45:
            return "monitor"
        return "ignore"

    feat["suggested_action"] = feat["bot_score"].apply(suggest_action)

    # Ordenar
    feat = feat.sort_values(["bot_score", "tweets_per_day", "repetitiveness"], ascending=[False, False, False])
    return feat


def summarize_features(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c not in ("username", "reasons", "suggested_action")]
    return df[cols].describe(include="all").transpose()


def main():
    p = argparse.ArgumentParser(description="Analiza cuentas para actividad tipo bot (defensivo)")
    p.add_argument("--csv", required=True, help="CSV de interacciones")
    p.add_argument("--out", dest="outdir", default="out", help="Directorio de salida")
    p.add_argument("--top", type=int, default=500, help="Máximo de sospechosos a exportar en blocklist")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    try:
        df = pd.read_csv(args.csv)
    except Exception as e:
        print(f"[x] No pude leer el CSV: {e}", file=sys.stderr)
        sys.exit(2)

    # Normalizar cabeceras comunes
    rename = {
        "screen_name": "username",
        "user": "username",
        "handle": "username",
        "created": "created_at",
        "account_created_at": "author_created_at",
        "followers": "followers_count",
        "friends_count": "following_count",
        "statuses_count": "tweet_count",
        "profile_image_default": "default_profile_image",
        "description": "bio",
        "lang": "language",
    }
    for k, v in rename.items():
        if k in df.columns and v not in df.columns:
            df = df.rename(columns={k: v})

    if "username" not in df.columns:
        print("[x] El CSV debe tener una columna 'username' (@handle).", file=sys.stderr)
        sys.exit(2)

    feat = compute_features(df)
    if feat.empty:
        print("[!] No se generaron features. ¿Hay datos suficientes?", file=sys.stderr)
        sys.exit(1)

    # Exportar resultados
    suspicious_path = os.path.join(args.outdir, "suspicious_accounts.csv")
    feat.to_csv(suspicious_path, index=False)

    summary = summarize_features(feat)
    summary_path = os.path.join(args.outdir, "feature_summary.csv")
    summary.to_csv(summary_path)

    # Blocklist: solo usernames
    blocklist = feat.loc[feat["suggested_action"] == "block", "username"].head(args.top)
    blocklist_path = os.path.join(args.outdir, "blocklist_usernames.txt")
    blocklist.to_csv(blocklist_path, index=False, header=False)

    print("[✓] Análisis completado")
    print(f"    - Ranking: {suspicious_path}")
    print(f"    - Resumen: {summary_path}")
    print(f"    - Blocklist (~top {len(blocklist)}): {blocklist_path}")


if __name__ == "__main__":
    main()
