# Anti-Bot X Toolkit

Herramienta defensiva para identificar y puntuar cuentas sospechosas de ser bots en X (Twitter) a partir de datos de interacción. Ideal para analistas, activistas y periodistas que quieran mitigar campañas de flooding digital y desinformación.

## Características
- Analiza un CSV con interacciones (replies, menciones, retuits).
- Calcula métricas de comportamiento y perfil: volumen de tweets, entropía horaria, repetición de plantillas, uso de links/hashtags, edad de la cuenta, avatar, etc.
- Genera un **bot score** (0–1) con razones explicables.
- Sugiere acción: `block`, `mute`, `monitor` o `ignore`.
- Exporta:
  - `suspicious_accounts.csv`: ranking detallado.
  - `feature_summary.csv`: resumen estadístico de señales.
  - `blocklist_usernames.txt`: lista de usuarios para bloqueo manual.

## Instalación
```bash
pip install pandas numpy scikit-learn
```

## Uso
1. Prepara un archivo CSV (`interactions.csv`) con columnas como:
   ```
   username,text,created_at,author_created_at,followers_count,following_count,tweet_count,verified,default_profile_image,bio
   ```
2. Ejecuta:
   ```bash
   python anti-bot-x-toolkit.py --csv interactions.csv --out out
   ```
3. Revisa la carpeta `out` para los resultados y realiza el bloqueo de forma manual.

## Notas éticas
- Uso estrictamente **defensivo** y de investigación.
- Cumplir siempre con los Términos de Servicio de X.
- No automatiza bloqueos; las acciones las realiza el usuario.

## Licencia
MIT License — Uso, modificación y distribución permitidos con fines éticos.
