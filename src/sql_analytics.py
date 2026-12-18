"""Execute curated banking & credit risk SQL analytics suite."""

from __future__ import annotations

import re
import sqlite3

import pandas as pd

from src.config import DB_PATH, PROCESSED_DIR, RISK_SQL, ensure_directories


def parse_named_queries(sql_text: str) -> dict[str, str]:
    pattern = re.compile(r"--\s*\[QUERY:\s*([a-zA-Z0-9_]+)\s*\]")
    parts = pattern.split(sql_text)
    return {parts[i].strip(): parts[i + 1].strip() for i in range(1, len(parts), 2) if parts[i + 1].strip()}


def run_sql_analytics() -> dict[str, pd.DataFrame]:
    ensure_directories()
    queries = parse_named_queries(RISK_SQL.read_text(encoding="utf-8"))
    results: dict[str, pd.DataFrame] = {}
    with sqlite3.connect(DB_PATH) as conn:
        for name, query in queries.items():
            df = pd.read_sql_query(query, conn)
            df.to_csv(PROCESSED_DIR / f"sql_{name}.csv", index=False)
            results[name] = df
    return results


if __name__ == "__main__":
    for k, v in run_sql_analytics().items():
        print(f"=== {k} ({len(v)} rows) ===")
        print(v.head(3).to_string(index=False))
