"""Download the crash reports DuckDB database from Hugging Face Hub.

Run this once before starting the workflow:

    python get_database.py
"""

from huggingface_hub import hf_hub_download

REPO_ID = "pgovindu/crash-reports-duckdb"
FILENAME = "crash_reports_2023_2026.duckdb"


def main() -> None:
    path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME, repo_type="dataset", local_dir=".")
    print(f"Database downloaded to: {path}")


if __name__ == "__main__":
    main()
