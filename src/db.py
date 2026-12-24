import concurrent.futures
import duckdb
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "crash_reports_2023_2026.duckdb"
MAX_SAMPLE_ROWS = 200
MAX_OUTPUT_CHARS = 20_000
DB_QUERY_TIMEOUT_SECONDS = 30

# Shared across every Database instance so a slow query from one agent can't
# starve the others out of worker threads.
query_thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)

class Database:
    def __init__(self, db: str=DB_PATH):
        self.db = db
        self.conn = duckdb.connect(self.db, read_only=True)

    def sql_query(self, query: str, timeout: int = DB_QUERY_TIMEOUT_SECONDS):
        cursor = self.conn.cursor()  # fresh cursor per query so queries can overlap safely
        # Run the query on a worker thread so a runaway query can be cut off:
        # cursor.execute() itself has no timeout, so waiting on the future is
        # what actually enforces DB_QUERY_TIMEOUT_SECONDS.
        job = query_thread_pool.submit(lambda: cursor.execute(query).fetch_df())
        try:
            return job.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            cursor.interrupt()  # actually stop DuckDB from still running the query
            raise TimeoutError(f"Query took longer than {timeout} seconds")

data_connection = Database()