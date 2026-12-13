import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

MYSQL_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "admin",
    "database": "mobile_review_analytics",
}


def get_mysql_engine():
    url = (
        f"mysql+mysqlconnector://{MYSQL_CONFIG['user']}:{MYSQL_CONFIG['password']}"
        f"@{MYSQL_CONFIG['host']}:{MYSQL_CONFIG['port']}/{MYSQL_CONFIG['database']}"
    )
    return create_engine(url, pool_pre_ping=True)


def push_to_mysql(df: pd.DataFrame, table_name: str) -> bool:
    try:
        engine = get_mysql_engine()
        with engine.begin() as conn:
            df.to_sql(name=table_name, con=conn, if_exists="replace", index=False, chunksize=1000)
        print(f"[MySQL OK] Saved {len(df):,} rows to `{table_name}`.")
        return True
    except SQLAlchemyError as err:
        print(f"[MySQL Warning] Could not write `{table_name}`: {err}")
        return False


def read_from_mysql(table_name: str) -> pd.DataFrame | None:
    try:
        engine = get_mysql_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            return pd.read_sql(f"SELECT * FROM {table_name}", con=conn)
    except SQLAlchemyError as err:
        print(f"[MySQL Warning] Could not read `{table_name}`: {err}")
        return None
