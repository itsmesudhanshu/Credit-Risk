import duckdb
con = duckdb.connect("credit.duckdb")
tables = ["application_train", "bureau", "previous_application"]

for name in tables:
    con.execute(f"""CREATE OR REPLACE TABLE {name} AS 
                SELECT * FROM read_csv_auto('data/{name}.csv')
                """)
    n = con.execute(f" SELECT COUNT (*) FROM {name}").fetchone()[0]
    print(name, n)

rate = con.execute("SELECT AVG(TARGET) FROM application_train").fetchone()[0]
print ("Default rate : ", round(rate* 100 ,2 ),"%")

q = """
SELECT  a.SK_ID_CURR,
        a.TARGET,
        COUNT(b.SK_ID_BUREAU) AS n_bureau
FROM application_train a
LEFT JOIN bureau b
    ON a.SK_ID_CURR = b.SK_ID_CURR
GROUP BY a.SK_ID_CURR, a.TARGET
"""
df = con.execute(q).df()
print(df.head())
print(df["n_bureau"].describe())