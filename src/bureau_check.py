import duckdb
con = duckdb.connect("credit.duckdb")

q = """
SELECT 
    CASE WHEN n_bureau = 0 Then 'no_history' ELSE 'has_history' END as  grp,
    COUNT(*) AS customers,
    ROUND(100 * AVG(TARGET),2) AS default_pct  
FROM (
    SELECT a.SK_ID_CURR,
           a.TARGET,
           COUNT(b.SK_ID_BUREAU) AS n_bureau
    FROM application_train a
    LEFT JOIN bureau b
      ON a.SK_ID_CURR = b.SK_ID_CURR
    GROUP BY a.SK_ID_CURR, a.TARGET
) t

GROUP BY grp
"""
print(con.execute(q).df())