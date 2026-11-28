"""Read the traffic table with pq_min, check it against the footer, cache it. Usage: python3 load_check.py <parquet> <cache.pkl>"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pq_min
t = time.time()
df, meta = pq_min.read(sys.argv[1])
print(f"read in {time.time()-t:.1f}s; row groups {meta['row_groups']}")
for c in meta["cols"]:
    print(f"  {c['name']:28s} ptype {c['ptype']} optional {c['optional']} logical {c['logical']}")
ok = pq_min.check(df, meta)
print("ALL CHECKS", "PASSED" if ok else "FAILED")
print(df.dtypes)
print(df.head(5).to_string())
df.to_pickle(sys.argv[2])
