import pandas as pd, numpy as np, sys
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.precision", 3)
df, palm = pd.read_pickle("/tmp/audit_b_raw.pkl")
cols = sys.argv[1].split(",")
g = df.groupby(["sg", "split", "task"])
t = g[cols].median(); t.insert(0, "n", g.size())
print(t[(t.n >= 3)].to_string())
