"""19 Dec (Linux): per-row majority vote (2 of 3) across candidate CSVs; no majority -> first candidate. Aggregates only.
usage: python vote_build.py OUT T2_A,T2_B,T2_C T1_A,T1_B,T1_C"""
import csv, sys, collections
out, t2n, t1n = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(",")
L = lambda n: list(csv.reader(open(f"runs/cands/{n}.csv")))
base = L(t2n[0]); hdr, rows = base[0], base[1:]
C = {n: {r[0]: r for r in L(n)[1:]} for n in set(t2n + t1n)}
stat = collections.Counter()
for r in rows:
    names = t2n if r[1] == "recognition" else t1n
    v = [C[n][r[0]][2] for n in names]; top, k = collections.Counter(v).most_common(1)[0]
    new = top if k >= 2 else v[0]
    stat[(r[1], "all agree" if k == 3 else "majority" if k == 2 else "no majority")] += 1
    stat[(r[1], "changed vs first")] += new != v[0]; r[2] = new
csv.writer(open(f"runs/cands/{out}.csv", "w", newline="")).writerows([hdr] + rows)
for k in sorted(stat): print(k, stat[k])
