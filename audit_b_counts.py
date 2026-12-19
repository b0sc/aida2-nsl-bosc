import os,pandas as pd
D=os.environ["NSL_DATA"]
t1=pd.read_csv(D+"/train_t1.csv");t2=pd.read_csv(D+"/train_t2.csv");te=pd.read_csv(D+"/test.csv")
p=sorted(set(t1.participant_id)|set(t2.participant_id)|set(te.participant_id));ix={q:i for i,q in enumerate(p)}
print("n signers",len(p))
for n,d in [("t1",t1),("t2",t2)]: print(n,d.participant_id.map(ix).value_counts().sort_index().to_dict())
for k,g in te.groupby("task_type"): print("test",k,g.participant_id.map(ix).value_counts().sort_index().to_dict())
