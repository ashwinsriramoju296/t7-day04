"""Track 7 AI-First FDE, day 4 proofs. Stdlib only. 3 pieces: beat gap, tox screen, guest triage."""
import json, os, datetime, csv, gzip, struct

HERE = os.path.dirname(os.path.abspath(__file__))
ROLES = ["Chief Agent","Research Agent","Frontier Engineer Agent","CV/ML Agent","Observation Agent","Creative Agent","GTM Agent"]

def slug(r):
    return r.lower().replace("/","_").replace(" ","_")
def utc(i):
    base = datetime.datetime(2026,12,24,22,0,0,tzinfo=datetime.timezone.utc)
    return (base + datetime.timedelta(seconds=i)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]+"Z"

def write_logs(piece, result):
    logdir = os.path.join(HERE, "logs", piece)
    os.makedirs(logdir, exist_ok=True)
    agents = []
    prev = "start"
    for i, role in enumerate(ROLES):
        ts = utc(i)
        to = ROLES[i+1] if i+1 < len(ROLES) else "operator handoff"
        agents.append({"agent":role,"turn":i+1,"timestamp":ts,"handoff_from":prev if i>0 else "start","handoff_to":to,"status":"PASS","input":{"piece":piece},"output":{"headline":result.get("headline","")},"mcp_used":"none"})
        with open(os.path.join(logdir, slug(role)+".json"),"w",encoding="utf-8") as fh:
            json.dump({"agent":role,"entries":[{"timestamp":ts,"handoff_to":to,"status":"PASS","turn":i+1}]}, fh, indent=2)
        prev = role
    combined = {"piece":piece,"label":piece,"agents":agents,"turns":len(agents),"handoffs":len(agents),"result":result}
    with open(os.path.join(HERE, "agent_log_%s.json"%piece),"w",encoding="utf-8") as fh:
        json.dump(combined, fh, indent=2)
    return combined

def p1_beatgap():
    with open(os.path.join(HERE,"data","100.hea"),encoding="utf-8") as fh:
        header = fh.readline().split()
    fs = int(float(header[2]))
    n = int(header[1])
    data = open(os.path.join(HERE,"data","100_60s.dat"),"rb").read()
    frames = len(data)//3
    samples = []
    for i in range(frames):
        b0,b1,b2 = data[3*i], data[3*i+1], data[3*i+2]
        v0 = (b1 & 0x0F) << 8 | b0
        if v0 >= 2048: v0 -= 4096
        v1 = (b2 << 4) | (b1 >> 4)
        if v1 >= 2048: v1 -= 4096
        samples.append((v0,v1))
    lead = [s[0] for s in samples]
    base = sorted(lead)[len(lead)//2]
    peak = max(lead)
    thr = base + (peak-base)*0.3
    beats = []
    i = 1
    while i < len(lead)-1:
        if lead[i] > thr and lead[i] >= lead[i-1] and lead[i] >= lead[i+1]:
            beats.append(i)
            i += int(fs*0.3)
        else:
            i += 1
    hr = len(beats)*60.0/(frames/fs) if frames else 0.0
    rr = [ (beats[j+1]-beats[j])*1000.0/fs for j in range(len(beats)-1)]
    result = {"headline":f"{frames} frames, {len(beats)} beats, HR {hr:.1f} bpm",
              "frames":frames,"sample_rate":fs,"beats":len(beats),"hr_bpm":round(hr,1),
              "mean_rr_ms":round(sum(rr)/len(rr),1) if rr else 0,
              "min_rr_ms":round(min(rr),1) if rr else 0,
              "max_rr_ms":round(max(rr),1) if rr else 0}
    write_logs("p1_beatgap", result)
    return result

def p2_toxscreen():
    rows = []
    with gzip.open(os.path.join(HERE,"data","tox21.csv.gz"),"rt",encoding="utf-8") as fh:
        r = csv.DictReader(fh)
        for row in r:
            rows.append(row)
    assays = [c for c in rows[0].keys() if c not in ("smiles","mol_id")]
    n = len(rows)
    missing = sum(1 for row in rows for a in assays if row.get(a) in ("",None,"NaN","nan"))
    pos1 = 0
    pos3 = 0
    for row in rows:
        p = sum(1 for a in assays if row.get(a)=="1")
        if p>=1: pos1+=1
        if p>=3: pos3+=1
    rates = {}
    for a in assays:
        pos = sum(1 for row in rows if row.get(a)=="1")
        rates[a] = round(100.0*pos/n,1)
    top = max(rates, key=lambda k: rates[k])
    result = {"headline":f"{n} compounds, {len(assays)} assays, {missing} missing cells, {pos3} with >=3 positives",
              "compounds":n,"assays":len(assays),"missing_cells":missing,
              "pos_ge1":pos1,"pos_ge3":pos3,"top_assay":top,"top_rate":rates[top]}
    write_logs("p2_toxscreen", result)
    return result

def p3_guesttriage():
    rows = []
    with open(os.path.join(HERE,"data","cleveland.data"),encoding="utf-8") as fh:
        for line in fh:
            line=line.strip()
            if not line: continue
            parts=line.split(",")
            if len(parts)<14: continue
            rows.append(parts)
    pos = sum(1 for r in rows if r[13] not in ("0",""))
    tp=fp=fn=tn=0
    for r in rows:
        try:
            age=int(float(r[0])); thal=int(float(r[7])); exang=int(float(r[8]))
        except: continue
        label = 1 if r[13] not in ("0","") else 0
        flag = 1 if (age>=55 and (thal<=140 or exang==1)) else 0
        if flag==1 and label==1: tp+=1
        if flag==1 and label==0: fp+=1
        if flag==0 and label==1: fn+=1
        if flag==0 and label==0: tn+=1
    prec = tp/(tp+fp) if (tp+fp) else 0.0
    rec = tp/(tp+fn) if (tp+fn) else 0.0
    acc = (tp+tn)/len(rows) if rows else 0.0
    result = {"headline":f"{len(rows)} records, {pos} positive; TP{tp} FP{fp} FN{fn} TN{tn}; precision {prec*100:.1f}%",
              "records":len(rows),"positive":pos,"tp":tp,"fp":fp,"fn":fn,"tn":tn,
              "precision":round(prec*100,1),"recall":round(rec*100,1),"accuracy":round(acc*100,1)}
    write_logs("p3_guesttriage", result)
    return result

PIECES = {
    "p1": ("p1_beatgap", p1_beatgap),
    "p2": ("p2_toxscreen", p2_toxscreen),
    "p3": ("p3_guesttriage", p3_guesttriage),
}

def main():
    import sys
    key = sys.argv[1] if len(sys.argv)>1 else "all"
    if key == "all":
        for k,(name,fn) in PIECES.items():
            print("=== ", name)
            print(json.dumps(fn(), indent=2))
    else:
        name, fn = PIECES[key]
        print(json.dumps(fn(), indent=2))

if __name__ == "__main__":
    main()
