"""FAYAZ AI trainable, explainable 3-class logistic model.
Uses only Python standard library. Not an execution system or a profitability guarantee.
"""
import json, math, os, time, re

MODEL_DIR = os.getenv("FAYAZ_MODEL_DIR", "/tmp/fayaz_ai_models")
LEGACY_MODEL_PATH = os.getenv("FAYAZ_MODEL_PATH", "/tmp/fayaz_ai_model.json")

def _model_path(symbol=None):
    key = re.sub(r"[^A-Za-z0-9_-]", "_", str(symbol or "default"))[:80]
    return os.path.join(MODEL_DIR, key + ".json")
FEATURE_NAMES = ["ret1", "ret3", "ret6", "ema_gap", "rsi14", "range_pct", "volume_ratio"]

def _ema(values, period):
    if len(values) < period: return []
    k = 2.0 / (period + 1)
    v = sum(values[:period]) / period
    out = [None] * (period - 1) + [v]
    for x in values[period:]:
        v = x * k + v * (1-k); out.append(v)
    return out

def _features(rows, i):
    closes = [float(r[4]) for r in rows[:i+1]]
    if len(closes) < 30: return None
    c = closes[-1]
    if c <= 0: return None
    e9, e20 = _ema(closes, 9), _ema(closes, 20)
    if not e9 or not e20: return None
    changes = [closes[j]/closes[j-1]-1 for j in range(1,len(closes)) if closes[j-1]]
    if len(changes) < 20: return None
    gains = [max(x,0) for x in changes[-14:]]
    losses = [max(-x,0) for x in changes[-14:]]
    ag, al = sum(gains)/14, sum(losses)/14
    rsi = 100 if al == 0 else 100-100/(1+ag/al)
    recent = rows[max(0,i-19):i+1]
    hi=max(float(r[2]) for r in recent); lo=min(float(r[3]) for r in recent)
    vols=[max(0,float(r[5] or 0)) for r in recent]
    avgvol=sum(vols[:-1])/max(1,len(vols)-1)
    vr=vols[-1]/avgvol if avgvol>0 else 1.0
    return [
        max(-0.05,min(0.05,closes[-1]/closes[-2]-1)),
        max(-0.10,min(0.10,closes[-1]/closes[-4]-1)),
        max(-0.15,min(0.15,closes[-1]/closes[-7]-1)),
        max(-0.03,min(0.03,(e9[-1]-e20[-1])/c)),
        (rsi-50)/50,
        max(0,min(0.10,(hi-lo)/c)),
        max(0,min(5,vr))/5
    ]

def _softmax(z):
    m=max(z); ex=[math.exp(max(-40,min(40,x-m))) for x in z]; s=sum(ex)
    return [x/s for x in ex]

def _walk_forward_metrics(samples, horizon=3, epochs=35):
    """Three expanding-window chronological folds; each fold has a purge gap."""
    n=len(samples); folds=[]
    for fraction in (0.55,0.65,0.75):
        train_end=int(n*fraction)
        test_end=min(n,train_end+max(40,int(n*0.10)))
        trainset=samples[:train_end]
        testset=samples[min(n,train_end+horizon):test_end]
        if len(trainset)<100 or len(testset)<20:
            continue
        means=[sum(x[0][j] for x in trainset)/len(trainset) for j in range(len(FEATURE_NAMES))]
        stds=[]
        for j,m in enumerate(means):
            v=sum((x[0][j]-m)**2 for x in trainset)/len(trainset)
            stds.append(math.sqrt(v) or 1.0)
        def norm(f): return [(f[j]-means[j])/stds[j] for j in range(len(FEATURE_NAMES))]
        xs=[norm(x[0]) for x in trainset]; ys=[x[1] for x in trainset]
        counts=[ys.count(k) for k in range(3)]
        weights=[[0.0]*(len(FEATURE_NAMES)+1) for _ in range(3)]
        for _ in range(epochs):
            grads=[[0.0]*(len(FEATURE_NAMES)+1) for _ in range(3)]
            for x,y in zip(xs,ys):
                xx=[1.0]+x
                p=_softmax([sum(w*v for w,v in zip(row,xx)) for row in weights])
                sample_weight=len(ys)/(3*max(1,counts[y]))
                for k in range(3):
                    err=(p[k]-(1 if y==k else 0))*sample_weight
                    for j,v in enumerate(xx): grads[k][j]+=err*v
            for k in range(3):
                for j in range(len(weights[k])):
                    g=grads[k][j]/len(xs)+(0.002*weights[k][j] if j else 0)
                    weights[k][j]-=0.08*g
        actual=[0,0,0]; predicted=[0,0,0]; correct_by_class=[0,0,0]; correct=0
        for feat,label in testset:
            actual[label]+=1
            xx=[1.0]+norm(feat)
            p=_softmax([sum(w*v for w,v in zip(row,xx)) for row in weights])
            pred=max(range(3),key=lambda k:p[k]); predicted[pred]+=1
            if pred==label: correct+=1; correct_by_class[label]+=1
        accuracy=correct/len(testset)
        balanced=sum(correct_by_class[k]/max(1,actual[k]) for k in range(3))/3
        baseline=max(actual)/len(testset)
        folds.append({"train_rows":len(trainset),"test_rows":len(testset),
                      "accuracy":round(accuracy,4),"balanced_accuracy":round(balanced,4),
                      "baseline_accuracy":round(baseline,4)})
    if not folds:
        return {"folds":[],"accuracy":0.0,"balanced_accuracy":0.0,"baseline_accuracy":0.0}
    return {"folds":folds,
            "accuracy":round(sum(x["accuracy"] for x in folds)/len(folds),4),
            "balanced_accuracy":round(sum(x["balanced_accuracy"] for x in folds)/len(folds),4),
            "baseline_accuracy":round(sum(x["baseline_accuracy"] for x in folds)/len(folds),4)}

def train(rows, horizon=3, threshold=0.0005, epochs=320, symbol=None):
    samples=[]
    for i in range(35, len(rows)-horizon):
        f=_features(rows,i)
        if f is None: continue
        a=float(rows[i][4]); b=float(rows[i+horizon][4])
        if a<=0: continue
        ret=b/a-1
        label=2 if ret>threshold else 0 if ret < -threshold else 1
        samples.append((f,label))
    if len(samples)<150:
        raise ValueError("At least 150 labelled examples are required; load more historical candles.")
    # Chronological holdout with a purge gap: remove test labels whose forward-return windows overlap the training edge.
    cut=max(100,int(len(samples)*0.8))
    cut=min(cut,len(samples)-horizon-30)
    trainset=samples[:cut]
    testset=samples[cut+horizon:]
    means=[sum(x[0][j] for x in trainset)/len(trainset) for j in range(len(FEATURE_NAMES))]
    stds=[]
    for j,m in enumerate(means):
        v=sum((x[0][j]-m)**2 for x in trainset)/len(trainset)
        stds.append(math.sqrt(v) or 1.0)
    def norm(f): return [(f[j]-means[j])/stds[j] for j in range(len(f))]
    xs=[norm(x[0]) for x in trainset]; ys=[x[1] for x in trainset]
    counts=[ys.count(k) for k in range(3)]
    # Class-balanced, batch gradient descent for multinomial logistic regression.
    weights=[[0.0]*(len(FEATURE_NAMES)+1) for _ in range(3)]
    lr=0.08; reg=0.002
    for epoch in range(epochs):
        grads=[[0.0]*(len(FEATURE_NAMES)+1) for _ in range(3)]
        for x,y in zip(xs,ys):
            xx=[1.0]+x
            p=_softmax([sum(w*v for w,v in zip(row,xx)) for row in weights])
            sample_weight=len(ys)/(3*max(1,counts[y]))
            for k in range(3):
                err=(p[k]-(1 if y==k else 0))*sample_weight
                for j,v in enumerate(xx): grads[k][j]+=err*v
        for k in range(3):
            for j in range(len(weights[k])):
                g=grads[k][j]/len(xs)+(reg*weights[k][j] if j else 0)
                weights[k][j]-=lr*g
    correct=0; pred_counts=[0,0,0]; actual_counts=[0,0,0]; class_correct=[0,0,0]
    confusion=[[0,0,0] for _ in range(3)]
    for f,y in testset:
        actual_counts[y]+=1
        xx=[1.0]+norm(f); p=_softmax([sum(w*v for w,v in zip(row,xx)) for row in weights])
        pred=max(range(3),key=lambda k:p[k]); pred_counts[pred]+=1
        confusion[y][pred]+=1
        if pred==y: correct+=1; class_correct[y]+=1
    recalls=[class_correct[k]/max(1,actual_counts[k]) for k in range(3)]
    precisions=[confusion[k][k]/max(1,pred_counts[k]) for k in range(3)]
    baseline=max(actual_counts)/len(testset)
    accuracy=correct/len(testset)
    balanced=sum(recalls)/3
    walk_forward=_walk_forward_metrics(samples,horizon=horizon,epochs=min(epochs,35))
    low_edge=(accuracy<=baseline or balanced<0.40 or
              walk_forward["accuracy"]<=walk_forward["baseline_accuracy"] or
              walk_forward["balanced_accuracy"]<0.40)
    class_metrics={name:{'precision':round(precisions[k],4),'recall':round(recalls[k],4),'actual':actual_counts[k],'predicted':pred_counts[k]} for k,name in enumerate(('BEARISH','NEUTRAL','BULLISH'))}
    model={"version":"FAYAZ-ML-2","created_at":int(time.time()),"features":FEATURE_NAMES,
        "means":means,"stds":stds,"weights":weights,"classes":["BEARISH","NEUTRAL","BULLISH"],
        "horizon_candles":horizon,"label_threshold":threshold,"train_samples":len(trainset),
        "test_samples":len(testset),"class_counts":counts,"test_accuracy":accuracy,
        "balanced_accuracy":balanced,"baseline_accuracy":baseline,
        "test_class_counts":pred_counts,"actual_test_class_counts":actual_counts,
        "confusion_matrix":confusion,"class_metrics":class_metrics,
        "walk_forward":walk_forward,
        "purge_gap_candles":horizon,"low_edge":low_edge,"symbol":symbol or "default"}
    path=_model_path(symbol)
    os.makedirs(os.path.dirname(path) or ".",exist_ok=True)
    tmp=path+".tmp"
    with open(tmp,"w",encoding="utf-8") as f: json.dump(model,f)
    os.replace(tmp,path)
    return {k:model[k] for k in ("version","train_samples","test_samples","class_counts","test_class_counts","actual_test_class_counts","confusion_matrix","class_metrics","walk_forward","purge_gap_candles","low_edge","test_accuracy","balanced_accuracy","baseline_accuracy","created_at")}

def load_model(symbol=None):
    path=_model_path(symbol)
    try:
        with open(path,encoding="utf-8") as f: return json.load(f)
    except (OSError,ValueError):
        if symbol in (None, "NSE:NIFTY50-INDEX"):
            try:
                with open(LEGACY_MODEL_PATH,encoding="utf-8") as f: return json.load(f)
            except (OSError,ValueError): pass
        return None

def predict(rows, symbol=None):
    model=load_model(symbol)
    if not model: return {"available":False,"reason":"Model not trained yet"}
    f=_features(rows,len(rows)-1) if rows else None
    if f is None: return {"available":False,"reason":"Not enough candles for ML features"}
    x=[(f[j]-model["means"][j])/(model["stds"][j] or 1) for j in range(len(f))]
    xx=[1.0]+x
    p=_softmax([sum(w*v for w,v in zip(row,xx)) for row in model["weights"]])
    k=max(range(3),key=lambda z:p[z])
    return {"available":True,"model_version":model["version"],"prediction":model["classes"][k],
        "probabilities":{model["classes"][j]:round(p[j],4) for j in range(3)},
        "test_accuracy":round(model["test_accuracy"],4),"balanced_accuracy":round(model["balanced_accuracy"],4),"baseline_accuracy":round(model.get("baseline_accuracy",0),4),
        "walk_forward":model.get("walk_forward",{}),"low_edge":model.get("low_edge",True),
        "trained_at":model["created_at"],"horizon_candles":model["horizon_candles"]}
