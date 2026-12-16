"""Fit and evaluate the proposed SMS classifier. Pilot never uses the final test."""
import argparse
import hashlib
import math
import random
import re
import resource
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix, f1_score, log_loss, precision_score, recall_score

from common import MANIFESTS, RESULTS, ROOT, read_csv, save_csv, save_json, sha256


def assess(y, probability):
    pred = (probability >= 0.5).astype(int)
    return dict(f1_spam=f1_score(y,pred,zero_division=0), macro_f1=f1_score(y,pred,average="macro"),
                precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),
                loss=log_loss(y,probability,labels=[0,1]),confusion=confusion_matrix(y,pred,labels=[0,1]).tolist())


WORD = re.compile(r"(?<![<&\w])[A-Za-z]{4,}(?![\w>;])")


def perturb(rows, kind, level, seed):
    """Swap two adjacent interior letters, or invert letter case, in a share of eligible words.
    Placeholders such as <URL>, HTML entities and numbers are never touched."""
    out, changed = [], 0
    for r in rows:
        rng = random.Random(f"{seed}|{kind}|{level}|{r['id']}")
        def edit(m):
            w = m.group()
            if rng.random() >= level:
                return w
            if kind == "case_inversion":
                return w.swapcase()
            i = rng.randrange(1, len(w) - 2)
            return w[:i] + w[i + 1] + w[i] + w[i + 2:]
        text = WORD.sub(edit, r["text"])
        changed += text != r["text"]
        out.append({**r, "text": text})
    return out, changed


def run(split, mode, pilot, diagnostics=False):
    if diagnostics and (pilot or split=="final"):
        raise ValueError("Diagnostics require a validation fold")
    cfg = yaml.safe_load((ROOT/"configs/protocol.yaml").read_text())
    settings = cfg["sms"]
    folder = MANIFESTS/"sms"
    partitions = {r["id"]:r["partition"] for r in read_csv(folder/"splits.csv")}
    base, real = read_csv(folder/"base.csv"),read_csv(folder/"real.csv")
    train = [r for r in base if partitions[r["id"]] not in ("test",split)]
    eval_set = [r for r in base if partitions[r["id"]] == ("test" if split=="final" else split)]
    if not pilot and cfg["model_status"] == "proposed_pending_instructor":
        raise ValueError("Record the instructor's model decision before the main coursework series.")
    if pilot:
        if split == "final" or mode != "base":
            raise ValueError("The technical pilot uses an internal fold and the base mode.")
        train,eval_set=train[:512],eval_set[:128]
    biggest = len(train)+len(real)+settings["synthetic_minimum"]
    if mode in ("real","combined","combined_small"):
        train.extend(real)
    if mode in ("synthetic","combined"):
        synthetic = read_csv(folder/f"synthetic_{split}.csv")
        if len(synthetic) != settings["synthetic_minimum"]:
            raise ValueError("Unexpected synthetic count")
        train.extend(synthetic)
    if mode in ("synthetic_small","combined_small"):
        # variant 3/4 of the assignment: generated data in the volume of the real addition
        synthetic = read_csv(folder/f"synthetic_small_{split}.csv")
        if len(synthetic) != len(real):
            raise ValueError("Unexpected small synthetic count")
        train.extend(synthetic)
    out = ROOT/"runs"/("sms_diagnostics" if diagnostics else "pilot-sms" if pilot else "sms")/split/mode
    out.mkdir(parents=True,exist_ok=True)
    t0 = time.perf_counter()
    features = FeatureUnion([("word",TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)),
                             ("char",TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),sublinear_tf=True))])
    X=features.fit_transform([r["text"] for r in train])
    Q=features.transform([r["text"] for r in eval_set])
    y=np.array([r["label"]=="spam" for r in train],dtype=int)
    truth=np.array([r["label"]=="spam" for r in eval_set],dtype=int)
    model=SGDClassifier(loss="log_loss",alpha=settings["alpha"],random_state=cfg["seed"],shuffle=False)
    batch=settings["batch"]
    steps = 12 if pilot else math.ceil(biggest/batch)*settings["passes_over_largest_mode"]
    curve=[];rng=np.random.default_rng(cfg["seed"])
    order=rng.permutation(len(y));cursor=0
    for step in range(1,steps+1):
        ids=order[cursor:cursor+batch]
        cursor+=len(ids)
        if cursor==len(y):
            order=rng.permutation(len(y));cursor=batch-len(ids)
            ids=np.concatenate([ids,order[:cursor]])
        if diagnostics:
            # First batch uses the same neutral probability for every message.
            prob = model.predict_proba(X[ids])[:,1] if step > 1 else np.full(len(ids), 0.5)
            batch_loss = log_loss(y[ids], prob, labels=[0,1])
        model.partial_fit(X[ids],y[ids],classes=[0,1])
        if diagnostics or step==1 or step%max(1,steps//6)==0 or step==steps:
            record=dict(step=step,epoch=step*batch/len(y),train_loss=log_loss(y,model.predict_proba(X),labels=[0,1]))
            if split!="final":
                val=assess(truth,model.predict_proba(Q)[:,1])
                record.update(val_loss=val["loss"],val_f1=val["f1_spam"])
            if diagnostics:
                record.update(batch_loss=batch_loss, generated_fraction=float(np.mean(ids >= len(y)-len(synthetic))) if mode not in ("base","real") else 0.)
            curve.append(record)
    if diagnostics:
        save_csv(out/"curve.csv",curve)
        return
    prob=model.predict_proba(Q)[:,1]
    measured=time.perf_counter()-t0
    joblib.dump((features,model),out/"model.joblib")
    save_csv(out/"predictions.csv",(dict(id=r["id"],group=r["group"],label=r["label"],p_spam=float(p))
                                    for r,p in zip(eval_set,prob,strict=True)))
    save_csv(out/"curve.csv",curve)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result=dict(task="sms",split=split,mode=mode,pilot=pilot,train_count=len(y),eval_count=len(truth),
                train_seconds=measured,process_peak_rss_bytes=rss if sys.platform=="darwin" else rss*1024,
                steps=steps,batch=batch,protocol_sha256=sha256(ROOT/"configs/protocol.yaml"),
                train_digest=hashlib.sha256("\n".join(r["id"]+" "+r["text"] for r in train).encode()).hexdigest(),
                **assess(truth,prob))
    if split=="final" and not pilot:
        for kind,levels in settings["robustness"].items():
            for level in levels:
                noisy,changed=perturb(eval_set,kind,level,cfg["seed"])
                p_noisy=model.predict_proba(features.transform([r["text"] for r in noisy]))[:,1]
                result[f"{kind}_{level}"]=dict(changed_messages=changed,messages=len(noisy),**assess(truth,p_noisy))
                save_csv(out/f"predictions_{kind}_{level}.csv",(dict(id=r["id"],group=r["group"],label=r["label"],p_spam=float(p))
                                    for r,p in zip(eval_set,p_noisy,strict=True)))
    save_json(out/"metrics.json",result)
    if pilot: save_json(RESULTS/"sms_pilot.json",result)
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=[f"fold{i}" for i in range(1,6)]+["final"],default="fold1")
    p.add_argument("--mode",choices=["base","real","synthetic_small","combined_small","synthetic","combined"],default="base")
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.split,args.mode,args.pilot)
