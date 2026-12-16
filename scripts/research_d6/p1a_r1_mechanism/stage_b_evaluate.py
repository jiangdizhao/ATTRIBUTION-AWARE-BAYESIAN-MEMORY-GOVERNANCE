from __future__ import annotations
import argparse, json, os, sys, time
from collections import Counter, defaultdict
from pathlib import Path
os.environ.setdefault("CUDA_VISIBLE_DEVICES","")
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("MKL_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("NUMEXPR_NUM_THREADS","2")
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from common import group_weighted_product_ber, minimum_uniform_threshold_disagreement, read_csv, sha256_file, write_csv, write_json
ARMS=("A0","A1","A2","A3")
CONT=("A0","A1","A3")

def fnum(x): return None if x in ("",None) else float(x)
def inum(x): return None if x in ("",None) else int(x)
def cm(rows):
    tp=sum(int(r["y"]==1 and r["prediction"]==1) for r in rows)
    fn=sum(int(r["y"]==1 and r["prediction"]==0) for r in rows)
    fp=sum(int(r["y"]==0 and r["prediction"]==1) for r in rows)
    tn=sum(int(r["y"]==0 and r["prediction"]==0) for r in rows)
    tpr=tp/(tp+fn) if tp+fn else None
    tnr=tn/(tn+fp) if tn+fp else None
    fpr=fp/(fp+tn) if fp+tn else None
    fnr=fn/(fn+tp) if fn+tp else None
    ba=(tpr+tnr)/2 if tpr is not None and tnr is not None else None
    return dict(n=len(rows),tp=tp,tn=tn,fp=fp,fn=fn,fpr=fpr,fnr=fnr,ba=ba,ber=None if ba is None else 1-ba)

def rank_pairs(rows, score_key="score"):
    grouped=defaultdict(list)
    for r in rows:
        if r["y"] in (0,1) and r.get(score_key) is not None: grouped[r["product"]].append(r)
    out=[]
    for prod, rs in grouped.items():
        ps=[r for r in rs if r["y"]==1]; ns=[r for r in rs if r["y"]==0]
        for p in ps:
            for n in ns:
                if p["sample_key"]==n["sample_key"]: continue
                d=float(p[score_key])-float(n[score_key])
                out.append(dict(product=prod,positive_id=p["image_id"],negative_id=n["image_id"],
                    positive_group=p["sample_key"],negative_group=n["sample_key"],
                    score_difference=d,correct=int(d>0),tie=int(d==0)))
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source-root",required=True,type=Path)
    ap.add_argument("--output-dir",type=Path,default=Path("outputs/research_d6/p1a_r1_mechanism/run_20261216_03"))
    a=ap.parse_args(); src=a.source_root.resolve(); out=a.output_dir.resolve(); stage=out/"stage_a"; t0=time.perf_counter()
    sealp=stage/"stage_a_seal.json"
    if not sealp.is_file(): raise RuntimeError("Stage A seal missing; no label reads permitted")
    seal=json.loads(sealp.read_text(encoding="utf-8"))
    if seal.get("status")!="SEALED" or seal.get("future_labels_read") is not False: raise RuntimeError("invalid Stage A seal")
    for rel,h in seal["output_files"].items():
        p=out/rel
        if not p.is_file() or sha256_file(p)!=h: raise RuntimeError("sealed Stage A output hash mismatch: "+rel)
    # This is the first future-label access in this run, after all predictions are sealed.
    labelp=src/"outputs/research_d6/p1a_context/future_predictions_with_first_labels_private.csv"
    label_rows=read_csv(labelp)
    sel=[r for r in label_rows if r["protocol"]=="X" and r["representation"]=="RC_Diff" and float(r["lambda"])==1.0 and int(r["checkpoint"])==0]
    if len(sel)!=24 or len({r["image_id"] for r in sel})!=24: raise RuntimeError("future FIRST label support mismatch")
    labels={}
    for r in sel:
        state=r["attribute_state"]; expect={"present":"1","absent_assessable":"0","unobservable_or_uncertain":"","not_applicable":""}.get(state)
        if expect is None or r["y"].strip()!=expect: raise RuntimeError("four-state label join mismatch")
        labels[r["image_id"]]=dict(y=None if expect=="" else int(expect),state=state,product=r["product"],sample_key=r["sample_key"],view=r["view"])
    sc=Counter(v["state"] for v in labels.values())
    if sum(v["y"] is not None for v in labels.values())!=21: raise RuntimeError("expected 21 binary future labels")
    predcp={}; item_private=[]; curves=[]; products=[]; groups=[]
    for cp in range(13):
        rs=read_csv(stage/"future_checkpoints"/f"X_cp{cp:02d}.csv")
        rs=[r for r in rs if r["role"]=="future_eval_candidate"]
        if len(rs)!=96 or len({(r["arm"],r["image_id"]) for r in rs})!=96: raise RuntimeError(f"checkpoint {cp} identity mismatch")
        merged=[]; maps={}
        for r in rs:
            m=labels[r["image_id"]]
            if (r["product"],r["sample_key"],r["view"])!=(m["product"],m["sample_key"],m["view"]): raise RuntimeError("metadata join mismatch")
            x=dict(m,image_id=r["image_id"],arm=r["arm"],checkpoint=cp,prediction=int(r["prediction"]),
                   score=fnum(r["score"]),kind=r["output_kind"],neighbor=r["neighbor_image_id"],
                   neighbor_y=inum(r["neighbor_label"]),sim=fnum(r["cosine_similarity"]),
                   pos_anchors=int(r["positive_anchors_before"]),neg_anchors=int(r["negative_anchors_before"]))
            merged.append(x); maps[(r["arm"],r["image_id"])]=x
            if m["y"] is not None: item_private.append({**x})
        predcp[cp]=(merged,maps)
        binary=[r for r in merged if r["y"] is not None]
        b0={r["image_id"]:r["prediction"] for r in merged if r["arm"]=="A0"}
        for arm in ARMS:
            ar=[r for r in binary if r["arm"]==arm]
            c=cm(ar)
            # Historical A-I view-level product macro metrics; separate from group-weighted primary.
            pstats={}; apv=[]; aucv=[]; bav=[]
            for prod in sorted({r["product"] for r in ar}):
                pr=[r for r in ar if r["product"]==prod]; pc=cm(pr)
                apv0=auc0=None
                ys=np.asarray([r["y"] for r in pr],dtype=int)
                if len(np.unique(ys))==2 and arm in CONT:
                    ss=np.asarray([r["score"] for r in pr],dtype=float)
                    apv0=float(average_precision_score(ys,ss)); auc0=float(roc_auc_score(ys,ss))
                    apv.append(apv0); aucv.append(auc0)
                if pc["ba"] is not None: bav.append(pc["ba"])
                pstats[prod]=dict(**pc,ap=apv0,roc_auc=auc0,groups=len({r["sample_key"] for r in pr}))
            row_for_g=[dict(r,pred=r["prediction"]) for r in ar]
            gber,gprod=group_weighted_product_ber(row_for_g,"pred")
            repair=harm=0
            for r in ar:
                old=b0[r["image_id"]]==r["y"]; new=r["prediction"]==r["y"]
                repair+=int(not old and new); harm+=int(old and not new)
            used=[r for r in merged if r["arm"]==arm and r["kind"]=="one_nn_reuse"] if arm=="A2" else []
            curves.append(dict(checkpoint=cp,arm=arm,binary_views=len(ar),future_views=24,present=sc["present"],absent=sc["absent_assessable"],
                uncertain=sc["unobservable_or_uncertain"],not_applicable=sc["not_applicable"],**c,
                product_macro_ba=float(np.mean(bav)) if bav else None,product_macro_ber=1-float(np.mean(bav)) if bav else None,
                group_weighted_product_macro_ber=gber,ap_defined_products=len(apv),product_macro_ap=float(np.mean(apv)) if apv else None,
                auc_defined_products=len(aucv),product_macro_roc_auc=float(np.mean(aucv)) if aucv else None,
                repair_vs_a0=repair,harm_vs_a0=harm,net_correct_vs_a0=repair-harm,
                a2_reuse_views=len(used),a2_neighbor_positive=sum(int(r["neighbor_y"]==1) for r in used),
                a2_neighbor_negative=sum(int(r["neighbor_y"]==0) for r in used)))
            for prod,ms in pstats.items():
                pr=[r for r in ar if r["product"]==prod]
                base={r["image_id"]:r["prediction"] for r in merged if r["arm"]=="A0" and r["product"]==prod and r["y"] is not None}
                rp=hp=0
                for r in pr:
                    old=base[r["image_id"]]==r["y"]; new=r["prediction"]==r["y"]
                    rp+=int(not old and new); hp+=int(old and not new)
                products.append(dict(checkpoint=cp,arm=arm,product=prod,**ms,
                    group_weighted_ber=gprod[prod]["ber_group_weighted"],repair_vs_a0=rp,harm_vs_a0=hp))
            for key in sorted({(r["product"],r["sample_key"]) for r in ar}):
                gr=[r for r in ar if (r["product"],r["sample_key"])==key]
                base={r["image_id"]:r["prediction"] for r in merged if r["arm"]=="A0" and (r["product"],r["sample_key"])==key and r["y"] is not None}
                rp=hp=0
                for r in gr:
                    old=base[r["image_id"]]==r["y"]; new=r["prediction"]==r["y"]
                    rp+=int(not old and new); hp+=int(old and not new)
                groups.append(dict(checkpoint=cp,arm=arm,product=key[0],sample_key=key[1],binary_views=len(gr),
                    present=sum(r["y"]==1 for r in gr),absent=sum(r["y"]==0 for r in gr),
                    repair_vs_a0=rp,harm_vs_a0=hp,changed_vs_a0=sum(r["prediction"]!=base[r["image_id"]] for r in gr)))
    # Per-view paired correctness: only same future views, once per checkpoint.
    paired=[]
    for cp in range(13):
        _,m=predcp[cp]
        for other in ("A1","A2","A3"):
            for iid,lab in labels.items():
                if lab["y"] is None: continue
                a0=m[("A0",iid)]; c=m[(other,iid)]
                paired.append(dict(checkpoint=cp,comparison=f"{other}-vs-A0",image_id=iid,product=lab["product"],
                    sample_key=lab["sample_key"],y=lab["y"],a0_prediction=a0["prediction"],
                    candidate_prediction=c["prediction"],a0_correct=int(a0["prediction"]==lab["y"]),
                    candidate_correct=int(c["prediction"]==lab["y"]),
                    correctness_delta=int(c["prediction"]==lab["y"])-int(a0["prediction"]==lab["y"])))
            for other in ("A1","A2"):
                a3=m[("A3",iid)] if False else None
                for iid,lab in labels.items():
                    if lab["y"] is None: continue
                    a3=m[("A3",iid)]; oth=m[(other,iid)]
                    paired.append(dict(checkpoint=cp,comparison=f"A3-vs-{other}",image_id=iid,product=lab["product"],
                        sample_key=lab["sample_key"],y=lab["y"],a0_prediction=oth["prediction"],
                        candidate_prediction=a3["prediction"],a0_correct=int(oth["prediction"]==lab["y"]),
                        candidate_correct=int(a3["prediction"]==lab["y"]),
                        correctness_delta=int(a3["prediction"]==lab["y"])-int(oth["prediction"]==lab["y"])))
    # Per event query correctness; labels are available to this evaluator only.
    queryrows=[]
    for ev in read_csv(stage/"feedback_state_private.csv"):
        y={"present":1,"absent_assessable":0}.get(ev["label_state"])
        if y is None: continue
        qr=read_csv(stage/"pre_reveal"/f"X_event{int(ev['event_index']):02d}_pre_reveal.csv")
        for r in qr:
            if r["role"]=="feedback_query_pre_reveal":
                queryrows.append(dict(event_index=int(ev["event_index"]),event_id=ev["event_id"],image_id=ev["image_id"],
                    product=r["product"],sample_key=r["sample_key"],label_state=ev["label_state"],y=y,arm=r["arm"],
                    score=fnum(r["score"]),prediction=int(r["prediction"]),correct=int(int(r["prediction"])==y)))
    # Event-wise future decision transitions and rank transitions after labels are joined.
    eventfx=[]; eventrank=[]
    for cp in range(1,13):
        prev,pred=predcp[cp-1][1],predcp[cp][1]
        for arm in ARMS:
            c=Counter(); flips=0
            for iid,lab in labels.items():
                x0=prev[(arm,iid)]["prediction"]; x1=pred[(arm,iid)]["prediction"]
                if x0!=x1:
                    flips+=1; y=lab["y"]
                    typ={(0,1,1):"FN_to_TP",(0,1,0):"TN_to_FP",(1,0,0):"FP_to_TN",(1,0,1):"TP_to_FN"}.get((x0,x1,y),"unknown_flip")
                    c[typ]+=1
            eventfx.append(dict(event_index=cp,arm=arm,decision_flips=flips,
                FN_to_TP=c["FN_to_TP"],TN_to_FP=c["TN_to_FP"],FP_to_TN=c["FP_to_TN"],TP_to_FN=c["TP_to_FN"],unknown_flip=c["unknown_flip"]))
        for arm in CONT:
            def rows_at(m): return [dict(lab,image_id=iid,score=float(m[(arm,iid)]["score"])) for iid,lab in labels.items() if lab["y"] is not None]
            p0={(p["positive_id"],p["negative_id"]):p for p in rank_pairs(rows_at(prev))}
            p1={(p["positive_id"],p["negative_id"]):p for p in rank_pairs(rows_at(pred))}
            keys=set(p0)&set(p1)
            eventrank.append(dict(event_index=cp,arm=arm,pairs=len(keys),
                direction_flips=sum((p0[k]["score_difference"]>0)!=(p1[k]["score_difference"]>0) for k in keys),
                improved=sum(p0[k]["score_difference"]<=0 and p1[k]["score_difference"]>0 for k in keys),
                harmed=sum(p0[k]["score_difference"]>0 and p1[k]["score_difference"]<=0 for k in keys)))
    # Load frozen weights and representation only after Stage A; labels are already evaluator-side here.
    with np.load(src/"outputs/research_d6/p1a_context/representations.npz",allow_pickle=False) as z: raw=np.asarray(z["RC_Diff"],dtype=np.float64)
    index=read_csv(src/"outputs/research_d6/p1a_context/representation_index.csv"); idix={r["image_id"]:i for i,r in enumerate(index)}
    fit=read_csv(src/"outputs/research_d6/p1a_context/dfit_label_use_private.csv")
    fitids=[r["image_id"] for r in fit if r["state_binary"].strip() in ("0","1")]
    fi=np.asarray([idix[i] for i in fitids]); mean=raw[fi].mean(0); scale=raw[fi].std(0); scale[scale<1e-12]=1
    xx=(raw-mean)/scale
    with np.load(stage/"a1_a3_state_history_private.npz",allow_pickle=False) as z:
        ws=np.asarray(z["a3_w_by_checkpoint"]); a1b=np.asarray(z["a1_intercept_by_checkpoint"])
    decomp=[]; decomp_private=[]; param=[]
    for cp in range(13):
        dw=ws[cp,:-1]-ws[0,:-1]; db=float(ws[cp,-1]-ws[0,-1]); vals=[]
        for iid,lab in labels.items():
            ds=float(xx[idix[iid]]@dw+db)
            observed=float(predcp[cp][1][("A3",iid)]["score"])-float(predcp[0][1][("A0",iid)]["score"])
            if abs(ds-observed)>1e-8: raise RuntimeError("A3 score decomposition mismatch")
            vals.append((ds,lab))
            decomp_private.append(dict(checkpoint=cp,image_id=iid,product=lab["product"],sample_key=lab["sample_key"],
                y=lab["y"],state=lab["state"],delta_s=ds,delta_w_l2=float(np.linalg.norm(dw)),delta_b=db))
        for subset,fn in [("all",lambda l:True),("present",lambda l:l["state"]=="present"),
                          ("absent",lambda l:l["state"]=="absent_assessable"),("unknown",lambda l:l["y"] is None)]:
            v=np.asarray([x for x,l in vals if fn(l)],float)
            decomp.append(dict(checkpoint=cp,arm="A3",subset=subset,n=len(v),
                mean=float(v.mean()) if len(v) else None,sd=float(v.std()) if len(v) else None,
                median=float(np.median(v)) if len(v) else None,min=float(v.min()) if len(v) else None,
                max=float(v.max()) if len(v) else None,delta_w_l2=float(np.linalg.norm(dw)),delta_b=db))
            a1ds=float(a1b[cp]-a1b[0])
            nsubset=sum(1 for _,lab in vals if fn(lab))
            decomp.append(dict(checkpoint=cp,arm="A1",subset=subset,n=nsubset,
                mean=a1ds if nsubset else None,sd=0.0 if nsubset else None,median=a1ds if nsubset else None,
                min=a1ds if nsubset else None,max=a1ds if nsubset else None,delta_w_l2=0.0,delta_b=a1ds))
        param.extend([dict(checkpoint=cp,arm="A1",delta_w_l2=0,delta_b=float(a1b[cp]-a1b[0])),
                      dict(checkpoint=cp,arm="A3",delta_w_l2=float(np.linalg.norm(dw)),delta_b=db)])
    finalmap=predcp[12][1]
    thresh=minimum_uniform_threshold_disagreement([float(finalmap[("A0",i)]["score"]) for i in labels],
        [int(finalmap[("A3",i)]["prediction"]) for i in labels])
    threshold_items=[]
    for k,iid in enumerate(labels):
        a3p=int(finalmap[("A3",iid)]["prediction"]); tp=int(thresh["threshold_predictions"][k]); lab=labels[iid]
        if a3p!=tp: threshold_items.append(dict(image_id=iid,product=lab["product"],sample_key=lab["sample_key"],
            state=lab["state"],y=lab["y"],a3_prediction=a3p,threshold_prediction=tp,
            direction="A3_pos_threshold_neg" if a3p else "A3_neg_threshold_pos"))
    # Cross-group positive-negative ranking; no view pairs within the same registered group.
    rankpriv=[]; ranksum=[]
    for cp in (0,12):
        m=predcp[cp][1]
        for arm in CONT:
            rs=[dict(lab,image_id=iid,score=float(m[(arm,iid)]["score"])) for iid,lab in labels.items() if lab["y"] is not None]
            ps=rank_pairs(rs)
            rankpriv.extend([dict(checkpoint=cp,arm=arm,**p) for p in ps])
            for prod in sorted({p["product"] for p in ps}):
                z=[p for p in ps if p["product"]==prod]; ds=[p["score_difference"] for p in z]
                ranksum.append(dict(checkpoint=cp,arm=arm,product=prod,pairs=len(z),
                    mean_pos_minus_neg=float(np.mean(ds)),median_pos_minus_neg=float(np.median(ds)),
                    correct=sum(d>0 for d in ds),incorrect=sum(d<0 for d in ds),ties=sum(d==0 for d in ds)))
    # Read archived A-I curve only after independent prediction sealing, as a score-only reproducibility check.
    old=read_csv(src/"outputs/research_d6/p1a_context/learning_curves.csv")
    oldmap={(int(r["checkpoint"]),float(r["lambda"])):r for r in old if r["protocol"]=="X" and r["representation"]=="RC_Diff"}
    legacy=[]
    for cp in (0,12):
        new=next(r for r in curves if r["checkpoint"]==cp and r["arm"]=="A3"); oldr=oldmap[(cp,1.0)]
        legacy.append(dict(checkpoint=cp,ba_new=new["product_macro_ba"],ba_old=float(oldr["macro_product_ba"]),
            ap_new=new["product_macro_ap"],ap_old=float(oldr["macro_product_ap"])))
        if abs(legacy[-1]["ba_new"]-legacy[-1]["ba_old"])>1e-12 or abs(legacy[-1]["ap_new"]-legacy[-1]["ap_old"])>1e-12:
            raise RuntimeError("A3 legacy metrics do not reproduce archived A-I")
    c12={r["arm"]:r for r in curves if r["checkpoint"]==12}
    primary={"endpoint":"group-weighted product-macro BER(A2)-BER(A3), X/cp12",
             "difference":c12["A2"]["group_weighted_product_macro_ber"]-c12["A3"]["group_weighted_product_macro_ber"],
             "BER_A2":c12["A2"]["group_weighted_product_macro_ber"],"BER_A3":c12["A3"]["group_weighted_product_macro_ber"],
             "interpretation":"positive favors A3; development descriptive only"}
    coverage=[]
    for cp in range(13):
        rs=[r for r in predcp[cp][0] if r["arm"]=="A2"]; use=[r for r in rs if r["kind"]=="one_nn_reuse"]
        coverage.append(dict(checkpoint=cp,future_views=len(rs),reused=len(use),coverage=len(use)/len(rs),
            nearest_positive=sum(r["neighbor_y"]==1 for r in use),nearest_negative=sum(r["neighbor_y"]==0 for r in use),
            fallback=len(rs)-len(use),available_positive=max(r["pos_anchors"] for r in rs),
            available_negative=max(r["neg_anchors"] for r in rs)))
    transitions={}
    for arm in ARMS:
        c=Counter()
        for iid,lab in labels.items():
            b=predcp[0][1][("A0",iid)]["prediction"]; n=finalmap[(arm,iid)]["prediction"]; y=lab["y"]
            typ={(0,1,1):"FN_to_TP",(0,1,0):"TN_to_FP",(1,0,0):"FP_to_TN",(1,0,1):"TP_to_FN"}.get((b,n,y))
            if typ: c[typ]+=1
        transitions[arm]=dict(c)
    paircmp={}
    for other in ("A1","A2"):
        c=Counter()
        for iid,lab in labels.items():
            if lab["y"] is None: continue
            a=int(finalmap[("A3",iid)]["prediction"]==lab["y"]); b=int(finalmap[(other,iid)]["prediction"]==lab["y"])
            if a>b:c["A3_only_correct"]+=1
            elif b>a:c[f"{other}_only_correct"]+=1
            else:c["same_correctness"]+=1
        paircmp[f"A3_vs_{other}"]=dict(c)
    query=read_csv(stage/"feedback_state_private.csv"); qsummary={}
    for arm in ARMS:
        rr=[]
        for e in query:
            y={"present":1,"absent_assessable":0}.get(e["label_state"])
            if y is None: continue
            qs=read_csv(stage/"pre_reveal"/f"X_event{int(e['event_index']):02d}_pre_reveal.csv")
            r=next(x for x in qs if x["arm"]==arm and x["role"]=="feedback_query_pre_reveal")
            rr.append(int(r["prediction"])==y)
        qsummary[arm]=dict(n=len(rr),correct=sum(rr),accuracy=float(np.mean(rr)) if rr else None)
    aggregate=dict(schema="lp.p1a.r1.aggregate.v1",status="COMPLETE_DEV",run_id=out.name,
        analysis_lock_sha256=seal["analysis_lock_sha256"],source_commit="56056fac6c95dc6c416635c13c4f545941cf5d95",
        protocol="X_primary",feature="DINOv2 frozen RC-Diff",
        support=dict(dfit_rows=54,dfit_binary=52,feedback_events=12,feedback_binary=12,
            feedback_present=7,feedback_absent=5,future_views=24,future_binary=21,
            future_groups=len({(x["product"],x["sample_key"]) for x in labels.values()}),
            future_products=len({x["product"] for x in labels.values()}),future_states=dict(sc)),
        primary_endpoint=primary,checkpoint12={arm:{k:c12[arm][k] for k in (
            "group_weighted_product_macro_ber","product_macro_ba","product_macro_ber","fpr","fnr","tp","tn","fp","fn",
            "product_macro_ap","product_macro_roc_auc","repair_vs_a0","harm_vs_a0","net_correct_vs_a0")}
            for arm in ARMS},
        a2_coverage=coverage,final_transition_types_vs_a0=transitions,paired_correctness=paircmp,
        uniform_f0_threshold=dict(minimum_disagreement_24=thresh["minimum_disagreement"],threshold=thresh["threshold"],
            A3_pos_threshold_neg=thresh["a3_positive_threshold_negative"],A3_neg_threshold_pos=thresh["a3_negative_threshold_positive"],
            label_supported_mismatches=len(threshold_items),diagnostic_only=True),
        final_parameters=dict(A1_delta_w_l2=0,A1_delta_b=param[24]["delta_b"],
            A3_delta_w_l2=param[25]["delta_w_l2"],A3_delta_b=param[25]["delta_b"]),
        legacy_a_i_cp0_cp12=legacy,query_pre_reveal_accuracy=qsummary,
        claims=dict(independent_confirmation=False,annotation_savings=False,active_query_efficiency=False,significance=False),
        point_status="pending scoped P3 cache check",W_status="NOT_RUN")
    priv=out/"evaluation_private"; priv.mkdir(exist_ok=True)
    write_csv(priv/"item_predictions_private.csv",item_private,["checkpoint","arm","image_id","product","sample_key","view","y","state","prediction","score","kind","neighbor","neighbor_y","sim"])
    write_csv(priv/"paired_correctness_private.csv",paired,["checkpoint","comparison","image_id","product","sample_key","y","a0_prediction","candidate_prediction","a0_correct","candidate_correct","correctness_delta"])
    write_csv(priv/"registered_group_metrics_private.csv",groups,["checkpoint","arm","product","sample_key","binary_views","present","absent","repair_vs_a0","harm_vs_a0","changed_vs_a0"])
    write_csv(priv/"query_pre_reveal_accuracy_private.csv",queryrows,["event_index","event_id","image_id","product","sample_key","label_state","y","arm","score","prediction","correct"])
    write_csv(priv/"score_decomposition_private.csv",decomp_private,["checkpoint","image_id","product","sample_key","y","state","delta_s","delta_w_l2","delta_b"])
    write_csv(priv/"rank_pairs_private.csv",rankpriv,["checkpoint","arm","product","positive_id","negative_id","positive_group","negative_group","score_difference","correct","tie"])
    write_csv(priv/"threshold_disagreements_private.csv",threshold_items,["image_id","product","sample_key","state","y","a3_prediction","threshold_prediction","direction"])
    write_csv(out/"learning_curves.csv",curves,["checkpoint","arm","binary_views","future_views","present","absent","uncertain","not_applicable","n","tp","tn","fp","fn","fpr","fnr","ba","ber","product_macro_ba","product_macro_ber","group_weighted_product_macro_ber","ap_defined_products","product_macro_ap","auc_defined_products","product_macro_roc_auc","repair_vs_a0","harm_vs_a0","net_correct_vs_a0","a2_reuse_views","a2_neighbor_positive","a2_neighbor_negative"])
    write_csv(out/"product_metrics.csv",products,["checkpoint","arm","product","n","tp","tn","fp","fn","fpr","fnr","ba","ber","ap","roc_auc","group_weighted_ber","repair_vs_a0","harm_vs_a0"])
    write_csv(out/"event_effects.csv",eventfx,["event_index","arm","decision_flips","FN_to_TP","TN_to_FP","FP_to_TN","TP_to_FN","unknown_flip"])
    write_csv(out/"event_rank_changes.csv",eventrank,["event_index","arm","pairs","direction_flips","improved","harmed"])
    write_csv(out/"parameter_changes.csv",param,["checkpoint","arm","delta_w_l2","delta_b"])
    write_csv(out/"score_decomposition_aggregate.csv",decomp,["checkpoint","arm","subset","n","mean","sd","median","min","max","delta_w_l2","delta_b"])
    write_csv(out/"positive_negative_rank_summary.csv",ranksum,["checkpoint","arm","product","pairs","mean_pos_minus_neg","median_pos_minus_neg","correct","incorrect","ties"])
    write_json(out/"AGGREGATE_RESULTS.json",aggregate)
    receipt=dict(evaluator_runtime_seconds=time.perf_counter()-t0,stage_a_seal_sha256=sha256_file(sealp),
        future_label_source_sha256=sha256_file(labelp),future_label_rows=24,future_label_access_after_seal=True,cpu_only=True,gpu_used=False)
    write_json(out/"evaluator_receipt.json",receipt)
    print(json.dumps(dict(primary=primary,checkpoint12=aggregate["checkpoint12"],a2_coverage=coverage[-1],
        threshold=aggregate["uniform_f0_threshold"],legacy=legacy,receipt=receipt),ensure_ascii=False,indent=2))
if __name__=="__main__": main()
