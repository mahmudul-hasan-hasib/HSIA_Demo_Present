import json, math, argparse, sys
from pathlib import Path

def load_jsonl(p):
    rows=[]
    for line in Path(p).read_text(encoding="utf-8").splitlines():
        line=line.strip()
        if line: rows.append(json.loads(line))
    return rows

def main():
    ap=argparse.ArgumentParser(description="Compute Stage 6.5 cross-video ground-truth metrics from manual annotations.")
    ap.add_argument("--pairs", default="storage/evaluation/ground_truth/pair_annotations.jsonl")
    ap.add_argument("--labels", default="storage/evaluation/ground_truth/person_labels.jsonl")
    ap.add_argument("--out", default="")
    args=ap.parse_args()
    pairs=load_jsonl(args.pairs) if Path(args.pairs).exists() else []
    labels=load_jsonl(args.labels) if Path(args.labels).exists() else []
    label_map={(r["video_id"], int(r["identity_profile_id"])): r for r in labels}
    # only eligible cross-content pairs
    eligible=[p for p in pairs if p.get("evaluation_eligible") and not p.get("same_content_group")]
    labeled=[p for p in eligible if p.get("manual_label") in ("same_person","different_person","unresolved")]
    unresolved=[p for p in labeled if p.get("manual_label")=="unresolved"]
    eval_pairs=[p for p in labeled if p.get("manual_label") in ("same_person","different_person")]
    pos=[p for p in eval_pairs if p["manual_label"]=="same_person"]
    neg=[p for p in eval_pairs if p["manual_label"]=="different_person"]
    # binary decision: candidate returned by search => accepted candidate; but pair list contains returned candidates only.
    # For returned candidates: TP=same_person, FP=different_person.
    TP=len(pos); FP=len(neg); FN=0; TN=0
    precision = TP/(TP+FP) if (TP+FP)>0 else None
    recall = None # cannot compute without full positive set; needs query-level GT
    fpr = None # no TN set from returned-only pairs
    fnr = None
    # query-level metrics
    by_source={}
    for p in eligible:
        by_source.setdefault(p["source_identity_profile_id"],[]).append(p)
    # need GT relevant targets per source from labels
    # build person id by identity
    pid_by_ident={}
    for r in labels:
        if r.get("label_status")=="labeled" and r.get("gt_person_id") and r.get("gt_person_id") not in ("UNKNOWN","UNRESOLVED"):
            pid_by_ident[(r["video_id"], int(r["identity_profile_id"]))]=r["gt_person_id"]
    # queries with known source label
    query_metrics=[]
    for sid, plist in by_source.items():
        # find source record
        src=None
        for p in plist:
            src=p; break
        if not src: continue
        src_key=(src["source_video_id"], int(src["source_identity_profile_id"]))
        src_pid=pid_by_ident.get(src_key)
        if not src_pid: continue
        # relevant candidates in labeled set (cross-content)
        relevant=[p for p in plist if pid_by_ident.get((p["candidate_video_id"], int(p["candidate_identity_profile_id"])) ) == src_pid]
        labeled_rels=[p for p in relevant if p.get("manual_label") in ("same_person","different_person","unresolved")]
        # rank list by rank
        ranked=sorted(plist, key=lambda x:(x.get("rank") or 999999, -(x.get("internal_confidence") or 0)))
        top1_hit=False; top5_hit=False; rr=0.0
        for i,p in enumerate(ranked, start=1):
            cand_key=(p["candidate_video_id"], int(p["candidate_identity_profile_id"]))
            if pid_by_ident.get(cand_key)==src_pid and p.get("manual_label")=="same_person":
                if i==1: top1_hit=True
                if i<=5: top5_hit=True
                if rr==0.0: rr=1.0/i
        query_metrics.append({"source_identity_profile_id":sid,"source_gt_person_id":src_pid,"top1":top1_hit,"top5":top5_hit,"rr":rr,"candidate_count":len(plist)})
    top1 = sum(1 for q in query_metrics if q["top1"])/len(query_metrics) if query_metrics else None
    top5 = sum(1 for q in query_metrics if q["top5"])/len(query_metrics) if query_metrics else None
    mrr = sum(q["rr"] for q in query_metrics)/len(query_metrics) if query_metrics else None
    report={
        "pairs_total": len(pairs),
        "eligible_cross_content_pairs": len(eligible),
        "same_content_group_pairs_excluded": len([p for p in pairs if p.get("same_content_group")]),
        "labeled_pairs": len(labeled),
        "unresolved_pairs": len(unresolved),
        "evaluated_pairs_same_or_different": len(eval_pairs),
        "same_person_pairs": TP,
        "different_person_pairs": FP,
        "precision_on_returned_labeled_candidates": precision,
        "recall_note": "Not computable from returned-candidates-only file without full GT positive set per query; use query metrics when labels complete.",
        "fpr_note": "Not computable from returned-candidates-only file (no true negatives).",
        "fnr_note": "Not computable from returned-candidates-only file without full GT positive set.",
        "queries_with_labeled_source": len(query_metrics),
        "top1_retrieval_accuracy": top1,
        "top5_retrieval_accuracy": top5,
        "mrr": mrr,
        "status": "NOT_MEASURED" if len(eval_pairs)==0 else "PARTIAL_OR_MEASURED",
        "notes": "Duplicate-content pairs are excluded. Metrics are valid only after manual labels are added."
    }
    text=json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
if __name__=='__main__':
    main()
