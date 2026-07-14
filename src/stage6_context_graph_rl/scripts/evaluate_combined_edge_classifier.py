#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from candidate_generator import CutCandidateGenerator
from combined_edge_classifier import CombinedEdgeClassifier, candidate_feature_vector
from visual_context_model import VisualContextModel, preprocess_piece

Pair = Tuple[int, int]

def edge_key(a: int, b: int) -> Pair:
    return (min(int(a), int(b)), max(int(a), int(b)))

def auc_score(labels, scores):
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(labels, scores))
    except Exception:
        pos, neg = scores[labels==1], scores[labels==0]
        if len(pos)==0 or len(neg)==0: return 0.5
        total = sum((neg<p).sum()+0.5*(neg==p).sum() for p in pos)
        return float(total/(len(pos)*len(neg)))

def ranking_metrics(labels, scores):
    t = int(labels.sum())
    order = np.argsort(-scores)
    p_at_t = float(labels[order[:t]].sum()/max(t,1))
    pos, neg = scores[labels==1], scores[labels==0]
    sep = float(pos.mean()-neg.mean()) if len(pos) and len(neg) else 0.0
    return auc_score(labels,scores), p_at_t, sep

def load_puzzle(pdir: Path):
    with open(pdir/"metadata.json") as f: meta = json.load(f)
    ids=[]; images=[]; masks=[]
    for p in meta["pieces"]:
        ids.append(int(p["piece_id"]))
        images.append(str(pdir/p["piece_image_path"]))
        masks.append(str(pdir/p["mask_path"]))
    true_edges={edge_key(a,b) for a,b in meta["true_edges"]}
    return ids,images,masks,true_edges

def visual_probabilities(model, ids, images, masks):
    batch=torch.stack([preprocess_piece(i,m) for i,m in zip(images,masks)])
    with torch.no_grad():
        emb=model.encode_pieces(batch)
        zg=model.compute_global_context(emb)
    out: Dict[Pair,float]={}
    for i,a in enumerate(ids):
        for j in range(i+1,len(ids)):
            b=ids[j]
            out[edge_key(a,b)]=model.predict_single(emb[i],emb[j],zg)
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/ppo_puzzles/test")
    ap.add_argument("--visual_model", default="models/visual_context_clean_split.pt")
    ap.add_argument("--combined_model", default="models/combined_resnet_no_bbox.pt")
    args=ap.parse_args()

    data_dir=ROOT/args.data_dir
    visual=VisualContextModel.load(str(ROOT/args.visual_model))
    combined=CombinedEdgeClassifier.load(ROOT/args.combined_model)

    names=("No-bbox handcrafted","ResNet visual","Combined")
    agg={n:{"scores":[],"labels":[],"aucs":[]} for n in names}

    for pdir in sorted(data_dir.iterdir()):
        if not pdir.is_dir() or not (pdir/"metadata.json").exists(): continue
        ids,images,masks,true_edges=load_puzzle(pdir)
        vprobs=visual_probabilities(visual,ids,images,masks)
        candidates=CutCandidateGenerator(
            str(pdir),top_k=66,scoring_mode="no_bbox"
        ).generate_candidates()

        labels=[]; hand=[]; vis=[]; comb=[]
        for c in candidates:
            pair=edge_key(c.piece_a,c.piece_b)
            vp=vprobs[pair]
            labels.append(1.0 if pair in true_edges else 0.0)
            hand.append(float(c.final_score))
            vis.append(float(vp))
            comb.append(combined.predict_proba_single(candidate_feature_vector(c,vp)))

        labels=np.asarray(labels,dtype=np.float32)
        sets={
            "No-bbox handcrafted":np.asarray(hand,dtype=np.float32),
            "ResNet visual":np.asarray(vis,dtype=np.float32),
            "Combined":np.asarray(comb,dtype=np.float32),
        }
        print(f"\n{pdir.name}: {len(ids)} pieces, {len(true_edges)} true edges")
        for name,scores in sets.items():
            auc,pat,sep=ranking_metrics(labels,scores)
            print(f"  {name:<22} AUC={auc:.4f} P@T={pat:.3f} sep={sep:+.4f}")
            agg[name]["scores"].append(scores); agg[name]["labels"].append(labels); agg[name]["aucs"].append(auc)

    print("\n"+"="*78)
    print("CLEAN TEST AGGREGATE — NON-PRIVILEGED METHODS")
    print("="*78)
    print(f"{'Method':<24} {'AUC':>8} {'P@T':>8} {'Sep':>10} {'Per-puzzle AUC':>22}")
    print("-"*78)
    for name in names:
        scores=np.concatenate(agg[name]["scores"])
        labels=np.concatenate(agg[name]["labels"])
        auc,pat,sep=ranking_metrics(labels,scores)
        mean=float(np.mean(agg[name]["aucs"])); std=float(np.std(agg[name]["aucs"]))
        print(f"{name:<24} {auc:>8.4f} {pat:>8.3f} {sep:>+10.4f} {mean:.4f} ± {std:.4f}")

if __name__=="__main__":
    main()
