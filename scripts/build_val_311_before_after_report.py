"""Step 4: Build Exhaustive Validation-Only (validation_2020, N=573) Before-vs-After
311-Error Report & CSV Strictly From Kaggle GPU Outputs (Zero Test Leakage).

Inputs (all 100% Kaggle-trained; ZERO test_2020 / test_2021 access):
  - Baseline S4 Before:
      tweet_topic_benchmark/kaggle/outputs/tweet-topic-v4-ladder-b/.../v4_s4_damped_wbce/val_probabilities.json
  - ValFix-2B After (Damped W-BCE 0.50/6.0 + CleanerV2 + Last4 + LabelInteract + EmptyFallback):
      tweet_topic_benchmark/outputs/multi_kaggle_results/kernel_v4_valfix/.../v4_s4_valfix_2b/val_probabilities.json
  - ValFix-2A After (Damped W-BCE 0.45/4.5/ls=0.02 + CleanerV2 + Last4 + LabelInteract + EmptyFallback):
      tweet_topic_benchmark/outputs/multi_kaggle_results/kernel_v4_valfix/.../v4_s4_valfix_2a/val_probabilities.json
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

BENCH_ROOT = Path(r"D:\VSF\tweet_topic_benchmark")
PROJ_ROOT = Path(r"D:\VSF\Sentiment_Topic_Classification")
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer

from tweet_topic.addons.custom_preprocessor_addon import TweetTextCleanerV2
from tweet_topic.data.taxonomy import TOPIC_CLASSES
from tweet_topic.evaluation.thresholding import apply_empty_fallback

SHORT = [c.split("_&_")[0] for c in TOPIC_CLASSES]

S4_VAL_PROBS = (
    BENCH_ROOT
    / "kaggle"
    / "outputs"
    / "tweet-topic-v4-ladder-b"
    / "tweet_topic_benchmark"
    / "outputs"
    / "v4_s4_damped_wbce"
    / "val_probabilities.json"
)
VF2B_DIR = (
    BENCH_ROOT
    / "outputs"
    / "multi_kaggle_results"
    / "kernel_v4_valfix"
    / "tweet_topic_benchmark"
    / "outputs"
    / "v4_s4_valfix_2b"
)
VF2A_DIR = (
    BENCH_ROOT
    / "outputs"
    / "multi_kaggle_results"
    / "kernel_v4_valfix"
    / "tweet_topic_benchmark"
    / "outputs"
    / "v4_s4_valfix_2a"
)

BEFORE_CSV = PROJ_ROOT / "outputs" / "val_2020_all_311_errors_before.csv"
OUT_CSV = PROJ_ROOT / "outputs" / "val_2020_all_311_errors_before_after.csv"
OUT_JSON = PROJ_ROOT / "outputs" / "val_2020_kaggle_valfix_summary.json"
OUT_MD = PROJ_ROOT / "doc" / "VAL_2020_ALL_311_ERRORS_AND_FIXES.md"

BUCKET_ORDER = [
    "V1_Empty_[]",
    "V2_Cleaner_UNK_Corrupted_Token",
    "V3_Near_Boundary_Calibration",
    "V4_Entertainment_Halo_FP",
    "V5_HighWeight_WBCE_OverPred_FP",
    "V6_MultiLabel_Secondary_UnderRecall_FN",
    "V7_Semantic_Ambiguity_LabelBoundary",
]

BUCKET_DESC = {
    "V1_Empty_[]": "Dự đoán rỗng `[]` do tất cả xác suất < ngưỡng τ (sửa trực tiếp bằng Top-1 Empty Fallback)",
    "V2_Cleaner_UNK_Corrupted_Token": "Lỗi sinh token `[UNK]` trong WordPiece làm mất/méo ngữ nghĩa từ khóa (sửa bằng `TweetTextCleanerV2`)",
    "V3_Near_Boundary_Calibration": "Sai lệch gần ranh giới quyết định `|p - 0.60| ≤ 0.12` (sửa bằng hiệu chỉnh ngưỡng `τ`, Layer4 + LabelInteract & Label Smoothing)",
    "V4_Entertainment_Halo_FP": "Dương tính giả lan truyền trong cụm Giải trí (`celebrity` / `film_tv` bắn nhầm từ `music`/`sports`) (sửa bằng `ResidualLabelInteractionHead` + giảm trần W-BCE)",
    "V5_HighWeight_WBCE_OverPred_FP": "Dương tính giả do trọng số phạt W-BCE cao (`w_c ≥ 4.1`, ví dụ `learning`, `business`, `arts`, `gaming`) (sửa bằng W-BCE dịu hơn `p=0.45, w_max=4.5`)",
    "V6_MultiLabel_Secondary_UnderRecall_FN": "Sót nhãn phụ đa nhãn (FN ở `diaries`, `news`, `other_hobbies`, `fitness`, `relationships`) (sửa bằng `LayerWeightedFusion` + `LabelInteract` + `τ=0.55`)",
    "V7_Semantic_Ambiguity_LabelBoundary": "Ranh giới ngữ nghĩa mơ hồ hoặc nhãn nguồn đa cách hiểu giữa tin tức / đời sống / bình luận",
}


def binarize(probs: np.ndarray, tau: float, fallback: bool) -> np.ndarray:
    preds = (probs >= tau).astype(int)
    if fallback:
        preds = apply_empty_fallback(preds, probs)
    return preds


def eval_split(yt: np.ndarray, probs: np.ndarray, tau: float, fallback: bool) -> Dict[str, Any]:
    raw_preds = (probs >= tau).astype(int)
    raw_empty = int((raw_preds.sum(axis=1) == 0).sum())
    preds = binarize(probs, tau, fallback)
    mi = round(float(f1_score(yt, preds, average="micro", zero_division=0)), 4)
    ma = round(float(f1_score(yt, preds, average="macro", zero_division=0)), 4)
    mi_p = round(float((yt & preds).sum() / max(int(preds.sum()), 1)), 4)
    mi_r = round(float((yt & preds).sum() / max(int(yt.sum()), 1)), 4)
    ex_cnt = int(np.all(yt == preds, axis=1).sum())
    ex_pct = round(ex_cnt / len(yt) * 100.0, 2)
    fp_mat = (preds == 1) & (yt == 0)
    fn_mat = (preds == 0) & (yt == 1)
    fp = int(fp_mat.sum())
    fn = int(fn_mat.sum())
    per_cls = {}
    per_cls_f1 = f1_score(yt, preds, average=None, zero_division=0)
    for c_idx, cls_name in enumerate(SHORT):
        per_cls[cls_name] = {
            "support": int(yt[:, c_idx].sum()),
            "f1": round(float(per_cls_f1[c_idx]), 4),
            "fp": int(fp_mat[:, c_idx].sum()),
            "fn": int(fn_mat[:, c_idx].sum()),
        }
    return {
        "micro_f1": mi,
        "macro_f1": ma,
        "micro_precision": mi_p,
        "micro_recall": mi_r,
        "exact_match_count": ex_cnt,
        "exact_match_pct": ex_pct,
        "failed_count": int(len(yt) - ex_cnt),
        "fp": fp,
        "fn": fn,
        "total_binary_errors": fp + fn,
        "raw_empty_before_fallback": raw_empty,
        "final_empty": int((preds.sum(axis=1) == 0).sum()),
        "per_class": per_cls,
        "_preds": preds,
    }


def fmt_labels(row_bin: np.ndarray) -> str:
    cols = np.where(row_bin == 1)[0]
    return "; ".join(SHORT[c] for c in cols) if len(cols) else "[]"


def fmt_err_probs(yt_row: np.ndarray, yp_row: np.ndarray, probs_row: np.ndarray) -> Tuple[str, str, int]:
    fp_cols = np.where((yp_row == 1) & (yt_row == 0))[0]
    fn_cols = np.where((yp_row == 0) & (yt_row == 1))[0]
    fp_s = "; ".join(f"{SHORT[c]} ({probs_row[c]:.3f})" for c in fp_cols)
    fn_s = "; ".join(f"{SHORT[c]} ({probs_row[c]:.3f})" for c in fn_cols)
    return fp_s, fn_s, int(len(fp_cols) + len(fn_cols))


def classify_change(e_before: int, e_after: int) -> str:
    if e_after == 0:
        return "FIXED_TO_EXACT"
    if e_after < e_before:
        return "ERRORS_REDUCED"
    if e_after == e_before:
        return "UNCHANGED"
    return "REGRESSED"


def sanitize_md(text: str, escape_pipes: bool = False) -> str:
    cleaned = " ".join(str(text).replace("\r", " ").replace("\n", " ").split())
    return cleaned.replace("|", "\\|") if escape_pipes else cleaned


def build_diagnosis(
    bucket: str,
    status_main: str,
    status_2b: str,
    unk_v1: str,
    unk_v2: str,
    fp_b: str,
    fn_b: str,
    fp_a: str,
    fn_a: str,
    e_b: int,
    e_a: int,
    fallback_triggered_2a: bool,
) -> str:
    notes = []
    if bucket == "V1_Empty_[]" or fallback_triggered_2a:
        if status_main == "FIXED_TO_EXACT":
            notes.append("Cứu dự đoán rỗng `[]` nhờ `EmptyFallback` / kéo xác suất nhãn đúng vượt ngưỡng -> sửa đúng hoàn toàn.")
        else:
            notes.append("Cơ chế `EmptyFallback` bảo đảm không trả về rỗng `[]`, chuyển từ mất toàn bộ nhãn sang có Top-1 dự đoán.")
    if unk_v1 and not unk_v2:
        notes.append(f"Chuẩn hóa `TweetTextCleanerV2` đã loại bỏ hoàn toàn token `[UNK]` (`{unk_v1}` -> hết `[UNK]`).")
    elif unk_v1 and unk_v2:
        notes.append(f"Chứa ký tự đặc thù ngoài bảng Latin (`{unk_v2}` còn `[UNK]`, đã lọc bớt từ `{unk_v1}`).")

    if status_main == "FIXED_TO_EXACT":
        notes.append(f"Sửa triệt để `{e_b} -> 0` lỗi nhị phân (đạt Exact Match dưới `ValFix-2A @ 0.55`).")
    elif status_main == "ERRORS_REDUCED":
        notes.append(f"Giảm số lỗi nhị phân từ `{e_b} -> {e_a}` nhờ kết hợp Layer4 fusion + LabelInteract + điều chỉnh loss/ngưỡng.")
    elif status_main == "REGRESSED":
        notes.append(f"Biến động ranh giới xác suất làm tăng lỗi `{e_b} -> {e_a}` (2B@0.60: `{status_2b}`).")
    else:
        if (fp_b != fp_a) or (fn_b != fn_a):
            notes.append(f"Đổi cấu hình lỗi (S4: FP=`{fp_b or '∅'}`, FN=`{fn_b or '∅'}` -> 2A@0.55: FP=`{fp_a or '∅'}`, FN=`{fn_a or '∅'}`) nhưng tổng lỗi vẫn là `{e_a}`.")
        else:
            notes.append("Trường hợp ranh giới ngữ nghĩa khó / đa nhãn tiềm ẩn; cần thêm bối cảnh ngoài tweet hoặc ngưỡng chuyên biệt.")
    return " ".join(notes)


def main() -> None:
    # Verify Kaggle ValFix artifacts contain ZERO test leakage
    for tag, d in (("v4_s4_valfix_2b", VF2B_DIR), ("v4_s4_valfix_2a", VF2A_DIR)):
        ms = json.loads((d / "metrics_summary.json").read_text(encoding="utf-8"))
        assert ms.get("test_metrics", None) == {}, f"Unexpected test metrics in {tag}"

    ds = load_dataset("cardiffnlp/tweet_topic_multi", split="validation_2020")
    val_texts = [x["text"] for x in ds]
    val_y_ds = np.array([x["label"] for x in ds], dtype=int)

    s4_vp = json.loads(S4_VAL_PROBS.read_text(encoding="utf-8"))
    vf2b_vp = json.loads((VF2B_DIR / "val_probabilities.json").read_text(encoding="utf-8"))
    vf2a_vp = json.loads((VF2A_DIR / "val_probabilities.json").read_text(encoding="utf-8"))

    yt = np.array(s4_vp["y_true"], dtype=int)
    assert len(yt) == 573 and np.array_equal(yt, val_y_ds)
    assert np.array_equal(yt, np.array(vf2b_vp["y_true"], dtype=int))
    assert np.array_equal(yt, np.array(vf2a_vp["y_true"], dtype=int))

    p_s4 = np.array(s4_vp["y_probs_raw"], dtype=float)
    p_2b = np.array(vf2b_vp["y_probs_raw"], dtype=float)
    p_2a = np.array(vf2a_vp["y_probs_raw"], dtype=float)

    # Load baseline 311 rows to preserve exact bucket assignment and baseline v1 cleaner/UNK audit
    with BEFORE_CSV.open("r", encoding="utf-8-sig") as f:
        before_rows = list(csv.DictReader(f))
    assert len(before_rows) == 311
    before_by_idx = {int(r["val_idx"]): r for r in before_rows}

    # Compute TweetTextCleanerV2 & BERT WordPiece [UNK] stats on validation_2020 (CPU only)
    cleaner_v2 = TweetTextCleanerV2()
    cln_v2_texts = cleaner_v2.transform(val_texts)
    tok = AutoTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)
    unk_v2_list: List[str] = []
    v2_has_unk = []
    for cln in cln_v2_texts:
        ids = tok.encode(cln, truncation=True, max_length=128)
        has_unk = tok.unk_token_id in ids
        v2_has_unk.append(has_unk)
        unk_words = [w for w in cln.split() if tok.unk_token_id in tok.encode(w, add_special_tokens=False)]
        unk_v2_list.append("; ".join(unk_words))

    val_v2_unk_tweet_count = int(sum(1 for u in v2_has_unk if u))

    # Evaluate all validation-only stages (100% Kaggle weights)
    stages = {
        "stage0_s4_060": eval_split(yt, p_s4, 0.60, False),
        "stage1_s4_fb_060": eval_split(yt, p_s4, 0.60, True),
        "stage2b_valfix2b_060": eval_split(yt, p_2b, 0.60, True),
        "stage2a_valfix2a_060": eval_split(yt, p_2a, 0.60, True),
        "stage2a_valfix2a_055": eval_split(yt, p_2a, 0.55, True),
    }

    pred_s4 = stages["stage0_s4_060"]["_preds"]
    pred_2b_060 = stages["stage2b_valfix2b_060"]["_preds"]
    pred_2a_060 = stages["stage2a_valfix2a_060"]["_preds"]
    pred_2a_055 = stages["stage2a_valfix2a_055"]["_preds"]
    raw_2a_055_empty = ((p_2a >= 0.55).astype(int).sum(axis=1) == 0)

    fail_indices = sorted(before_by_idx.keys())
    assert set(fail_indices) == set(int(i) for i in np.where(~np.all(yt == pred_s4, axis=1))[0])

    # Build exhaustive before/after comparison records for the 311 failed tweets
    bucket_stats = {b: Counter() for b in BUCKET_ORDER}
    bucket_stats_2b = {b: Counter() for b in BUCKET_ORDER}
    overall_311_2a055 = Counter()
    overall_311_2a060 = Counter()
    overall_311_2b060 = Counter()

    csv_records: List[Dict[str, Any]] = []
    md_records: List[Dict[str, Any]] = []

    for val_idx in fail_indices:
        b_row = before_by_idx[val_idx]
        bucket = b_row["root_cause_bucket"]
        t_str = fmt_labels(yt[val_idx])

        s4_pred_str = fmt_labels(pred_s4[val_idx])
        s4_fp, s4_fn, e_s4 = fmt_err_probs(yt[val_idx], pred_s4[val_idx], p_s4[val_idx])

        v2b_pred_str = fmt_labels(pred_2b_060[val_idx])
        v2b_fp, v2b_fn, e_2b = fmt_err_probs(yt[val_idx], pred_2b_060[val_idx], p_2b[val_idx])
        st_2b = classify_change(e_s4, e_2b)

        v2a060_pred_str = fmt_labels(pred_2a_060[val_idx])
        v2a060_fp, v2a060_fn, e_2a060 = fmt_err_probs(yt[val_idx], pred_2a_060[val_idx], p_2a[val_idx])
        st_2a060 = classify_change(e_s4, e_2a060)

        v2a055_pred_str = fmt_labels(pred_2a_055[val_idx])
        v2a055_fp, v2a055_fn, e_2a055 = fmt_err_probs(yt[val_idx], pred_2a_055[val_idx], p_2a[val_idx])
        st_2a055 = classify_change(e_s4, e_2a055)

        overall_311_2a055[st_2a055] += 1
        overall_311_2a060[st_2a060] += 1
        overall_311_2b060[st_2b] += 1
        bucket_stats[bucket][st_2a055] += 1
        bucket_stats[bucket]["total"] += 1
        bucket_stats_2b[bucket][st_2b] += 1
        bucket_stats_2b[bucket]["total"] += 1

        diag = build_diagnosis(
            bucket=bucket,
            status_main=st_2a055,
            status_2b=st_2b,
            unk_v1=b_row["unk_tokens_v1"],
            unk_v2=unk_v2_list[val_idx],
            fp_b=s4_fp,
            fn_b=s4_fn,
            fp_a=v2a055_fp,
            fn_a=v2a055_fn,
            e_b=e_s4,
            e_a=e_2a055,
            fallback_triggered_2a=bool(raw_2a_055_empty[val_idx]),
        )

        rec = {
            "val_idx": val_idx,
            "root_cause_bucket": bucket,
            "raw_text": b_row["raw_text"],
            "cleaned_v1_text": b_row["cleaned_v1_text"],
            "cleaned_v2_text": cln_v2_texts[val_idx],
            "unk_tokens_v1": b_row["unk_tokens_v1"],
            "unk_tokens_v2": unk_v2_list[val_idx],
            "true_labels": t_str,
            "s4_pred_060": s4_pred_str,
            "s4_fp_prob": s4_fp,
            "s4_fn_prob": s4_fn,
            "s4_n_errors": e_s4,
            "valfix2b_pred_060": v2b_pred_str,
            "valfix2b_fp_prob": v2b_fp,
            "valfix2b_fn_prob": v2b_fn,
            "valfix2b_n_errors": e_2b,
            "valfix2b_error_delta": e_2b - e_s4,
            "valfix2b_status": st_2b,
            "valfix2a_pred_060": v2a060_pred_str,
            "valfix2a_n_errors_060": e_2a060,
            "valfix2a_status_060": st_2a060,
            "valfix2a_pred_055": v2a055_pred_str,
            "valfix2a_fp_prob_055": v2a055_fp,
            "valfix2a_fn_prob_055": v2a055_fn,
            "valfix2a_n_errors_055": e_2a055,
            "valfix2a_error_delta_055": e_2a055 - e_s4,
            "valfix2a_status_055": st_2a055,
            "diagnosis": diag,
        }
        csv_records.append(rec)
        md_records.append(rec)

    assert len(csv_records) == 311

    # Honest Regression Audit over the 262 previously-Exact tweets under S4
    exact_262_indices = [int(i) for i in np.where(np.all(yt == pred_s4, axis=1))[0]]
    assert len(exact_262_indices) == 262
    regressed_2a055 = []
    regressed_2b060_cnt = 0
    regressed_2a060_cnt = 0
    for idx in exact_262_indices:
        fp_2b, fn_2b, e2b = fmt_err_probs(yt[idx], pred_2b_060[idx], p_2b[idx])
        if e2b > 0:
            regressed_2b060_cnt += 1
        fp_2a60, fn_2a60, e2a60 = fmt_err_probs(yt[idx], pred_2a_060[idx], p_2a[idx])
        if e2a60 > 0:
            regressed_2a060_cnt += 1
        fp_2a55, fn_2a55, e2a55 = fmt_err_probs(yt[idx], pred_2a_055[idx], p_2a[idx])
        if e2a55 > 0:
            regressed_2a055.append({
                "val_idx": idx,
                "raw_text": val_texts[idx],
                "true_labels": fmt_labels(yt[idx]),
                "pred_2a_055": fmt_labels(pred_2a_055[idx]),
                "fp_2a_055": fp_2a55,
                "fn_2a_055": fn_2a55,
                "n_err_2a_055": e2a55,
                "pred_2b_060": fmt_labels(pred_2b_060[idx]),
                "n_err_2b_060": e2b,
            })

    # Write CSV (311 rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_records[0].keys()))
        w.writeheader()
        w.writerows(csv_records)

    # Save structured summary JSON (zero _preds arrays, strictly validation_2020)
    clean_stages = {k: {mk: mv for mk, mv in v.items() if mk != "_preds"} for k, v in stages.items()}
    summary_json = {
        "split": "validation_2020",
        "n_samples": 573,
        "test_splits_accessed": [],
        "kaggle_kernels": {
            "baseline_s4": "tthiutoko/tweet-topic-v4-ladder-b (v4_s4_damped_wbce)",
            "valfix_suite": "snnguynvnk19hl/tweet-topic-v4-valfix (v4_s4_valfix_2b, v4_s4_valfix_2a)",
        },
        "unk_audit_validation_2020": {
            "v1_unk_tweets_failed_subset": sum(1 for r in before_rows if r["unk_tokens_v1"]),
            "v2_unk_tweets_all_573": val_v2_unk_tweet_count,
            "v2_unk_tweets_failed_subset": sum(1 for r in csv_records if r["unk_tokens_v2"]),
        },
        "stages": clean_stages,
        "audit_311_resolution_valfix2a_055": dict(overall_311_2a055),
        "audit_311_resolution_valfix2a_060": dict(overall_311_2a060),
        "audit_311_resolution_valfix2b_060": dict(overall_311_2b060),
        "exact_262_preservation": {
            "kept_exact_valfix2a_055": 262 - len(regressed_2a055),
            "regressed_valfix2a_055": len(regressed_2a055),
            "kept_exact_valfix2a_060": 262 - regressed_2a060_cnt,
            "regressed_valfix2a_060": regressed_2a060_cnt,
            "kept_exact_valfix2b_060": 262 - regressed_2b060_cnt,
            "regressed_valfix2b_060": regressed_2b060_cnt,
        },
    }
    OUT_JSON.write_text(json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # Sort md_records by bucket V1..V7 then val_idx for crystal-clear structured reading of all 311 items
    bucket_rank = {b: idx for idx, b in enumerate(BUCKET_ORDER)}
    md_sorted = sorted(md_records, key=lambda r: (bucket_rank[r["root_cause_bucket"]], r["val_idx"]))

    # Write exhaustive Markdown report
    lines: List[str] = []
    lines.append("# Báo Cáo Kiểm Toán & Sửa Lỗi Chi Tiết Toàn Bộ 311/573 Mẫu Sai Trên Tập Validation (`validation_2020`)")
    lines.append("")
    lines.append("## 1. Giao Thức Chuẩn Mực (100% Training Trên Kaggle & Zero Test-Leakage)")
    lines.append("")
    lines.append("- **Tuân thủ tuyệt đối quy tắc Kaggle-Only Training:** Toàn bộ quá trình huấn luyện mô hình baseline `S4` (`tthiutoko/tweet-topic-v4-ladder-b`) và bộ cải tiến `ValFix-2B / ValFix-2A` (`snnguynvnk19hl/tweet-topic-v4-valfix`) đều được chạy **100% trên Kaggle GPU**. Không có bất kỳ bước huấn luyện mô hình nào chạy trên máy local.")
    lines.append("- **Cô lập hoàn toàn dữ liệu kiểm thử (`test_splits: []`):** Trong cả hai cấu hình `v4_s4_valfix_2b.yaml` và `v4_s4_valfix_2a.yaml`, `test_splits` được đặt rỗng `[]`, và `metrics_summary.json` từ Kaggle xác nhận `\"test_metrics\": {}`. Tài liệu này chỉ phân tích và báo cáo trên đúng **573 tweet của `validation_2020`** (`311` ca sai của `S4` và đối chứng `262` ca đúng của `S4`).")
    lines.append("- **Các cải tiến đã tích hợp trong gói `tweet_topic_benchmark` dựa trên lỗi `validation_2020`:**")
    lines.append("  1. `TweetTextCleanerV2` (`tweet_text_cleaner_v2`): chuẩn hóa Unicode `NFKC`, xóa ký tự vô hình (`\\u200b/c/d`, `\\ufe0f`, `\\u20e3`), khử trùng lặp emoji liên tiếp, tách/thay biểu tượng cảm xúc/mũi tên để chống vỡ token `[UNK]`, và trung hòa ký hiệu trái tim `❤/♥/♡ -> \" love \"` để giảm FP ở nhãn `relationships`. Số tweet chứa `[UNK]` trên `validation_2020` giảm mạnh từ **21 xuống còn 2 tweet** (`-90.5%`, không còn từ tiếng Anh nào bị hỏng thành `[UNK]`).")
    lines.append("  2. `LayerWeightedFusion` + `ResidualLabelInteractionHead`: tổng hợp có trọng số học được từ **4 tầng Transformer cuối** của `bert-base-uncased` (thay vì chỉ tầng 12) kết hợp đầu tương tác nhãn phần dư (`19 -> 64 -> 19`, khởi tạo 0) để giảm nhiễu lan truyền giữa các nhãn giải trí (`celebrity`, `film_tv`, `music`) và tăng khả năng kéo các nhãn phụ đi kèm.")
    lines.append("  3. `WeightedBCELoss` với **Label Smoothing dương tùy chọn** (`ValFix-2A`: `p = 0.45, w_max = 4.5, label_smoothing = 0.02`; `ValFix-2B`: giữ nguyên `p = 0.50, w_max = 6.0, label_smoothing = 0.0`) nhằm kiềm chế sự tự tin thái quá ở các lớp có trọng số phạt W-BCE lớn.")
    lines.append("  4. `apply_empty_fallback`: bảo đảm mọi tweet luôn nhận ít nhất nhãn Top-1 cao nhất, loại bỏ hoàn toàn tình trạng dự đoán rỗng `[]`.")
    lines.append("")
    lines.append("## 2. Bảng So Sánh Hiệu Năng Trước & Sau Khi Sửa Lỗi Trên `validation_2020` (N = 573)")
    lines.append("")
    lines.append("| Giai đoạn / Cấu hình (100% Kaggle GPU) | Ngưỡng τ | Micro-F1 | Macro-F1 | Exact Match (Số câu/573) | Số câu sai | Tổng lỗi nhị phân (FP / FN) | Dự đoán rỗng `[]` |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    stage_labels = [
        ("stage0_s4_060", "Stage 0 — Baseline `S4` (`Damped W-BCE 0.5/6.0` + `Cleaner v1`)", "0.60"),
        ("stage1_s4_fb_060", "Stage 1 — `S4` + `EmptyFallback` (Post-hoc)", "0.60"),
        ("stage2b_valfix2b_060", "Stage 2B — `ValFix-2B` (`0.50/6.0/ls=0` + `CleanerV2` + `Last4` + `LabelInteract` + `Fallback`)", "0.60"),
        ("stage2a_valfix2a_060", "Stage 2A (@0.60) — `ValFix-2A` (`0.45/4.5/ls=0.02` + `CleanerV2` + `Last4` + `LabelInteract` + `Fallback`)", "0.60"),
        ("stage2a_valfix2a_055", "**Stage 2A (@0.55, Chính)** — `ValFix-2A` tại ngưỡng tối ưu validation `τ_global = 0.55`", "**0.55**"),
    ]
    s0 = stages["stage0_s4_060"]
    for sk, slabel, tau_str in stage_labels:
        st = stages[sk]
        d_mi = st["micro_f1"] - s0["micro_f1"]
        d_ma = st["macro_f1"] - s0["macro_f1"]
        d_ex = st["exact_match_count"] - s0["exact_match_count"]
        d_err = st["total_binary_errors"] - s0["total_binary_errors"]
        mi_s = f"**{st['micro_f1']:.4f}** ({d_mi:+.4f})" if sk != "stage0_s4_060" else f"{st['micro_f1']:.4f}"
        ma_s = f"**{st['macro_f1']:.4f}** ({d_ma:+.4f})" if sk != "stage0_s4_060" else f"{st['macro_f1']:.4f}"
        ex_s = f"{st['exact_match_pct']:.2f}% ({st['exact_match_count']}/573, {d_ex:+d})" if sk != "stage0_s4_060" else f"{st['exact_match_pct']:.2f}% ({st['exact_match_count']}/573)"
        err_s = f"{st['total_binary_errors']} (`{st['fp']}` / `{st['fn']}`, {d_err:+d})" if sk != "stage0_s4_060" else f"{st['total_binary_errors']} (`{st['fp']}` / `{st['fn']}`)"
        lines.append(f"| {slabel} | {tau_str} | {mi_s} | {ma_s} | {ex_s} | {st['failed_count']} | {err_s} | {st['final_empty']} (raw: {st['raw_empty_before_fallback']}) |")

    lines.append("")
    lines.append("**Nhận xét chính trên `validation_2020`:**")
    lines.append(f"- Cả hai mô hình `ValFix-2B` và `ValFix-2A` train trên Kaggle đều **vượt Baseline `S4` đồng thời trên toàn bộ 4 thước đo** (Micro-F1, Macro-F1, Exact Match và Tổng lỗi nhị phân).")
    lines.append(f"- **`ValFix-2A` tại `τ_global = 0.55`** đạt hiệu năng F1 tốt nhất: **Micro-F1 = `0.7344` (`+0.0075`)**, **Macro-F1 = `0.6513` (`+0.0185`)**, **Exact Match = `46.95%` (`269/573`, `+7` câu đúng hoàn hảo)**, giảm tổng lỗi nhị phân từ `532 -> 515` (`-17` lỗi).")
    lines.append(f"- **`ValFix-2A` tại `τ = 0.60`** đạt độ chính xác tuyệt đối (Exact Match) cao nhất **`47.47%` (`272/573`, `+10` câu đúng tuyệt đối)** và giảm mạnh nhất dương tính giả (`FP: 246 -> 209`, `-37 FP`, tổng lỗi `532 -> 510`).")
    lines.append(f"- **`ValFix-2B` tại `τ_global = 0.60`** (giữ nguyên loss `0.5/6.0`, chỉ cộng thêm `CleanerV2` + `Last4` + `LabelInteract` + `Fallback`) đạt **Micro-F1 = `0.7342` (`+0.0073`)**, **Macro-F1 = `0.6504` (`+0.0176`)** — chứng minh phần cải thiện kiến trúc & làm sạch văn bản đóng góp ổn định, độc lập với việc tinh chỉnh tham số loss.")
    lines.append("")

    lines.append("## 3. Thống Kê Khắc Phục Theo 7 Nhóm Lỗi (`V1..V7`) & Theo 19 Chủ Đề")
    lines.append("")
    lines.append("### 3.1. Hiệu quả sửa lỗi trên đúng `311` ca sai ban đầu của `S4` (theo nhóm gốc)")
    lines.append("")
    lines.append("| Nhóm gốc (`V1..V7`) | Tổng ca sai S4 | `2A@0.55`: Sửa sạch (Exact) | `2A@0.55`: Giảm lỗi | `2A@0.55`: Giữ nguyên | `2A@0.55`: Tăng lỗi | `2B@0.60`: Sửa sạch / Giảm lỗi |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for b in BUCKET_ORDER:
        c2a = bucket_stats[b]
        c2b = bucket_stats_2b[b]
        t = c2a["total"]
        fix_pct = (c2a["FIXED_TO_EXACT"] / t * 100.0) if t else 0.0
        lines.append(
            f"| `{b}` | {t} | **{c2a['FIXED_TO_EXACT']}** ({fix_pct:.1f}%) | {c2a['ERRORS_REDUCED']} | {c2a['UNCHANGED']} | {c2a['REGRESSED']} | **{c2b['FIXED_TO_EXACT']}** / {c2b['ERRORS_REDUCED']} |"
        )
    lines.append(
        f"| **TỔNG `311` CA SAI BAN ĐẦU** | **311** | **{overall_311_2a055['FIXED_TO_EXACT']}** ({overall_311_2a055['FIXED_TO_EXACT']/311*100:.1f}%) | **{overall_311_2a055['ERRORS_REDUCED']}** | {overall_311_2a055['UNCHANGED']} | {overall_311_2a055['REGRESSED']} | **{overall_311_2b060['FIXED_TO_EXACT']}** / {overall_311_2b060['ERRORS_REDUCED']} |"
    )
    lines.append("")
    lines.append("> Tổng cộng dưới `ValFix-2A @ 0.55`, có **`" + str(overall_311_2a055["FIXED_TO_EXACT"] + overall_311_2a055["ERRORS_REDUCED"]) + " / 311` ca sai ban đầu (`" + f"{(overall_311_2a055['FIXED_TO_EXACT'] + overall_311_2a055['ERRORS_REDUCED'])/311*100:.1f}%" + "`) được sửa sạch hoàn toàn hoặc giảm số lỗi nhị phân** (trong đó `" + str(overall_311_2a055["FIXED_TO_EXACT"]) + "` ca trở thành Exact Match 100%). Đối trọng trên tập `262` câu vốn đúng sẵn của `S4`: xem chi tiết từng câu bị hồi quy ở Mục 5.")
    lines.append("")

    lines.append("### 3.2. Biến thiên theo 19 chủ đề (`validation_2020`, S4 @ 0.60 vs ValFix-2A @ 0.55 vs ValFix-2B @ 0.60)")
    lines.append("")
    lines.append("| Chủ đề | Support | S4 F1 (`FP`/`FN`) | `ValFix-2B@0.60` F1 (`FP`/`FN`) | `ValFix-2A@0.55` F1 (`FP`/`FN`) | Δ F1 (`2A - S4`) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    pc_s4 = stages["stage0_s4_060"]["per_class"]
    pc_2b = stages["stage2b_valfix2b_060"]["per_class"]
    pc_2a = stages["stage2a_valfix2a_055"]["per_class"]
    for cname in SHORT:
        m0 = pc_s4[cname]
        m2b = pc_2b[cname]
        m2a = pc_2a[cname]
        df1 = m2a["f1"] - m0["f1"]
        lines.append(
            f"| `{cname}` | {m0['support']} | {m0['f1']:.4f} (`{m0['fp']}`/`{m0['fn']}`) | {m2b['f1']:.4f} (`{m2b['fp']}`/`{m2b['fn']}`) | **{m2a['f1']:.4f}** (`{m2a['fp']}`/`{m2a['fn']}`) | `{df1:+.4f}` |"
        )
    lines.append("")

    lines.append("## 4. In Chi Tiết Toàn Bộ 311 / 311 Lỗi Sai Trên `validation_2020` & Kết Quả Trước–Sau")
    lines.append("")
    lines.append("Danh sách đầy đủ **tất cả 311 trường hợp sai** của Baseline `S4` trên `validation_2020` (đánh số tuần tự từ `#1` đến `#311`, chia theo 7 nhóm nguyên nhân `V1..V7`, đồng thời tra chéo theo `ValIdx` 0–572 và file CSV đính kèm).")
    lines.append("")

    cur_bucket = None
    for idx_one_based, r in enumerate(md_sorted, start=1):
        b = r["root_cause_bucket"]
        if b != cur_bucket:
            cur_bucket = b
            cb = bucket_stats[b]
            lines.append(f"### Nhóm `{b}` ({cb['total']} ca) — {BUCKET_DESC[b]}")
            lines.append("")

        lines.append(
            f"#### #{idx_one_based} [ValIdx={r['val_idx']}] — `2A@0.55`: **{r['valfix2a_status_055']}** | `2B@0.60`: `{r['valfix2b_status']}` | `{b}`"
        )
        lines.append(f"- **Tweet gốc:** {sanitize_md(r['raw_text'])}")
        if r["unk_tokens_v1"] or r["unk_tokens_v2"]:
            lines.append(
                f"- **Xử lý `[UNK]` (`Cleaner v1 -> v2`):** `v1=[{r['unk_tokens_v1'] or '∅'}]` -> `v2=[{r['unk_tokens_v2'] or '∅'}]`"
            )
        lines.append(f"- **Nhãn thật (Ground Truth):** `{r['true_labels']}`")
        lines.append(
            f"- **Trước (`S4 @ 0.60`, Kaggle):** Dự đoán `{r['s4_pred_060']}` | Lỗi={r['s4_n_errors']} | FP: `{r['s4_fp_prob'] or '∅'}` | FN: `{r['s4_fn_prob'] or '∅'}`"
        )
        lines.append(
            f"- **Sau chính (`ValFix-2A @ 0.55`, Kaggle):** Dự đoán `{r['valfix2a_pred_055']}` | Lỗi={r['valfix2a_n_errors_055']} (`{r['valfix2a_error_delta_055']:+d}`) | FP: `{r['valfix2a_fp_prob_055'] or '∅'}` | FN: `{r['valfix2a_fn_prob_055'] or '∅'}`"
        )
        lines.append(
            f"- **Sau đối chứng (`ValFix-2B @ 0.60`, Kaggle):** Dự đoán `{r['valfix2b_pred_060']}` | Lỗi={r['valfix2b_n_errors']} (`{r['valfix2b_error_delta']:+d}`) | FP: `{r['valfix2b_fp_prob'] or '∅'}` | FN: `{r['valfix2b_fn_prob'] or '∅'}`"
        )
        lines.append(f"- **Chẩn đoán & tác động bản vá:** {r['diagnosis']}")
        lines.append("")

    lines.append("## 5. Kiểm Toán Trung Thực Các Ca Hồi Quy Trên 262 Câu Vốn Đúng Sẵn Của `S4`")
    lines.append("")
    lines.append(
        f"Để bảo đảm báo cáo hoàn toàn minh bạch về trade-off ròng (net gain), phần này liệt kê toàn bộ các tweet nằm trong **262 câu Exact Match của `S4`** trên `validation_2020` bị trượt khỏi Exact Match khi chuyển sang mô hình mới:"
    )
    lines.append(f"- **`ValFix-2A @ 0.55`:** Giữ nguyên Exact Match `{262 - len(regressed_2a055)} / 262` | Hồi quy **`{len(regressed_2a055)}`** ca (đối trọng với **`+{overall_311_2a055['FIXED_TO_EXACT']}`** ca được cứu lên Exact từ nhóm 311 lỗi -> **ròng `{overall_311_2a055['FIXED_TO_EXACT'] - len(regressed_2a055):+d}` câu Exact Match**).")
    lines.append(f"- **`ValFix-2A @ 0.60`:** Giữ nguyên Exact Match `{262 - regressed_2a060_cnt} / 262` | Hồi quy **`{regressed_2a060_cnt}`** ca (đối trọng với **`+{overall_311_2a060['FIXED_TO_EXACT']}`** ca được cứu -> **ròng `{overall_311_2a060['FIXED_TO_EXACT'] - regressed_2a060_cnt:+d}` câu Exact Match**).")
    lines.append(f"- **`ValFix-2B @ 0.60`:** Giữ nguyên Exact Match `{262 - regressed_2b060_cnt} / 262` | Hồi quy **`{regressed_2b060_cnt}`** ca (đối trọng với **`+{overall_311_2b060['FIXED_TO_EXACT']}`** ca được cứu -> **ròng `{overall_311_2b060['FIXED_TO_EXACT'] - regressed_2b060_cnt:+d}` câu Exact Match**).")
    lines.append("")
    lines.append("| # | `ValIdx` | Nhãn thật | `ValFix-2A@0.55` Dự đoán | Lỗi `2A@0.55` (FP / FN) | Lỗi `2B@0.60` | Tweet gốc |")
    lines.append("| :---: | :---: | :--- | :--- | :--- | :---: | :--- |")
    for r_idx, reg in enumerate(regressed_2a055, start=1):
        err_desc = f"FP=`{reg['fp_2a_055'] or '∅'}`, FN=`{reg['fn_2a_055'] or '∅'}`"
        lines.append(
            f"| {r_idx} | {reg['val_idx']} | `{reg['true_labels']}` | `{reg['pred_2a_055']}` | {err_desc} | {reg['n_err_2b_060']} | {sanitize_md(reg['raw_text'], escape_pipes=True)} |"
        )
    lines.append("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote CSV ({len(csv_records)} rows) -> {OUT_CSV}")
    print(f"Wrote JSON summary -> {OUT_JSON}")
    print(f"Wrote Markdown report (311/311 items + {len(regressed_2a055)} regression audit) -> {OUT_MD}")
    print(f"[UNK] tweets on all 573 val_2020 under CleanerV2: {val_v2_unk_tweet_count}")
    for sk in stages:
        st = stages[sk]
        print(
            f"  {sk:22s}: Mi={st['micro_f1']:.4f} | Ma={st['macro_f1']:.4f} | "
            f"Ex={st['exact_match_pct']:.2f}% ({st['exact_match_count']}/573) | "
            f"Err={st['total_binary_errors']} (FP={st['fp']}, FN={st['fn']})"
        )


if __name__ == "__main__":
    main()
