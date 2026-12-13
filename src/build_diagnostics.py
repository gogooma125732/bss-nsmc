#!/usr/bin/env python3
"""Versioned, explicitly provisional Korean semantic-pair pilot."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

NOUN_PAIRS = [
    ("연기", "이야기"), ("음악", "결말"), ("영상", "전개"), ("대사", "연출"),
    ("캐릭터", "분위기"), ("촬영", "편집"), ("액션", "긴장감"), ("유머", "장면"),
    ("초반부", "후반부"), ("배경", "설정"),
    ("속도감", "감정선"), ("배우", "주인공"), ("악역", "조연"), ("장르", "소재"),
    ("구성", "미장센"), ("리듬", "음향"), ("색감", "메시지"), ("서사", "각본"),
    ("반전", "몰입감"), ("완성도", "호흡"),
]


def particle(noun, consonant, vowel):
    last = ord(noun[-1])
    if not (0xAC00 <= last <= 0xD7A3):
        raise ValueError(f"Expected Hangul noun: {noun}")
    return noun + (consonant if (last - 0xAC00) % 28 else vowel)


def make_pair(pair_id, text, paired_text, label, paired_label, phenomenon, transformation,
              lexical_cues, negation_scope, contrast_structure, split, template_id, lexical_group,
              expected_relation, review_notes):
    return {"pair_id": pair_id, "text": text, "paired_text": paired_text,
            "label": label, "paired_label": paired_label, "phenomenon": phenomenon,
            "transformation": transformation, "lexical_cues": lexical_cues,
            "negation_scope": negation_scope, "contrast_structure": contrast_structure,
            "source": "author_constructed_v1", "validation_status": "provisional",
            "label_basis": "author_provisional", "split": split, "template_id": template_id,
            "lexical_group": lexical_group, "expected_relation": expected_relation,
            "review_notes": review_notes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (a, b) in enumerate(NOUN_PAIRS):
        split = "pilot_dev" if index < 10 else "reserved_final"
        group = "A" if index < 10 else "B"
        a_ga, a_neun = particle(a, "이", "가"), particle(a, "은", "는")
        b_ga, b_neun = particle(b, "이", "가"), particle(b, "은", "는")
        presence_template = "N_presence_dev" if split == "pilot_dev" else "N_presence_final"
        scope_template = "N_scope_dev" if split == "pilot_dev" else "N_scope_final"
        order_template = "C_order_dev" if split == "pilot_dev" else "C_order_final"
        relation_template = "C_relation_dev" if split == "pilot_dev" else "C_relation_final"
        if split == "pilot_dev":
            presence = (f"{a_ga} 좋았다.", f"{a_ga} 좋지 않았다.")
            scope = (f"{a_ga} 좋지 않았고 {b_neun} 괜찮았다.", f"{a_neun} 좋았고 {b_ga} 괜찮지 않았다.")
            order = (f"{a_neun} 좋았지만 {b_neun} 별로였다.", f"{b_neun} 별로였지만 {a_neun} 좋았다.")
            relation = (f"{a_neun} 좋았고 {b_neun} 별로였다.", f"{a_neun} 좋았지만 {b_neun} 별로였다.")
        else:
            presence = (f"전체적으로 {a_ga} 좋았다.", f"전체적으로 {a_ga} 좋지는 않았다.")
            scope = (f"{a_ga} 만족스럽지 않고 {b_neun} 인상적이었다.", f"{a_neun} 만족스러웠고 {b_ga} 인상적이지 않았다.")
            order = (f"{a_neun} 괜찮았지만 {b_neun} 실망스러웠다.", f"{b_neun} 실망스러웠지만 {a_neun} 괜찮았다.")
            relation = (f"{a_neun} 괜찮았고 {b_neun} 실망스러웠다.", f"{a_neun} 괜찮았지만 {b_neun} 실망스러웠다.")
        rows.append(make_pair(f"N-P-{index:02d}", *presence, 1, 0, "negation_presence", "insert_predicate_negation",
                              "positive_word_retained", "predicate_a", "none", split, presence_template, group,
                              "meaning_changing_candidate", "Is negated praise necessarily negative?"))
        rows.append(make_pair(f"N-S-{index:02d}", *scope, 0, 0, "negation_scope", "move_negation_between_clauses",
                              "positive_words_retained", "a_to_b", "same_clause_order", split, scope_template, group,
                              "overall_label_preserving_candidate", "Overall polarity may be ambiguous; verify both labels."))
        rows.append(make_pair(f"C-O-{index:02d}", *order, 0, 1, "contrast_clause_order", "swap_contrast_clause_order",
                              "positive_and_negative_words_retained", "none", "adversative_order_swap", split, order_template, group,
                              "meaning_changing_candidate", "Clause order need not reverse sentiment; verify both labels."))
        rows.append(make_pair(f"C-R-{index:02d}", *relation, 0, 0, "contrast_relation", "change_and_to_but",
                              "positive_and_negative_words_retained", "none", "additive_to_adversative", split, relation_template, group,
                              "overall_label_preserving_candidate", "Discourse relation may change emphasis; verify labels."))
    frame = pd.DataFrame(rows)
    assert frame.pair_id.is_unique and len(frame) == 80
    assert frame[frame.split.eq("pilot_dev")].lexical_group.eq("A").all()
    assert frame[frame.split.eq("reserved_final")].lexical_group.eq("B").all()
    path = args.out / "pilot_pairs_v2.csv"
    frame.to_csv(path, index=False)
    review = frame[["pair_id", "text", "paired_text", "label", "paired_label", "phenomenon", "transformation", "split", "review_notes"]].copy()
    for column in ("human_label_text", "human_label_paired", "relation_valid", "ambiguity_or_noise", "reviewer", "human_notes"):
        review[column] = ""
    review["human_validation_status"] = "pending"
    review.to_csv(args.out / "review_sheet_v2.csv", index=False)
    manifest = {"version": "pilot-v2", "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "rows": len(frame), "validation_status": "all provisional", "source": "author_constructed_v1",
                "split_counts": frame.split.value_counts().to_dict(), "phenomenon_counts": frame.phenomenon.value_counts().to_dict(),
                "lexical_and_template_separation": "dev uses noun group A and dev templates; reserved_final uses disjoint noun group B and final templates",
                "evaluation_policy": "only pilot_dev may be explored until human label validation; reserved_final remains untouched"}
    (args.out / "manifest_v2.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__": main()
