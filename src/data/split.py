# Keep similar emails together before making the fixed training, validation, and test sets.

import argparse
import hashlib
import json
import platform
from pathlib import Path
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors

SEED = 42
SIMILARITY = 0.95
COLUMNS = ["email_id", "text", "label"]


def linkPacks(closeBy):
    
    #value -1 --> email has not been put in a group yet
# Start with 1 email-->  follow its matches until whole group is founf
   
    bundles = [-1] * len(closeBy)
    
    for first_one in range(len(closeBy)):
        
        if bundles[first_one] != -1:
            continue
        bundles[first_one] = first_one
        todo = [first_one]
        
        # If A matches B and B matches C --> all stay in same splt
        
        while todo:
            now_at = todo.pop()
            for linked in closeBy[now_at]:
                if bundles[linked] == -1:
                    bundles[linked] = first_one
                    todo.append(int(linked))
    return bundles


def spot_close_mail(mail_texts):
    
    # Compare individual words and neighboring word pairs (only for finding copies)
    
    word_view = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
    wordGrid = word_view.fit_transform(mail_texts)
    
    # Cosine distance = 1 - similarity --> 0.05 dist. --> 0.95 similarity
    
    looker = NearestNeighbors(metric="cosine", radius=1 - SIMILARITY)
    looker.fit(wordGrid)
    
    gaps, closeBy = looker.radius_neighbors(wordGrid)
    twins = []
    
    for entry, close_list in enumerate(closeBy):
        gap_list = gaps[entry]
        for gap, next_one in zip(gap_list, close_list):
            if next_one > entry:  # Save A/B once instead of also doing B/A
                twins.append((entry, int(next_one), float(1 - gap)))
    
    return linkPacks(closeBy), sorted(twins)


def makeSets(mail_tbl, bundles):
    
    if list(mail_tbl.columns) != COLUMNS:
        raise ValueError("Expected columns: email_id,text,label")
    
    if mail_tbl.isna().values.any():
        raise ValueError("Missing vals in the input.")
    all_mids = mail_tbl["email_id"].tolist()
    
    if len(all_mids) != len(set(all_mids)):
        raise ValueError("Email IDs must be nonempty and unique.")

    # check agreed data rules before assigning email to a split
    
    txt_done = set()
    tag_tally = {0: 0, 1: 0}
    for _, entry in mail_tbl.iterrows():
        if not entry["email_id"].strip():
            raise ValueError("Email IDs must be nonempty and unique.")
        
        if not entry["text"].strip():
            raise ValueError("Empty text found, run clean.py first.")
        tag = entry["label"]
        
        if tag not in (0, 1):
            raise ValueError("Labels must be 0 or 1.")
        tag_tally[tag] += 1
        match_bit = " ".join(entry["text"].casefold().split())
        
        if match_bit in txt_done:
            raise ValueError("Exact repeats found, run clean.py first.")
        txt_done.add(match_bit)
    if len(bundles) != len(mail_tbl) or len(set(bundles)) < 10:
        raise ValueError("Need 1 group/row and at least 10 distinct groups.")
    if tag_tally[0] < 10 or tag_tally[1] < 10:
        raise ValueError("Need at least 10 emails of each label for the ten-fold split.")

    tempTbl = mail_tbl.copy()
    tempTbl["group_id"] = bundles
    tempTbl = tempTbl.sort_values("email_id")
    tempTbl = tempTbl.reset_index(drop=True)
    tempTbl["split"] = "train"
    
    foldMaker = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    
    # Make ten kinda balanced parts w/out separating groups
    # (1 for validation, 1 for testing. Leave the rest for training data)
    
    fold_bits = foldMaker.split(tempTbl, tempTbl["label"], tempTbl["group_id"])
    
    for round_num, (_, locs) in enumerate(fold_bits):
        if round_num == 0:
            tempTbl.loc[locs, "split"] = "val"
        elif round_num == 1:
            tempTbl.loc[locs, "split"] = "test"

    sets_out = {}
    
    for set_name in ["train", "val", "test"]:
        chunk = tempTbl[tempTbl["split"] == set_name]
        chunk = chunk[COLUMNS].reset_index(drop=True)
        if set(chunk["label"]) != {0, 1}:
            raise ValueError("A split is missing a class. Review group sizes before freezing.")
        sets_out[set_name] = chunk
    return sets_out, tempTbl[["email_id", "group_id", "split"]]


def freeze_these():
    
    baseSpot = Path(__file__).resolve().parents[2]
    flags = argparse.ArgumentParser(description="Group near duplicates and freeze local dataset splits.")
    flags.add_argument("--input", type=Path, default=baseSpot / "data" / "processed" / "cleaned.csv")
    flags.add_argument("--output-dir", type=Path, default=baseSpot / "data" / "processed")
    flags.add_argument("--report-dir", type=Path, default=baseSpot / "reports")
    
    chosen = flags.parse_args()
    
    # Team must use the same files after the experiment is frozen
    # A repeatability check should write to a separate folder.
    
    for set_name in ["train.csv", "val.csv", "test.csv", "manifest.json"]:
        if (chosen.output_dir / set_name).exists():
            flags.error("Split files already exist. Use a new --output-dir and --report-dir for a repeatability check.")

    mail_tbl = pd.read_csv(chosen.input, keep_default_na=False, dtype={"email_id": str, "text": str})
    mail_tbl = mail_tbl.sort_values("email_id")
    mail_tbl = mail_tbl.reset_index(drop=True)
    print(f"Checking {len(mail_tbl)} emails for near duplicates...", flush=True)
    
    bundles, twins = spot_close_mail(mail_tbl["text"])
    sets_out, wheres = makeSets(mail_tbl, bundles)
    
    # Check each detected pair against the actual assignments before saving the files.
    
    homeForMid = {}
    
    for _, entry in wheres.iterrows():
        homeForMid[entry["email_id"]] = entry["split"]
    pair_notes = []
    
    for a_side, b_side, closeness in twins:
        mid_a = mail_tbl.loc[a_side, "email_id"]
        mid_b = mail_tbl.loc[b_side, "email_id"]
        
        if homeForMid[mid_a] != homeForMid[mid_b]:
            raise ValueError("Near-duplicate pair crossed splits; nothing was frozen.")
        pair_notes.append((mid_a, mid_b, closeness))

    pack_sizes = {}
    
    for bundle in bundles:
        pack_sizes[bundle] = pack_sizes.get(bundle, 0) + 1
    multiN = 0
    bundleCount = 0
    for pack_len in pack_sizes.values():
        if pack_len > 1:
            multiN += 1
            bundleCount += pack_len
    near_notes = {
        "method": "TF-IDF word unigrams/bigrams, cosine similarity",
        "threshold": SIMILARITY,
        "token_pattern": r"(?u)\b\w+\b",
        "grouping": "Connected matches stay together, regardless of label.",
        "pair_count": len(twins),
        "total_groups": len(pack_sizes),
        "multi_email_groups": multiN,
        "grouped_emails": bundleCount,
        "largest_group": max(pack_sizes.values()),
        "limitation": "This similarity rule doesnt catch every possible paraphrase or edited copy.",
    }
    
    # Match the input to its cleanup report and check the original download hashes.
    
    # This prevents the manifest from describing a different version of the data.
    
    src_notes_path = baseSpot / "data" / "raw" / "downloads.json"
    tidy_notes_path = baseSpot / "reports" / "data_cleaning.json"
    src_packs = json.loads(src_notes_path.read_text())
    tidy_notes = json.loads(tidy_notes_path.read_text())
    in_fp = hashlib.sha256(chosen.input.read_bytes()).hexdigest()
    
    if in_fp != tidy_notes["output_sha256"]:
        raise ValueError("cleanup report does not match input. Run clean.py first.")
    
    for src_pack in src_packs:
        pack_spot = baseSpot / "data" / "raw" / src_pack["filename"]
        if hashlib.sha256(pack_spot.read_bytes()).hexdigest() != src_pack["sha256"]:
            raise ValueError(f"Archive does not match its recorded hash: {src_pack['filename']}")

    chosen.output_dir.mkdir(parents=True, exist_ok=True)
    chosen.report_dir.mkdir(parents=True, exist_ok=True)
    
    savedBits = {}
    
    for set_name, chunk in sets_out.items():
        csvSpot = chosen.output_dir / f"{set_name}.csv"
        chunk.to_csv(csvSpot, index=False, lineterminator="\n")
        savedBits[set_name] = {
            "filename": csvSpot.name,
            "sha256": hashlib.sha256(csvSpot.read_bytes()).hexdigest(),
            "rows": len(chunk),
            "legitimate": int((chunk["label"] == 0).sum()),
            "spam": int((chunk["label"] == 1).sum()),
            "fraction": len(chunk) / len(mail_tbl),
        }
        
        print(f"{set_name}: {len(chunk)} emails ({savedBits[set_name]['legitimate']} legit, {savedBits[set_name]['spam']} spam)")
    
    # version comes from 3 file hashes --> iudentical splits get the same version
    
    fp_chain = ""
    
    for saved_info in savedBits.values():
        fp_chain += saved_info["sha256"]
    set_ver = hashlib.sha256(fp_chain.encode()).hexdigest()[:12]
    
    manifest_bits = {
        "dataset": "SpamAssassin public corpus",
        "data_version": set_ver,
        "status": "frozen_local",
        "seed": SEED,
        "columns": COLUMNS,
        "labels": {"0": "legitimate", "1": "spam"},
        "source_url": "https://spamassassin.apache.org/old/publiccorpus/",
        "terms_url": "https://spamassassin.apache.org/old/publiccorpus/readme.html",
        "terms_note": "Offered for spam-filter testing; message copyrights remain with original senders.",
        "archives": src_packs,
        "cleaned_input_sha256": in_fp,
        "cleaning": tidy_notes,
        "near_duplicates": near_notes,
        "split_rule": "StratifiedGroupKFold: 10 folds, shuffle=True, seed=42; fold 0 val, fold 1 test, remaining folds train.",
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "files": savedBits,
    }
    
    manifest_spot = chosen.output_dir / "manifest.json"
    manifest_spot.write_text(json.dumps(manifest_bits, indent=2) + "\n", encoding="utf-8")
    
    #group IDs and similarity scores --> separate reports. Keep 3 agreed columns: email_id, text, and label.
    
    wheres.to_csv(chosen.report_dir / "data_assignments.csv", index=False, lineterminator="\n")
    twin_tbl = pd.DataFrame(pair_notes, columns=["email_id_a", "email_id_b", "cosine_similarity"])
    twin_tbl.to_csv(chosen.report_dir / "near_duplicate_pairs.csv", index=False, lineterminator="\n")
    
    quickNotes = {
        "data_version": set_ver,
        "rows": len(mail_tbl),
        "seed": SEED,
        "splits": savedBits,
        "near_duplicates": near_notes,
        "cross_split_near_duplicate_pairs": 0,
        "artifact_location": "Local only, no shared download loction found",
    }

    notes_spot = chosen.report_dir / "data_summary.json"
    notes_spot.write_text(json.dumps(quickNotes, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen locally: {set_ver}. Found {len(twins)} near duplicate pairs --> all stay within one split.")


if __name__ == "__main__":
    freeze_these()
