# clean parsed emails

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
import pandas as pd


def tidyMsg(msgTxt):
    msgTxt = unicodedata.normalize("NFC", msgTxt) # keep accented letters consistent
    msgTxt = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[EMAIL]", msgTxt) # mask email addresses
    bits = []
    for bit in msgTxt.splitlines():
        bit = " ".join(bit.split())
        if bit:
            bits.append(bit)
    return "\n".join(bits)



def sortMailOut(mailTbl):
    cols_here = ["email_id", "text", "label"]
    if list(mailTbl.columns) != cols_here:
        raise ValueError("Expected columns: email_id,text,label")
    if mailTbl.isna().values.any():
        raise ValueError("Every row needs an ID, text, and a label.")

    nStart = len(mailTbl)
    blank_n = 0
    ids_done = set()
    mail_bits = []
    tag_lookup = {}
    clashes = set()

    for _, entry in mailTbl.sort_values("email_id").iterrows(): # same retained email each run
        mid = entry["email_id"]
        tag = entry["label"]
        if not mid.strip() or mid in ids_done:
            raise ValueError("Email IDs must be nonempty and unique.")
        if tag not in (0, 1):
            raise ValueError("Labels must be 0 or 1.")
        ids_done.add(mid)

        msgTxt = tidyMsg(entry["text"])
        inside_msg = re.sub(r"(?m)^(?:Subject|Body):[ \t]*", "", msgTxt)
        if not inside_msg.strip():  # headings by themselves arent an email
            blank_n += 1
            continue

        match_bit = " ".join(msgTxt.casefold().split())
        if match_bit not in tag_lookup:
            tag_lookup[match_bit] = tag
        elif tag_lookup[match_bit] != tag:
            clashes.add(match_bit)
        mail_bits.append((mid, msgTxt, tag, match_bit))

    goodStuff = []
    text_done = set()
    clash_n = 0
    rpt_n = 0
    ham_n = 0
    junk_n = 0
    for mid, msgTxt, tag, match_bit in mail_bits:
        if match_bit in clashes: # dont guess which conflicting label is right
            clash_n += 1
            continue
        if match_bit in text_done:
            rpt_n += 1
            continue
        text_done.add(match_bit)
        goodStuff.append((mid, msgTxt, tag))
        if tag == 0:
            ham_n += 1
        else:
            junk_n += 1

    readyTbl = pd.DataFrame(goodStuff, columns=cols_here)
    notes = {
        "stage": "cleaning_only",
        "dataset_frozen": False,
        "input_rows": nStart,
        "empty_rows_removed": blank_n,
        "conflicting_groups_removed": len(clashes),
        "conflicting_rows_removed": clash_n,
        "exact_duplicates_removed": rpt_n,
        "output_rows": len(readyTbl),
        "legitimate_rows": ham_n,
        "spam_rows": junk_n,
        "duplicate_rule": "Match after masking emails, ignoring case and whitespace.",
        "near_duplicates_checked": False,
    }
    return readyTbl, notes


def run_cleanup():
    base_here = Path(__file__).resolve().parents[2]
    flags = argparse.ArgumentParser(description="Clean parsed emails and remove exact duplicates.")
    flags.add_argument("--input", type=Path, default=base_here / "data" / "processed" / "parsed.csv")
    flags.add_argument("--output", type=Path, default=base_here / "data" / "processed" / "cleaned.csv")
    flags.add_argument("--report", type=Path, default=base_here / "reports" / "data_cleaning.json")
    pick = flags.parse_args()
    if pick.output.name in {"train.csv", "val.csv", "test.csv"}: # these names are for final splits
        flags.error("Use cleaned.csv; final split filenames are reserved for the next step.")

    mailTbl = pd.read_csv(pick.input, keep_default_na=False, dtype={"email_id": str, "text": str})
    readyTbl, notes = sortMailOut(mailTbl)
    if readyTbl.empty:
        raise ValueError("No usable emails remain after cleaning.")
    pick.output.parent.mkdir(parents=True, exist_ok=True)
    readyTbl.to_csv(pick.output, index=False, lineterminator="\n")
    notes["input_sha256"] = hashlib.sha256(pick.input.read_bytes()).hexdigest()
    notes["output_sha256"] = hashlib.sha256(pick.output.read_bytes()).hexdigest()
    pick.report.parent.mkdir(parents=True, exist_ok=True)
    pick.report.write_text(json.dumps(notes, indent=2) + "\n", encoding="utf-8")
    print(f"Kept {len(readyTbl)} of {len(mailTbl)} emails. Details: {pick.report}")
    print(f"Saved {pick.output}. Near-duplicate checks and splitting are still pending.")


if __name__ == "__main__":
    run_cleanup()
