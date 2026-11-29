# Download the chosen SpamAssassin collections
#  turn each email into a CSV row.

import argparse
import csv
import hashlib
import json
import shutil
import tarfile
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import urlopen

SOURCE_URL = "https://spamassassin.apache.org/old/publiccorpus/"

ARCHIVES = {
    "20030228_easy_ham.tar.bz2": 0,  # legit
    "20030228_easy_ham_2.tar.bz2": 0, # legit
    "20030228_hard_ham.tar.bz2": 0,  # legit
    "20030228_spam.tar.bz2": 1, # spam
    "20050311_spam_2.tar.bz2": 1,  # spam
}


# HTML reader calls these methods as it finds tags and text.
# Keep the message words but leave out scripts and CSS rules.

class EmailHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.hidden = True

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.hidden = False

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def grabMailPacks(packDir):
    packDir.mkdir(parents=True, exist_ok=True)
    fetched_bits = []
    for pack_name in ARCHIVES:
        disk_spot = packDir / pack_name
        srcLink = SOURCE_URL + pack_name
        
        # Reuse complete downloads
        # failed downloads shouldnt look like a finished file
        
        if not disk_spot.exists():
            print(f"Downloading {pack_name}...", flush=True)
            half_file = disk_spot.with_suffix(disk_spot.suffix + ".part")
            with urlopen(srcLink, timeout=60) as coming_in, half_file.open("wb") as save_here:
                shutil.copyfileobj(coming_in, save_here)
            half_file.replace(disk_spot)

        # Save the original URL and a hash so the team can identify the exact download.
        pack_bytes = disk_spot.read_bytes()
        fp = hashlib.sha256(pack_bytes).hexdigest()
        originBits = {
            "filename": pack_name,
            "url": srcLink,
            "sha256": fp,
            "size_bytes": disk_spot.stat().st_size,
        }
        fetched_bits.append(originBits)
    noteSpot = packDir / "downloads.json"
    note_txt = json.dumps(fetched_bits, indent=2) + "\n"
    noteSpot.write_text(note_txt, encoding="utf-8")


def read_one_msg(raw_msg):
    msg = BytesParser(policy=policy.default).parsebytes(raw_msg)
    subj = str(msg.get("Subject", "")).strip()
   
    # Some emails have plain text and HTML copies of the same message.
    # Read just 1 copy --> plain text, no attached files as the body.
   
    msg_part = msg.get_body(preferencelist=("plain", "html"))
    body_txt = ""
    if msg_part is not None:
        try:
            body_txt = msg_part.get_content()
        except (LookupError, UnicodeError):
            # Older emails sometimes give a broken encoding name. Keep what we can read.
            msg_bytes = msg_part.get_payload(decode=True) or b""
            body_txt = msg_bytes.decode("utf-8", errors="replace")
        if msg_part.get_content_type() == "text/html":
            html_bits = EmailHTMLParser()
            html_bits.feed(body_txt)
            html_bits.close()
            body_txt = " ".join(html_bits.parts)
    body_txt = body_txt.strip()
    
    # subject/body format we agreed on
    if subj:
        return f"Subject: {subj}\nBody: {body_txt}"
    return body_txt


def packsToTable(packDir, csv_spot):
    # Check for missing inputs before creating an incomplete output file.
    for pack_name in ARCHIVES:
        if not (packDir / pack_name).is_file():
            raise FileNotFoundError(f"Missing {pack_name}. Run this script with --download first.")
    csv_spot.parent.mkdir(parents=True, exist_ok=True)
    tag_tally = {0: 0, 1: 0}
    
    with csv_spot.open("w", encoding="utf-8", newline="") as csv_fh:
        row_pen = csv.writer(csv_fh)
        row_pen.writerow(["email_id", "text", "label"])
        
        for pack_name, tag in ARCHIVES.items():
            pack_n = 0
            packStem = pack_name.removesuffix(".tar.bz2")
            
            # Read directly from the archive
            
            with tarfile.open(packDir / pack_name, "r:bz2") as pack:
                pack_items = pack.getmembers()
                pack_items.sort(key=lambda piece: piece.name)  # CSV row order kept the same each run.
                
                for piece in pack_items:
                    short_name = Path(piece.name).name
                    front_num = short_name.split(".")[0]
                    # The corpus names emails with numbers
                    # Skip foldrs and metadata files
                    if not piece.isfile() or not front_num.isdigit():
                        continue
                    with pack.extractfile(piece) as msg_fh:
                        msgText = read_one_msg(msg_fh.read())
                    
                    # Include collection bc different archives can reuse filenams
                    
                    mid = f"{packStem}/{short_name}"
                    row_pen.writerow([mid, msgText, tag])
                    tag_tally[tag] += 1
                    pack_n += 1
            
            print(f"Parsed {pack_n} emails from {pack_name}", flush=True)
    
    print(f"Saved {sum(tag_tally.values())} emails: {tag_tally[0]} legitimate, {tag_tally[1]} spam.")
    print(f"Unfinished data: {csv_spot}. Not cleaned, split, or ready for final training.")


def get_stuff_ready():
    
    # Find the project from this file
    baseHere = Path(__file__).resolve().parents[2]
    
    flags = argparse.ArgumentParser(description="Read SpamAssassin emails; no cleaning or splitting yet.")
    flags.add_argument("--download", action="store_true", help="Download any missing archives first.")
    flags.add_argument("--raw-dir", type=Path, default=baseHere / "data" / "raw")
    flags.add_argument("--output", type=Path, default=baseHere / "data" / "processed" / "parsed.csv")
    chosen = flags.parse_args()
    # Parsed data is unfinished --> should not replace frozen splits
    
    frozenNames = {"train.csv", "val.csv", "test.csv"}
    
    if chosen.output.name in frozenNames:
        flags.error("Use a preview filename such as parsed.csv ... train/val/test are reserved")
    
    if chosen.download:
        grabMailPacks(chosen.raw_dir)
    packsToTable(chosen.raw_dir, chosen.output)


if __name__ == "__main__":
    get_stuff_ready()
