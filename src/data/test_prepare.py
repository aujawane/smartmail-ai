# Check email formats with small fake messages

import csv
import io
import tarfile
import tempfile
import unittest
from email.message import EmailMessage
from pathlib import Path
from unittest.mock import patch
from prepare import packsToTable, read_one_msg


class TestEmailParsing(unittest.TestCase):
    def test_plain_msg(self):
        # The subject + body should survive parsing, not the sender.
        rawBits = b"Subject: Meeting\nFrom: person@example.com\n\nBring your notes.\n"
        self.assertEqual(read_one_msg(rawBits), "Subject: Meeting\nBody: Bring your notes.")

    def test_no_subject(self):
        self.assertEqual(read_one_msg(b"\nJust the message."), "Just the message.")

    def test_html_words(self):
        
        # Keep visible words --> decode HTML symbols. leave out CSS and scripts.
        rawBits = (
            b"Content-Type: text/html; charset=utf-8\n\n"
            b"<style>hidden style</style><p>Offer &amp; details</p>"
            b"<script>hidden code</script>"
        )
        self.assertEqual(read_one_msg(rawBits), "Offer & details")

    def test_plain_over_html(self):
        # All 3 parts --> 1 email. Only plain-text body should be used.
        
        demoMsg = EmailMessage()
        demoMsg["Subject"] = "Notes"
        demoMsg.set_content("Plain message.")
        demoMsg.add_alternative("<p>HTML version.</p>", subtype="html")
        demoMsg.add_attachment(
            
            b"Secret attachment text", maintype="application",
            subtype="octet-stream", filename="notes.bin"
        )
        self.assertEqual(read_one_msg(demoMsg.as_bytes()), "Subject: Notes\nBody: Plain message.")

    def test_accent_bytes(self):
        # The encoded bytes spell the accented word cafe in both the subject and body.

        rawBits = (
            b"Subject: =?utf-8?q?Caf=C3=A9?=\n"
            b"Content-Type: text/plain; charset=utf-8\n"
            b"Content-Transfer-Encoding: quoted-printable\n\nMeet at the caf=C3=A9."
        )
        self.assertEqual(read_one_msg(rawBits), "Subject: Caf\u00e9\nBody: Meet at the caf\u00e9.")

    def test_odd_charset_and_blank(self):
        
        # broken encoding names should still allow the ordinary text to be recovered.
        
        rawBits = b"Content-Type: text/plain; charset=unknown-encoding\n\nStill readable."
        self.assertEqual(read_one_msg(rawBits), "Still readable.")
        self.assertEqual(read_one_msg(b""), "")

    def test_pack_tags_and_ids(self):
        
        # Build 2 small archives w same internal filenames. 
        # Checks archive labels, metadata filtering, and distinct IDs without real email data.
        
        toyPacks = {"legitimate.tar.bz2": 0, "spam.tar.bz2": 1}
        
        with tempfile.TemporaryDirectory() as sandbox:
            base_spot = Path(sandbox)
            for pack_name in toyPacks:
                with tarfile.open(base_spot / pack_name, "w:bz2") as smallPack:
                    for item_name in ("collection/00001.example", "collection/cmds"):
                        msg_bits = b"Subject: Example\n\nExample body."
                        slot = tarfile.TarInfo(item_name)
                        slot.size = len(msg_bits)
                        smallPack.addfile(slot, io.BytesIO(msg_bits))
            
            checkCsv = base_spot / "parsed.csv"
            
            # Swap archive list only for this test, restore real one later
            
            with patch.dict("prepare.ARCHIVES", toyPacks, clear=True):
                packsToTable(base_spot, checkCsv)
            
            with checkCsv.open(encoding="utf-8", newline="") as check_fh:
                csv_in = csv.DictReader(check_fh)
                things = list(csv_in)
                self.assertEqual(csv_in.fieldnames, ["email_id", "text", "label"])
            
            self.assertEqual(len(things), 2)
            self.assertEqual(things[0]["label"], "0")
            self.assertEqual(things[1]["label"], "1")
            self.assertNotEqual(things[0]["email_id"], things[1]["email_id"])
            
            for thing in things:
                self.assertEqual(thing["text"], "Subject: Example\nBody: Example body.")


if __name__ == "__main__":
    unittest.main()
