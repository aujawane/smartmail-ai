# Check grouping and splitting with fake emails instead of changin frozen data.

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from split import linkPacks, spot_close_mail, makeSets


class TestSplitting(unittest.TestCase):
    def test_linked_packs(self):
        
        # A matches B, and B matches C. All three belong together even w/out an A/C match.
        
        packs = linkPacks([[0, 1], [0, 1, 2], [1, 2], [3]])
        self.assertEqual(packs, [0, 0, 0, 3])

    def test_close_mail_pairs(self):
        # The first 2 have different case and punctuation --> the prize email is unrelated.
        
        demo_texts = [
            "Subject: Project meeting\nBody: Please bring your notes to the library tomorrow.",
            "Subject: PROJECT MEETING\nBody: Please bring your notes to the library tomorrow!!!",
            "Subject: Prize winner\nBody: Claim your free cash reward immediately.",
        ]
        
        packs, hits = spot_close_mail(demo_texts)
        self.assertEqual(packs[0], packs[1])
        self.assertNotEqual(packs[0], packs[2])
        hitIds = []
        
        for aa, bb, sim in hits:
            hitIds.append((aa, bb))
        self.assertEqual(hitIds, [(0, 1)])

    def test_sets_add_up(self):
        # 100 emails + alternating labels. 
        # Each 2-email group has 1 spam and 1 legit message --> Can do 80/10/10
        
        stuff = []
        packs = []
        
        for num in range(100):
            stuff.append((f"mail-{num:03d}", f"Different message number {num}", num % 2))
            packs.append(num // 2)
        
        tbl = pd.DataFrame(stuff, columns=["email_id", "text", "label"])
        setsMade, whereAt = makeSets(tbl, packs)
        self.assertEqual(len(setsMade["train"]), 80)
        self.assertEqual(len(setsMade["val"]), 10)
        self.assertEqual(len(setsMade["test"]), 10)
        packHomes = {}
        
        for _, one in whereAt.iterrows():
            pack_no = one["group_id"]
            if pack_no in packHomes:
                self.assertEqual(one["split"], packHomes[pack_no])
            else:
                packHomes[pack_no] = one["split"]
        
        joined = pd.concat(setsMade.values())
        self.assertTrue(joined["email_id"].is_unique)
        self.assertEqual(set(joined["email_id"]), set(tbl["email_id"]))
        
        for chunk in setsMade.values():
            self.assertEqual(list(chunk.columns), ["email_id", "text", "label"])
            tally = chunk["label"].value_counts()
            self.assertEqual(tally[0], len(chunk) // 2)
            self.assertEqual(tally[1], len(chunk) // 2)

        # Running the split on reversed rows should make same sorted outputs
        
        again, againWhere = makeSets(tbl.iloc[::-1], packs[::-1])
        
        for which_one in setsMade:
            pd.testing.assert_frame_equal(setsMade[which_one], again[which_one])
        pd.testing.assert_frame_equal(whereAt, againWhere)

    def test_bad_input_sets(self):
        stuff = []
        for num in range(20):
            stuff.append((f"mail-{num}", f"Message {num}", num % 2))
        tbl = pd.DataFrame(stuff, columns=["email_id", "text", "label"])
        
        # 1 group cant be spread in ten folds without separating its emails
        
        with self.assertRaises(ValueError):
            makeSets(tbl, [0] * 20)
        tbl.loc[1, "text"] = tbl.loc[0, "text"]  # Exact copies --> handled by cleanup first.
        
        with self.assertRaises(ValueError):
            makeSets(tbl, list(range(20)))

    def test_frozen_stays_put(self):
        #file left in the output folder must survive an accidental rerun w/ot being changed
        run_file = Path(__file__).with_name("split.py")
        
        with tempfile.TemporaryDirectory() as scratch:
            saved_one = Path(scratch) / "train.csv"
            saved_one.write_text("already frozen\n")
            runOut = subprocess.run([sys.executable, str(run_file), "--output-dir", scratch], capture_output=True, text=True)
            self.assertEqual(runOut.returncode, 2)
            self.assertIn("already exist", runOut.stderr)
            self.assertEqual(saved_one.read_text(), "already frozen\n")


if __name__ == "__main__":
    unittest.main()
