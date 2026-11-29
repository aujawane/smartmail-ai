# check cleanup rules using made-up emails with expected results

import unittest
import pandas as pd
from clean import sortMailOut, tidyMsg


class TestCleaning(unittest.TestCase):
    def test_spacing_and_addrs(self):
        
        # Extra spaces disappear, 
        # the subject/body break stays, 
        # address is masked.

        exampleTxt = " Subject: Hi \r\nBody:  write to A.user@example.com \n\n"
        self.assertEqual(tidyMsg(exampleTxt), "Subject: Hi\nBody: write to [EMAIL]")

    def test_clues_stay(self):
        exampleTxt = "Subject: FREE!!!\nBody: Claim $500 at https://example.com/prize NOW!"
        
        # Cleaning shouldnt remove words, links, or punctuation bc they help detect spam.
        
        self.assertEqual(tidyMsg(exampleTxt), exampleTxt)

    def test_blank_and_repeat_msgs(self):
        
        # 1st two emails match after masking and ignoring case. 
        # Keep ID a,
        #remove the "headings only" message, 
        # keep the "separate prize message.
        
        little_tbl = pd.DataFrame([
            ("b", "Subject: Hi\nBody: Write to first@example.com", 0),
            ("a", "Subject: HI\nBody: Write to second@example.com", 0),
            ("c", "Subject:  \nBody:  ", 1),
            ("d", "Claim your prize!", 1),
        ], columns=["email_id", "text", "label"])
        
        doneTbl, checkNotes = sortMailOut(little_tbl)
        self.assertEqual(doneTbl["email_id"].tolist(), ["a", "d"])
        self.assertEqual(checkNotes["empty_rows_removed"], 1)
        self.assertEqual(checkNotes["exact_duplicates_removed"], 1)
        self.assertEqual(list(doneTbl.columns), ["email_id", "text", "label"])

    def test_label_mismatch(self):
        # Matching text has 2 different labels. Remove both copies (instead of guessing)
        little_tbl = pd.DataFrame([
            ("a", "Same message", 0),
            ("b", "SAME message", 1),
            ("c", "Another message", 0),
        ], columns=["email_id", "text", "label"])
        doneTbl, checkNotes = sortMailOut(little_tbl)
        self.assertEqual(doneTbl["email_id"].tolist(), ["c"])
        self.assertEqual(checkNotes["conflicting_groups_removed"], 1)
        self.assertEqual(checkNotes["conflicting_rows_removed"], 2)

    def test_backwards_rows(self):
        # Reversing input rows shouldnt change which copy is kept or the cleanup counts.
        
        little_tbl = pd.DataFrame([
            ("b", "Repeated message", 0),
            ("a", "Repeated message", 0),
            ("c", "Different message", 1),
        ], columns=["email_id", "text", "label"])
        
        front_run, checkNotes = sortMailOut(little_tbl)
        back_run, backStats = sortMailOut(little_tbl.iloc[::-1])
        pd.testing.assert_frame_equal(front_run, back_run)
        self.assertEqual(checkNotes, backStats)

    def test_bad_tags_and_ids(self):
        # These inputs break rules -->  cleanup should stop not save them
        
        little_tbl = pd.DataFrame([("a", "Message", 2)], columns=["email_id", "text", "label"])
        with self.assertRaises(ValueError):
        
            sortMailOut(little_tbl)
        
        little_tbl = pd.DataFrame([("a", "First", 0), ("a", "Second", 1)], columns=little_tbl.columns)
        with self.assertRaises(ValueError):
            sortMailOut(little_tbl)


if __name__ == "__main__":
    unittest.main()
