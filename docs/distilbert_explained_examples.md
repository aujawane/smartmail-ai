# DistilBERT Explained Examples (Supplement)

**Added by:** Aditya (integration), 29 November 2026
**Complements:** Srishti's [`distilbert_analysis.md`](distilbert_analysis.md), which is unchanged
**Model:** frozen DistilBERT checkpoint `models/distilbert/base_seed42` (epoch 1, threshold 0.5)
**Data:** validation split only. No test-set labels, predictions or metrics were used.

MASTER_PLAN asks for five explained cases. Srishti's analysis explains two synthetic emails with measured perturbations. It also describes two real validation errors, but without email IDs or measurements. This supplement adds three real validation errors with measurements, bringing the total to five distinct, explained emails.

## Method

- **Masking.** In the part of the email the model actually sees (the first 256 tokens), each distinct word is replaced by `[MASK]`, one word at a time, wherever it occurs in that part. The `Subject:` and `Body:` labels are never masked. The change in spam probability is recorded.
- **Shift toward the correct label.** For a legitimate email this is the decrease in spam score; for spam it is the increase. A **flip** means that masking that word alone moves the prediction to the correct side of 0.5.
- **Repeated words.** Masking a word that appears several times is a larger edit than masking a word that appears once, so the number of occurrences masked is recorded with each result.
- **Measured versus hypothesis.** Each example separates *measured* results, which come from the files below, from *possible explanations*, which are hypotheses that were not tested.
- **What it shows.** These are perturbation-sensitivity results. They show how the score reacts to edits, not why the model made its prediction.

Measurements: [`reports/analysis/explained_examples_masking.csv`](../reports/analysis/explained_examples_masking.csv) (every visible word of the three real errors) and [`reports/analysis/synthetic_examples_recheck.csv`](../reports/analysis/synthetic_examples_recheck.csv) (Srishti's synthetic perturbations, rerun). Reproduce with `python -m src.analysis.explained_examples`, which checks `val.csv` against the manifest, refuses `test.csv`, and confirms that each recomputed score matches the saved validation prediction.

## The Five Examples

| # | Email | Source | Actual | Prediction (spam score) | Correct? | Explained in |
|---|---|---|---|---|---|---|
| 1 | Project meeting | **Synthetic**, written by Srishti; not in the dataset | Legitimate (intended) | Spam (0.9818) | No | Srishti's analysis, rechecked below |
| 2 | Free prize | **Synthetic**, written by Srishti; not in the dataset | Spam (intended) | Spam (0.9971) | Yes | Srishti's analysis, rechecked below |
| 3 | `20030228_easy_ham/00377.6adf708637c5f1dac1822d80ad0a5740` | **Real** validation email | Legitimate | Spam (0.9327) | No, false positive | This document |
| 4 | `20050311_spam_2/01337.e490c19d9987a1532dd2e8f1a2e76fdc` | **Real** validation email | Spam | Legitimate (0.1434) | No, false negative | This document |
| 5 | `20050311_spam_2/00047.3c90d41f59137916d6b80e6f8e16ccba` | **Real** validation email | Spam | Legitimate (0.0329) | No, false negative | This document |

The synthetic examples are not dataset errors. Their labels are the labels Srishti intended when she wrote them.

## Examples 1 and 2: Srishti's Synthetic Emails (rechecked)

Srishti's explanations and wording are in [`distilbert_analysis.md`](distilbert_analysis.md), sections 2 and "Word-Masking Analysis". All eight perturbations she reports were rerun with the frozen checkpoint, and **all eight reproduce her published scores** (within 1e-5):
- **Project meeting:** removing "Project", replacing "assignment" with "project", masking "Project" and masking "assignment".
- **Free prize:** removing "Free", masking "Free", masking "Click" and masking "reward".

One measured detail from her numbers: for the Project meeting email, *removing* "Project" raised the spam score (+0.0051), while *masking* it lowered the score (−0.1468). The measured effect of a word therefore depends on how it is removed.

## Example 3: Short Personal Note Classified as Spam (real, false positive)

**Email:** `20030228_easy_ham/00377.6adf708637c5f1dac1822d80ad0a5740` (72 characters, 21 tokens, not truncated). It is a two-word subject and a one-line body asking the recipient to use a different address, followed by the sender's sign-off. The text is not quoted here because the sign-off is a personal name. The sign-off is recorded as `[signature]` in the masking CSV; the full text is in `val.csv` under this ID.

**Measured:**

- **Prediction:** spam score 0.9327, so the frozen model predicts spam. The actual label is legitimate.
- **Every word pushes toward spam.** All 7 words were masked, one at a time, and every single mask lowered the spam score, by between 0.091 ("prerogatively") and 0.431 ("please").
- **Largest decreases:** "please" (0.9327 to 0.5012) and "address" (0.9327 to 0.5096). Neither mask flips the prediction; both remain just above 0.5.

**Possible explanation (hypothesis, not tested):**

- **No single cue.** No single word explains the prediction: every word contributes and no single mask is enough.
- **Request wording.** A very short message asking the reader to use an address may resemble the request wording common in spam.
- **Short emails generally.** This matches a weakness measured on validation: emails under 400 characters have a 3.4% error rate (3 of 88, all false positives), versus 1.6% for longer emails (see [`distilbert_handoff.md`](distilbert_handoff.md), Known Limitations). Srishti's synthetic Project meeting email is another short legitimate message scored as spam.

## Example 4: Event Promotion Missed as Spam (real, false negative)

**Email:** `20050311_spam_2/01337.e490c19d9987a1532dd2e8f1a2e76fdc`. A promotion for a New York nightclub event ("Password: Soleil"), with a TV casting call, a happy hour, a free dinner buffet and half-price drinks.
- **Length:** 895 characters and 260 tokens. The model sees the first 886 characters, so almost the whole message.

**Measured:**

- **Prediction:** spam score 0.1434, so the model predicts legitimate. The actual label is spam.
- **Only two masks flip the prediction** (of 82 words tested):
  - "soleil", masked at 5 occurrences: 0.1434 to 0.5753.
  - "the", masked at 5 occurrences: 0.1434 to 0.5496.
- **Other large increases** come from repeated event details: "password" (3 occurrences, +0.270), "thursday" (2, +0.223) and "tomorrow" (2, +0.192).
- **Promotional words push slightly toward spam.** Masking them slightly *lowers* the spam score: "free" (−0.018), "exclusive" (−0.023), "price" (−0.030), "happy" (−0.016).

**Possible explanation (hypothesis, not tested):**

- **Event details outweigh promotional words.** The model treats the promotional words as weak spam signals, but they are outweighed by the event-specific details (a venue password, weekday and date). Those details may resemble legitimate event announcements in the training data.
- **Caution about the flips.** Both flips come from words masked five times, which are large edits. The flip from masking "the" shows that the score is sensitive to large edits in general, not that "the" carries meaning.

## Example 5: Script-Heavy HTML Spam Missed (real, false negative)

**Email:** `20050311_spam_2/00047.3c90d41f59137916d6b80e6f8e16ccba`, subject "I Can't Wait Anymore!"
- **Length:** 9,145 characters and 6,663 tokens. The model sees only the first 777 characters (about 8.5%).
- **What the model sees:** an HTML header, the comment `<!-- saved from url=(0022)http://internet.e-mail -->`, and JavaScript that disables right-clicking.
- **The rest of the email** continues with script, including an escaped character table, and contains little readable text.

**Measured:**

- **Prediction:** spam score 0.0329, so the model predicts legitimate. The actual label is spam.
- **One flip:** masking the single occurrence of "url", in the HTML comment, raises the score from 0.0329 to 0.6433. This is the only one of 51 words whose mask flips the prediction.
- **Most words matter little:** only 7 of 51 masks change the score by more than 0.05. The next largest increase is "netscape" (+0.092).
- **Near-duplicate email:** validation email `20050311_spam_2/00046.96a19afe71cd6f1f14c96293557a49ff` (subject "Do you Remember Me?") starts with the same HTML and script. It is also missed, with spam score 0.0149. Masking "url" there raises the score by 0.332 without flipping it (from [`validation_error_supplement.csv`](../reports/analysis/validation_error_supplement.csv)).

**Possible explanation (hypothesis, not tested):**

- **No readable sales text in view.** Most of the visible input is program code with no sales language, so the model may treat it like technical content in legitimate mailing-list mail. The spam payload may be encoded in the script; it was not decoded here.
- **Unexplained sensitivity.** The large effect of one masked "url" is a measured sensitivity that this analysis does not explain.

## Measured Evidence for Srishti's Two Real Validation Errors (not counted above)

Srishti's analysis (section 3 and `reports/analysis/error_cases.csv`) describes two real false positives without email IDs. Their subjects and scores identify them in the validation set. The existing supplement measured the masks for each word that move the score most toward the correct label. Her hypotheses about other words were not measured individually.

| Srishti's case | Validation email | Spam score | Largest measured shifts toward legitimate (score decrease) | Any single mask flips? |
|---|---|---|---|---|
| Cash Flow newsletter | `20030228_hard_ham/00166.3f2f67be8df73f6566634579b2a4a5a6` | 0.6748 | "you" −0.532, "cash" −0.424, "unsubscribe" −0.277 | Yes |
| Back-to-school promotion | `20030228_hard_ham/00168.f8f56df10d37e1b1a50747cf9708e8b4` | 0.9942 | "you" −0.028, "buy" −0.014, "school" −0.008 | No |

What these measurements show:
- **Cash Flow newsletter.** The measured shifts for "unsubscribe" and "cash" are consistent with Srishti's suggestion that subscription and financial wording contributed.
- **Back-to-school promotion.** No single word moves the score by more than 0.03. The prediction is not sensitive to any one word, which these measurements can neither confirm nor rule out as support for her explanation.

## Limitations

- These are perturbation-sensitivity measurements on one checkpoint, one seed and validation data only. They do not establish causes.
- Masking a frequent word edits the text in several places. Large shifts from words like "the" reflect the size of the edit, not the word's meaning.
- Truncation hides most of a long email. Masking can only test words in the visible first 256 tokens.
- Each example is a single email. The examples illustrate failure types; they do not measure how often each type occurs.
