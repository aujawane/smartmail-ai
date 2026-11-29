CS 450 DistilBERT Analysis

1. Ablation Study: Number of Training Epochs
The model was compared after being trained for one epoch and two epochs. An epoch means one complete pass through the training dataset.
One Epoch
* Validation accuracy: 0.9814
* Spam F1 score: 0.9699
* False-positive rate: 0.0170
* Validation loss: 0.0610
Two Epochs
* Validation accuracy: 0.9814
* Spam F1 score: 0.9695
* False-positive rate: 0.0122
* Validation loss: 0.0922
Conclusion
The one-epoch model was selected because it had a slightly higher spam F1 score and lower validation loss. However, the difference between the two settings was very small, so one epoch was not dramatically better than two epochs. These are validation results, not final test results.

2. Perturbation Analysis
Perturbation analysis means changing or removing part of an email and observing how the model’s spam score changes. This shows how sensitive the model is to certain words. It does not prove that a specific word caused the model’s prediction.

Example 1: Short Project Meeting Email
This was a synthetic example created for testing and was not taken from the validation dataset.
* Intended label: Legitimate
* Model spam score: 0.9818
The model incorrectly gave this normal email a very high spam score.
One possible reason is that the email was short and included words such as “project” and “assignment.” The model was trained on older emails, so it may not recognize short modern messages very well.

Word Test: Removing “Project”
* Original spam score: 0.981846
* New spam score: 0.986961
* Change: +0.005115
Removing “Project” slightly increased the spam score. This shows that the model’s reaction to individual words is not always obvious.

Word Test: Changing “Assignment” to “Project”
* Original spam score: 0.981846
* New spam score: 0.986821
* Change: +0.004975
Changing one word slightly increased the spam score. The model still strongly classified this legitimate-sounding email as spam.

Example 2: Free Prize Email
This was also a synthetic example created for testing and was not taken from the validation dataset.
* Intended label: Spam
* Model spam score: 0.997090
The model correctly gave this email a very high spam score. Words related to prizes, rewards, and clicking links are commonly associated with spam.

Word Test: Removing “Free”
* Original spam score: 0.997090
* New spam score: 0.997019
* Change: -0.000071
Removing “free” barely lowered the spam score. The model still strongly classified the email as spam, probably because other words such as “prize,” “click,” and “reward” also looked suspicious.

3. Real Validation Errors
The model had 11 total validation errors: 7 false positives and 4 false negatives. A false positive occurs when a legitimate email is incorrectly classified as spam. A false negative occurs when a spam email is incorrectly classified as legitimate.

Error 1: Cash Flow Newsletter
* Actual label: Legitimate
* Model spam score: 0.6748
* Prediction: Spam
The model incorrectly classified this legitimate newsletter as spam.
One possible reason is that the email used promotional and financial words such as “free,” “unsubscribe,” “stock,” and “earnings.” These words and the newsletter format may have looked similar to spam patterns.

Error 2: Back-to-School Promotion
* Actual label: Legitimate
* Model spam score: 0.9942
* Prediction: Spam
The model incorrectly classified this legitimate promotional email as spam.
One possible reason is that the email included special offers, gift vouchers, links, and login instructions. These patterns are also common in spam emails, so the model may have confused this legitimate advertisement with spam.

4. Overall Findings
* The model performed well on the validation data, but it still made 11 errors.
* The model made 7 false-positive errors and 4 false-negative errors.
* The model appeared to be sensitive to promotional language, links, financial terms, and short email messages.
* This may be partly because the model was trained on the older SpamAssassin dataset from 2002 to 2005, which may not represent modern emails very well.
* The perturbation tests showed that changing individual words can affect the spam score, but the changes are not always predictable.
* These perturbation results show model sensitivity, but they should not be treated as proof that a particular word directly caused a prediction.
* The results in this analysis are validation results. The final comparison must use the frozen held-out test set.

## Word-Masking Analysis

I replaced one word at a time with `[MASK]` in two synthetic emails and compared the spam scores.

| Email | Masked word | Original score | Masked score | Change |
|---|---|---:|---:|---:|
| Project meeting | Project | 0.981846 | 0.835093 | -0.146753 |
| Project meeting | assignment | 0.981846 | 0.925446 | -0.056400 |
| Free prize | Free | 0.997090 | 0.991357 | -0.005733 |
| Free prize | Click | 0.997090 | 0.995830 | -0.001260 |
| Free prize | reward | 0.997090 | 0.994152 | -0.002938 |

Masking “Project” produced the largest decrease in these tests. All five masked inputs still received spam scores above 0.83.

These tests measure prediction sensitivity to word masking. They do not prove why the model made its predictions, and the findings are limited to these two synthetic emails.
