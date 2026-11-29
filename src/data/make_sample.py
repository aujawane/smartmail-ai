# Make 20 made-up emails so teammates can check that their code reads our CSV format.
# These examples are only for trying loaders, not for training or reporting results.

import csv
from pathlib import Path

EXAMPLES = [
    ("Claim your prize", "You won a cash prize. Pay a processing fee to collect it.", 1),  # spam
    ("Study group", "Can we meet at the library after class to review chapter three?", 0),  # legit
    ("Guaranteed investment", "Double your money overnight with our guaranteed trading offer.", 1),  # spam
    ("Project meeting", "Our team meeting is tomorrow at 2 PM. Please bring your notes.", 0),  # legit
    ("Account alert", "Your account will close today. Reply with your password immediately.", 1),  # spam
    ("Assignment feedback", "Your draft has been reviewed. Please check the comments before Friday.", 0),  # legit
    ("Exclusive deal", "Buy miracle supplements now for instant results. Offer ends tonight.", 1),  # spam
    ("Lunch plans", "Would you like to get lunch at the campus cafe after the lecture?", 0),  # legit
    ("Unclaimed inheritance", "A distant relative left you millions. Send your bank details to proceed.", 1),  # spam
    ("Library reminder", "The book you borrowed is due next week. You can renew it online.", 0),  # legit
    ("Work from home", "Earn thousands each day with no experience. Buy our starter kit today.", 1),  # spam
    ("Office hours", "I will hold extra office hours on Thursday to answer questions about the exam.", 0),  # legit
    ("Urgent transfer", "Help move these funds overseas and receive a large commission. Send a deposit.", 1),  # spam
    ("Practice schedule", "Practice has moved to the indoor gym because rain is expected.", 0),  # legit
    ("Cheap software", "Get expensive software for almost nothing. Send payment to reserve your copy.", 1),  # spam
    ("Receipt", "Thank you for your campus bookstore purchase. Your order is ready for pickup.", 0),  # legit
    ("Lottery winner", "Your address was selected for a lottery jackpot. Send a fee to unlock payment.", 1),  # spam
    ("Room change", "Today's discussion section will meet in room 204 instead of room 101.", 0),  # legit
    ("Business promotion", "Reach a million customers instantly. Pay now for our secret mailing list.", 1),  # spam
    ("Presentation slides", "I updated our slides with the meeting notes. Please review your section.", 0),  # legit
]


def trySomeMail():
    # Find the repository from this script and keep the sample away from the real data.
    baseHere = Path(__file__).resolve().parents[2]
    sampleSpot = baseHere / "data" / "samples" / "synthetic_sample.csv"
    sampleSpot.parent.mkdir(parents=True, exist_ok=True)
    # CSV writing handles quotes and newlines inside a message, so loaders can read
    # the complete subject/body text as one field instead of separate rows.
    with sampleSpot.open("w", encoding="utf-8", newline="") as sample_fh:
        pen = csv.writer(sample_fh)
        pen.writerow(["email_id", "text", "label"])
        for n, (subj, msg_body, tag) in enumerate(EXAMPLES, start=1):
            sampleMid = f"synthetic-{n:03d}"  # The prefix makes made-up examples easy to recognize.
            emailTxt = f"Subject: {subj}\nBody: {msg_body}"
            pen.writerow([sampleMid, emailTxt, tag])
    print(f"Saved {len(EXAMPLES)} SYNTHETIC emails to {sampleSpot}")


if __name__ == "__main__":
    trySomeMail()
