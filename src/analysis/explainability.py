from src.models.distilbert_train import load_model

MODEL_PATH = "models/distilbert/base_seed42"


def main():
    model = load_model(MODEL_PATH, device="auto")

    meeting_email = (
        "Subject: Project meeting\n"
        "Body: Can we meet tomorrow at 3 pm to discuss the assignment?"
    )

    prize_email = (
        "Subject: Free prize\n"
        "Body: Click now to claim your reward."
    )

    tests = [
        ("Mask Project", meeting_email, "Project"),
        ("Mask assignment", meeting_email, "assignment"),
        ("Mask Free", prize_email, "Free"),
        ("Mask Click", prize_email, "Click"),
        ("Mask reward", prize_email, "reward"),
    ]

    for description, original_email, word in tests:
        masked_email = original_email.replace(word, "[MASK]", 1)

        scores = model.predict_spam_probability(
            [original_email, masked_email]
        )
        original_score = float(scores[0])
        masked_score = float(scores[1])

        print(f"\n{description}")
        print(f"Original spam score: {original_score:.6f}")
        print(f"Masked spam score: {masked_score:.6f}")
        print(f"Change: {masked_score - original_score:+.6f}")


if __name__ == "__main__":
    main()