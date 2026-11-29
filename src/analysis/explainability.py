from src.models.distilbert_train import load_model


MODEL_PATH = "models/distilbert/base_seed42"


def get_spam_score(model, email_text):
    """Return the model's spam score for one email."""
    return model.predict_spam_probability([email_text])[0]


def compare_emails(model, description, original_email, changed_email):
    """Compare the score before and after changing an email."""
    original_score = get_spam_score(model, original_email)
    changed_score = get_spam_score(model, changed_email)
    difference = changed_score - original_score

    print("\n" + description)
    print(f"Original spam score: {original_score:.6f}")
    print(f"Changed spam score: {changed_score:.6f}")
    print(f"Change: {difference:+.6f}")


def main():
    model = load_model(MODEL_PATH, device="auto")

    compare_emails(
        model,
        "Removed Project from the subject",
        "Subject: Project meeting\n"
        "Body: Can we meet tomorrow at 3 pm to discuss the assignment?",
        "Subject: Meeting\n"
        "Body: Can we meet tomorrow at 3 pm to discuss the assignment?",
    )

    compare_emails(
        model,
        "Changed assignment to project",
        "Subject: Project meeting\n"
        "Body: Can we meet tomorrow at 3 pm to discuss the assignment?",
        "Subject: Project meeting\n"
        "Body: Can we meet tomorrow at 3 pm to discuss the project?",
    )

    compare_emails(
        model,
        "Removed free from a prize email",
        "Subject: Free prize\n"
        "Body: Click now to claim your reward.",
        "Subject: Prize\n"
        "Body: Click now to claim your reward.",
    )


if __name__ == "__main__":
    main()