from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from models.classifier import SemanticClassifier


def main():
    dataset = fetch_20newsgroups(
        subset="all",
        remove=("headers", "footers", "quotes")
    )

    X_train, X_test, y_train, y_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=0.2,
        random_state=42
    )

    model = SemanticClassifier()

    print("Training model...")
    model.train(X_train, y_train)

    print("Evaluating model...")
    accuracy, report = model.evaluate(X_test, y_test)

    print(f"\nTest Accuracy: {accuracy:.4f}")
    print(report)


if __name__ == "__main__":
    main()
