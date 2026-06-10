import json

from generator import ask_docs

with open(
    "evaluation_dataset.json",
    "r",
    encoding="utf-8"
) as f:

    dataset = json.load(f)

correct = 0

total = len(dataset)

for item in dataset:

    question = item["question"]

    ground_truth = item["ground_truth"]

    prediction = ask_docs(question)

    print("\n" + "=" * 60)

    print("QUESTION:")
    print(question)

    print("\nEXPECTED:")
    print(ground_truth)

    print("\nGENERATED:")
    print(prediction)

    if ground_truth.lower() in prediction.lower():

        correct += 1

accuracy = (
    correct / total
) * 100

print("\n")

print("=" * 60)

print(f"Accuracy: {accuracy:.2f}%")