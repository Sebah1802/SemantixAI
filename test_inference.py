import json
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_PATH = "./models/semantix_codet5"
TEST_PATH = "dataset/test.json"

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    with open(TEST_PATH, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    correct = 0

    print("\n========== SEMANTIX AI EVALUATION ==========\n")

    for index, item in enumerate(test_data, start=1):
        prompt = item["input"]
        expected = item["target"].strip().lower()

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            max_length=256,
            truncation=True
        ).to(device)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=32,
                num_beams=4
            )

        predicted = tokenizer.decode(
            output[0],
            skip_special_tokens=True
        ).strip().lower()

        is_correct = predicted == expected

        if is_correct:
            correct += 1

        print(f"Test {index}")
        print(f"Expected  : {expected}")
        print(f"Predicted : {predicted}")
        print(f"Correct   : {'YES' if is_correct else 'NO'}")
        print("-" * 40)

    total = len(test_data)
    accuracy = (correct / total * 100) if total else 0

    print("\n========== RESULTS ==========")
    print(f"Total examples: {total}")
    print(f"Correct: {correct}")
    print(f"Exact-match accuracy: {accuracy:.2f}%")

if __name__ == "__main__":
    main()