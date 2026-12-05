
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


MODEL_NAME = "cross-encoder/nli-deberta-v3-base"


class EvidenceVerifier:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME
        )

        self.model.eval()

    def verify(self, evidence, claim):
        premise = " ".join(evidence)

        inputs = self.tokenizer(
            premise,
            claim,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            outputs = self.model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

        scores = {}

        for index, probability in enumerate(probabilities):
            label = self.model.config.id2label[index].lower()
            scores[label] = float(probability.item())

        predicted_label = max(scores, key=scores.get)

        return {
            "prediction": predicted_label,
            "scores": scores
        }
