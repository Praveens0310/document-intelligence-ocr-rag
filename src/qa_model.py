"""Extractive question answering with a Hugging Face transformer, implemented
directly on PyTorch.

transformers v5 removed the `question-answering` pipeline, so this module
does the pipeline's job by hand: tokenize (question, context) -> forward
pass through DistilBERT-for-QA -> pick the highest-scoring answer span.
The model is distilbert-base-cased-distilled-squad (DistilBERT fine-tuned
on SQuAD), loaded from the Hugging Face Hub on first use.
"""
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

MODEL = "distilbert-base-cased-distilled-squad"


class LocalQA:
    def __init__(self, model=MODEL):
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model)
        self.model.eval()

    def ask(self, question, context, max_span_tokens=40):
        """Return {'answer': str, 'score': float} for the question."""
        inputs = self.tokenizer(
            question, context, return_tensors="pt",
            truncation=True, max_length=512,
        )
        ids = inputs["input_ids"][0].tolist()
        sep = self.tokenizer.sep_token_id
        sep_positions = [i for i, t in enumerate(ids) if t == sep]
        # Only allow answer spans inside the context (after the question):
        # tokens are [CLS] question [SEP] context [SEP].
        ctx_start = sep_positions[0] + 1 if sep_positions else 1
        ctx_end = sep_positions[-1] if len(sep_positions) > 1 else len(ids)
        with torch.no_grad():
            out = self.model(**inputs)
        start_probs = torch.softmax(out.start_logits, dim=-1)[0]
        end_probs = torch.softmax(out.end_logits, dim=-1)[0]
        best_score, best_s, best_e = -1.0, ctx_start, ctx_start
        for s in range(ctx_start, ctx_end):
            for e in range(s, min(s + max_span_tokens, ctx_end)):
                sc = float(start_probs[s] * end_probs[e])
                if sc > best_score:
                    best_score, best_s, best_e = sc, s, e
        span_ids = inputs["input_ids"][0][best_s:best_e + 1]
        answer = self.tokenizer.decode(span_ids, skip_special_tokens=True).strip()
        return {"answer": answer, "score": round(best_score, 3)}
