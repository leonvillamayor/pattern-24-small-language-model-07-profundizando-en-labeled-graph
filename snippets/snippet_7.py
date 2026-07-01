student_logits = student_model(
    input_ids=batch["input_ids"],
    attention_mask=batch["attention_mask"],
).logits