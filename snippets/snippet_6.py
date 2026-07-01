with torch.no_grad():
    teacher_logits = teacher_model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    ).logits