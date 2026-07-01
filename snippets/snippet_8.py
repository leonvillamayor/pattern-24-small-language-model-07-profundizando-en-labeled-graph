lm_loss = F.cross_entropy(
    student_logits.view(-1, student_logits.size(-1)),
    batch["labels"].view(-1),
    ignore_index=-100,
)