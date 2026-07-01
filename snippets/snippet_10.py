distill_loss = F.kl_div(
    soft_student,
    soft_teacher,
    reduction="batchmean",
) * (T ** 2)