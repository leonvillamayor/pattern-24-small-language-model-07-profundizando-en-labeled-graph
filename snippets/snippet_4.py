import torch
import torch.nn.functional as F

def distillation_kl(student_logits, teacher_logits, T):
    # Temperature scaling: logits "fríos" → distribuciones suaves
    student_log_probs = F.log_softmax(student_logits / T, dim=-1)
    teacher_probs     = F.softmax(teacher_logits / T, dim=-1)
    # reduction='batchmean' es la convención estable para training
    return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (T ** 2)