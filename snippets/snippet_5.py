"""
Pattern 24 · Episodio 7
Métricas de similitud: KL divergence y temperature scaling
-------------------------------------------------------------
Contexto: knowledge distillation de un "Small Language Model" (student)
a partir de un teacher más grande. El episodio anterior dejó a medio
construir la `student_loss`; aquí cerramos el bucle midiendo la
divergencia entre las distribuciones *suavizadas* por temperatura.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# -------------------------------------------------------------------
# 1. Temperature scaling: convierte logits en distribuciones "blandas"
# -------------------------------------------------------------------
def softmax_with_temperature(logits: Tensor, temperature: float) -> Tensor:
    """Aplica softmax(logits / T).  T > 1  =>  distribución más uniforme."""
    if temperature <= 0:
        raise ValueError("temperature debe ser > 0")
    return F.softmax(logits / temperature, dim=-1)


def log_softmax_with_temperature(logits: Tensor, temperature: float) -> Tensor:
    """log-softmax con temperature: log p_i = (z_i/T) - log Σ_j exp(z_j/T)."""
    if temperature <= 0:
        raise ValueError("temperature debe ser > 0")
    return F.log_softmax(logits / temperature, dim=-1)


# -------------------------------------------------------------------
# 2. Distillation loss con KL divergence
# -------------------------------------------------------------------
def distillation_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    targets: Tensor,
    *,
    temperature: float = 2.0,
    alpha: float = 0.5,
) -> Tensor:
    """
    L = alpha * KL( student_soft || teacher_soft ) * T^2
      + (1 - alpha) * CE( student_hard , targets )

    Notas sobre la asimetría de F.kl_div:
      - `input`  se interpreta como log-probabilidades  -> log-softmax(student / T)
      - `target` se interpreta como probabilidades      -> softmax(teacher / T)
      - por tanto student y teacher NO son intercambiables:
        KL(p||q) != KL(q||p) en general.
      - reduction='batchmean' divide por el tamaño del batch
        (no del vocabulario), que es lo que cuadra con T^2.
    """
    # --- parte "soft": divergencia KL con temperatura ---
    student_log_probs = log_softmax_with_temperature(student_logits, temperature)
    teacher_probs     = softmax_with_temperature(teacher_logits, temperature)

    # Importante: el orden de los argumentos codifica la dirección.
    kl = F.kl_div(
        input=student_log_probs,   # log p_student
        target=teacher_probs,      # p_teacher
        reduction="batchmean",
    )

    # El factor T^2 compensa que el gradiente de KL se escala como 1/T^2
    # (Hinton et al., 2015). Sin él, temperaturas grandes => gradientes minúsculos.
    soft_loss = kl * (temperature ** 2)

    # --- parte "hard": cross-entropy con la verdad terreno ---
    hard_loss = F.cross_entropy(student_logits, targets)

    return alpha * soft_loss + (1.0 - alpha) * hard_loss


# -------------------------------------------------------------------
# 3. Mini-demo autocontenida (sin datasets externos)
# -------------------------------------------------------------------
def _toy_demo() -> None:
    torch.manual_seed(0)
    vocab_size = 8
    batch_size = 4

    # Simulamos logits de un teacher "fuerte" y un student "débil".
    teacher = nn.Linear(16, vocab_size)
    student = nn.Linear(16, vocab_size)

    x      = torch.randn(batch_size, 16)
    target = torch.randint(0, vocab_size, (batch_size,))

    t_logits = teacher(x)
    s_logits = student(x)

    loss = distillation_loss(
        s_logits, t_logits, target,
        temperature=2.0, alpha=0.7,
    )
    loss.backward()  # el gradiente fluye sólo por el student

    # --- inspección: ¿cuánto se parece la distribución del student? ---
    with torch.no_grad():
        p_teacher = softmax_with_temperature(t_logits, 2.0)
        p_student = softmax_with_temperature(s_logits, 2.0)
        diff      = (p_student - p_teacher).abs().mean()

    print(f"distillation loss = {loss.item():.4f}")
    print(f"|student - teacher| medio = {diff.item():.4f}")


if __name__ == "__main__":
    _toy_demo()