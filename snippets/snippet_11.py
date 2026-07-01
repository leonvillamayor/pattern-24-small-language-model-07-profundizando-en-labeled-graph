alpha = batch["alpha"]  # viene del grafo etiquetado
loss = alpha * distill_loss + (1 - alpha) * lm_loss