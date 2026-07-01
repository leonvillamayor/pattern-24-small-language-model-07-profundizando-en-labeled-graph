import torch.nn.functional as F

logprobs = []
for step_logits, step_tokens in zip(outputs.scores, outputs.sequences[:, input_len:]):
    lp = F.log_softmax(step_logits, dim=-1)
    logprobs.append(lp.gather(-1, step_tokens.unsqueeze(-1)).squeeze(-1))

mean_lp = torch.stack(logprobs).mean(dim=0)   # por ejemplo del batch
# Conservar si mean_lp > -1.5  (~ tokens con prob > 0.22)
mask = mean_lp > -1.5
dataset_filtrado = dataset[mask.cpu()]