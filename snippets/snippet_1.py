import torch
from torch.utils.data import DataLoader

teacher.eval()
loader = DataLoader(graph_dataset, batch_size=8, shuffle=False)

with torch.no_grad(), torch.inference_mode():
    for batch in loader:
        outputs = teacher.generate(
            **batch,
            max_new_tokens=256,
            return_dict_in_generate=True,
            output_scores=True,   # necesario para logprobs
        )
        # outputs.sequences -> tokens de la respuesta
        # outputs.scores    -> logits por paso (para confianza)
        store(batch.ids, outputs.sequences, outputs.scores)