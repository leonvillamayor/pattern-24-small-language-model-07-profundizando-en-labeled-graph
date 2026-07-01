"""
Pattern 24 — Small Language Model · Episodio 7
Forward y backward en un grafo etiquetado: entrenamiento estructuralmente condicionado.

Este script muestra cómo entrenar un 'student' SLM donde cada ejemplo de entrenamiento
es un nodo de un grafo etiquetado. Las etiquetas del nodo (tipo de tarea, dominio,
complejidad, ruta de razonamiento) condicionan el cálculo de la pérdida.

Requisitos:
    pip install torch
Ejecución:
    python episode_07_labeled_graph_training.py
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# -----------------------------------------------------------------------------
# 1. Definición del grafo etiquetado
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class NodeLabels:
    """Etiquetas estructurales que arrastra cada nodo/ejemplo."""
    task_type: str          # p.ej. "qa", "summarization", "reasoning"
    domain: str             # p.ej. "math", "history", "code"
    complexity: int         # 1..5, escala discreta
    reasoning_path: Tuple[int, ...] = field(default_factory=tuple)
    # Ruta de nodos previos en el grafo de razonamiento (cadena de IDs).


@dataclass
class GraphNode:
    """Un nodo = un ejemplo de entrenamiento con su contexto en el grafo."""
    node_id: int
    input_ids: torch.Tensor
    target_ids: torch.Tensor
    labels: NodeLabels
    neighbors: List[int] = field(default_factory=list)


class LabeledGraph:
    """Grafo etiquetado minimalista basado en listas de adyacencia."""

    def __init__(self) -> None:
        self.nodes: Dict[int, GraphNode] = {}

    def add_node(self, node: GraphNode) -> None:
        if node.node_id in self.nodes:
            raise ValueError(f"Nodo {node.node_id} ya existe en el grafo.")
        self.nodes[node.node_id] = node

    def add_edge(self, src: int, dst: int) -> None:
        if src not in self.nodes or dst not in self.nodes:
            raise KeyError("Ambos nodos deben existir antes de crear la arista.")
        self.nodes[src].neighbors.append(dst)

    def walk_from(self, start: int, max_steps: int = 3) -> List[GraphNode]:
        """Caminata determinista hacia adelante siguiendo el camino de razonamiento."""
        if start not in self.nodes:
            raise KeyError(f"Nodo inicial {start} no existe.")
        path = [self.nodes[start]]
        current = start
        for _ in range(max_steps - 1):
            nxt = self.nodes[current].neighbors
            if not nxt:
                break
            current = nxt[0]
            path.append(self.nodes[current])
        return path


# -----------------------------------------------------------------------------
# 2. Dataset que respeta la estructura del grafo
# -----------------------------------------------------------------------------

class LabeledGraphDataset(Dataset):
    """Cada muestra es un nodo; el collate_fn puede opcionalmente incluir la ruta."""

    def __init__(self, graph: LabeledGraph) -> None:
        self.graph = graph
        self.node_ids = list(graph.nodes.keys())

    def __len__(self) -> int:
        return len(self.node_ids)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        node = self.graph.nodes[self.node_ids[idx]]
        return {
            "input_ids": node.input_ids,
            "target_ids": node.target_ids,
            "labels": node.labels,
            "node_id": node.node_id,
        }


# -----------------------------------------------------------------------------
# 3. Modelo 'student' — un mini Transformer causal
# -----------------------------------------------------------------------------

class TinyStudentSLM(nn.Module):
    """SLM pedagógico: embedding + un bloque causal + cabeza de salida."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        max_seq_len: int = 32,
    ) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        # Máscara causal: el token i solo ve tokens <= i.
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=input_ids.device),
            diagonal=1,
        )
        x = self.encoder(x, mask=causal_mask)
        return self.head(x)  # [B, T, V]


# -----------------------------------------------------------------------------
# 4. Pérdida estructuralmente condicionada por etiquetas
# -----------------------------------------------------------------------------

TASK_WEIGHTS: Dict[str, float] = {
    "qa": 1.0,
    "summarization": 0.8,
    "reasoning": 1.3,
}

DOMAIN_BIAS: Dict[str, float] = {
    "math": 0.2,
    "history": 0.0,
    "code": 0.1,
}


def structural_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    labels: NodeLabels,
    base_loss_fn: nn.Module,
) -> torch.Tensor:
    """
    Pérdida condicionada por etiquetas del nodo:
      - Pondera por tipo de tarea (TASK_WEIGHTS).
      - Modula por complejidad (lineal 1.0 -> 2.0).
      - Añade sesgo por dominio (DOMAIN_BIAS) sobre la logits antes de la CE.
    """
    # 1) Modulación por dominio: sumamos un sesgo aprendible a las logits.
    domain_shift = DOMAIN_BIAS.get(labels.domain, 0.0)
    if domain_shift != 0.0:
        bias = torch.full_like(logits, domain_shift)
        logits = logits + bias

    # 2) Pérdida base token-a-token.
    bsz, seq_len, vocab = logits.shape
    loss = base_loss_fn(
        logits.reshape(bsz * seq_len, vocab),
        targets.reshape(bsz * seq_len),
    )

    # 3) Ponderación por tipo de tarea.
    task_w = TASK_WEIGHTS.get(labels.task_type, 1.0)

    # 4) Ponderación por complejidad (1..5).
    complexity_w = 1.0 + (labels.complexity - 1) * 0.25

    return loss * task_w * complexity_w


# -----------------------------------------------------------------------------
# 5. Loop de entrenamiento (forward + backward)
# -----------------------------------------------------------------------------

def train_one_epoch(
    model: TinyStudentSLM,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    base_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        inputs = batch["input_ids"].to(device)
        targets = batch["target_ids"].to(device)
        # Asumimos batch_size=1 en este ejemplo pedagógico para mostrar
        # cómo las etiquetas de UN nodo condicionan el backward.
        labels: NodeLabels = batch["labels"][0]  # type: ignore[index]

        # --- FORWARD ---
        logits = model(inputs)  # [1, T, V]

        # --- LOSS estructuralmente condicionada ---
        loss = structural_loss(logits, targets, labels, base_loss_fn)

        # --- BACKWARD ---
        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # Recorte de gradiente para estabilidad del SLM.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += float(loss.detach().item())
        n_batches += 1

    return total_loss / max(n_batches, 1)


# -----------------------------------------------------------------------------
# 6. Construcción del grafo de juguete y entrenamiento
# -----------------------------------------------------------------------------

def build_toy_graph(vocab_size: int = 256, max_seq_len: int = 16) -> LabeledGraph:
    """Crea un grafo pequeño con ~6 nodos y aristas de razonamiento."""
    g = LabeledGraph()
    rng = random.Random(42)

    def tok_seq(text: str) -> torch.Tensor:
        ids = [ord(c) % vocab_size for c in text]
        ids = ids[:max_seq_len]
        return torch.tensor(ids, dtype=torch.long).unsqueeze(0)  # [1, T]

    samples: List[Tuple[str, str, NodeLabels]] = [
        (
            "What is 2+2?",
            "The answer is 4",
            NodeLabels("qa", "math", 2, (0,)),
        ),
        (
            "Compute 3*5",
            "3*5 equals 15",
            NodeLabels("qa", "math", 3, (0, 1)),
        ),
        (
            "Prove a simple theorem",
            "By induction we conclude",
            NodeLabels("reasoning", "math", 5, (1, 2)),
        ),
        (
            "Summarize WW2",
            "WW2 was a global conflict",
            NodeLabels("summarization", "history", 2, ()),
        ),
        (
            "Explain gravity",
            "Gravity attracts masses",
            NodeLabels("qa", "history", 3, (3, 4)),
        ),
        (
            "Write a hello world",
            "print('hello world')",
            NodeLabels("reasoning", "code", 4, (4, 5)),
        ),
    ]

    for idx, (src, dst, lbl) in enumerate(samples):
        node = GraphNode(
            node_id=idx,
            input_ids=tok_seq(src),
            target_ids=tok_seq(dst),
            labels=lbl,
        )
        g.add_node(node)

    # Aristas de razonamiento: cada nodo i se conecta con i+1 si su ruta lo incluye.
    for node in g.nodes.values():
        if node.labels.reasoning_path:
            for nxt in node.labels.reasoning_path:
                if nxt != node.node_id and nxt in g.nodes:
                    g.add_edge(node.node_id, nxt)

    return g


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    VOCAB = 256
    SEQ_LEN = 16

    graph = build_toy_graph(vocab_size=VOCAB, max_seq_len=SEQ_LEN)
    dataset = LabeledGraphDataset(graph)

    def collate(batch: List[Dict[str, object]]) -> Dict[str, object]:
        # Aquí podrías apilar; por simplicidad pedagógica, tomamos el primero.
        # En producción usarías padding y attention masks reales.
        return batch[0] if len(batch) == 1 else {
            "input_ids": torch.cat([b["input_ids"] for b in batch], dim=0),
            "target_ids": torch.cat([b["target_ids"] for b in batch], dim=0),
            "labels": [b["labels"] for b in batch],
            "node_id": [b["node_id"] for b in batch],
        }

    loader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=collate)

    model = TinyStudentSLM(vocab_size=VOCAB, max_seq_len=SEQ_LEN).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    epochs = 5
    try:
        for epoch in range(1, epochs + 1):
            avg_loss = train_one_epoch(model, loader, optimizer, device)
            print(f"[epoch {epoch}] loss promedio = {avg_loss:.4f}")
    except RuntimeError as exc:
        # Errores típicos: OOM, shapes incompatibles.
        raise SystemExit(f"Error de entrenamiento: {exc}") from exc

    # Inspección: mostramos una caminata de razonamiento desde el nodo 0.
    print("\nCaminata de razonamiento desde el nodo 0:")
    for step, node in enumerate(graph.walk_from(0, max_steps=4)):
        print(
            f"  paso {step}: id={node.node_id} "
            f"task={node.labels.task_type} domain={node.labels.domain} "
            f"complexity={node.labels.complexity}"
        )


if __name__ == "__main__":
    main()