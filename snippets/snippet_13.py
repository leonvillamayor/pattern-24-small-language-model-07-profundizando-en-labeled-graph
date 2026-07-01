"""
Episodio 7 — Pattern 24: Small Language Model
Evaluación del SLM destilado sobre un grafo etiquetado.

Idea clave: la accuracy global oculta DÓNDE el student diverge del teacher.
Este script segmenta el rendimiento por:
    - tipo de arista (etiqueta / relación),
    - rareza de la etiqueta,
    - subgrafo (componente conexa),
    - aristas individuales con mayor discrepancia.
"""

from __future__ import annotations

import random
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Iterable


# ---------------------------------------------------------------------------
# 1. Modelo de datos: grafo etiquetado dirigido
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    label: str          # tipo de relación (p. ej. "treats", "causes", "located_in")
    subgraph: str       # id del subgrafo / cluster al que pertenece


@dataclass
class Graph:
    edges: list[Edge] = field(default_factory=list)
    adj: dict[str, list[Edge]] = field(default_factory=lambda: defaultdict(list))

    def add(self, edge: Edge) -> None:
        self.edges.append(edge)
        self.adj[edge.src].append(edge)

    def neighbors(self, node: str) -> list[Edge]:
        return self.adj.get(node, [])


def build_sample_graph(rng: random.Random) -> Graph:
    """Grafo pequeño de ejemplo (medicina ficticia, determinista con seed)."""
    g = Graph()

    # Tres subgrafos = tres "comunidades" semánticas distintas.
    subgraphs: dict[str, list[tuple[str, str, str]]] = {
        "cardio": [
            ("aspirin", "stroke", "treats"),
            ("aspirin", "pain",   "treats"),
            ("hypertension", "stroke", "causes"),
            ("exercise",   "hypertension", "prevents"),
        ],
        "neuro": [
            ("dopamine", "parkinson", "treats"),
            ("parkinson", "tremor",   "causes"),
            ("ldopa",    "dopamine",  "metabolizes"),
            ("ldopa",    "parkinson", "treats"),
        ],
        "rare": [  # subgrafo "denso" con etiquetas raras
            ("gene_x", "gene_y", "regulates"),
            ("gene_y", "gene_z", "interacts"),
            ("gene_x", "gene_z", "coexpresses"),
            ("gene_z", "disease_q", "associated_with"),
        ],
    }
    for sg_id, triples in subgraphs.items():
        for src, dst, lab in triples:
            g.add(Edge(src=src, dst=dst, label=lab, subgraph=sg_id))
    return g


# ---------------------------------------------------------------------------
# 2. Oráculos: teacher (fuerte) y student (destilado, con debilidades)
# ---------------------------------------------------------------------------
PredictFn = Callable[[Edge, Graph], str]


def teacher_predict(edge: Edge, graph: Graph) -> str:
    """Teacher = siempre acierta (en este ejemplo sintético)."""
    return edge.label


def student_predict(edge: Edge, graph: Graph) -> str:
    """
    Student = destilado. Falla más en:
      - etiquetas raras (no presentes en su entrenamiento),
      - subgrafos densos (over-generaliza),
      - nodos con alto grado (confunde el tipo de relación).
    Modelamos el fallo como una distribución sesgada.
    """
    rng = random.Random(hash((edge.src, edge.dst, edge.label)) & 0xFFFFFFFF)

    # Sesgo por rareza: contamos frecuencia de la etiqueta en el grafo.
    freq = sum(1 for e in graph.edges if e.label == edge.label)
    rare = freq <= 2

    # Sesgo por densidad del subgrafo.
    dense = edge.subgraph == "rare"

    # Probabilidad de error: etiquetas raras y subgrafos densos fallan más.
    p_error = 0.05 + (0.45 if rare else 0.0) + (0.30 if dense else 0.0)
    p_error = min(p_error, 0.9)

    if rng.random() < p_error:
        # Cuando falla, confunde con otra etiqueta del MISMO subgrafo.
        candidates = [e.label for e in graph.edges if e.subgraph == edge.subgraph and e.label != edge.label]
        return rng.choice(candidates) if candidates else edge.label
    return edge.label


# ---------------------------------------------------------------------------
# 3. Evaluación segmentada
# ---------------------------------------------------------------------------
@dataclass
class SegmentMetrics:
    name: str
    n: int
    student_acc: float
    teacher_acc: float
    disagreement_rate: float  # % de casos donde student != teacher


@dataclass
class EvaluationReport:
    global_student_acc: float
    global_teacher_acc: float
    by_label: list[SegmentMetrics]
    by_subgraph: list[SegmentMetrics]
    by_rarity: list[SegmentMetrics]            # rare vs common
    top_disagreements: list[tuple[Edge, str, str]]  # (edge, teacher, student)


def evaluate(
    graph: Graph,
    teacher: PredictFn,
    student: PredictFn,
    top_k: int = 5,
) -> EvaluationReport:
    by_label: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])      # n, t_ok, s_ok
    by_subgraph: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    by_rarity: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])

    # Frecuencia de cada etiqueta en el corpus (para bucket rare/common).
    label_freq: dict[str, int] = defaultdict(int)
    for e in graph.edges:
        label_freq[e.label] += 1

    total = len(graph.edges)
    t_correct = 0
    s_correct = 0
    disagreements: list[tuple[Edge, str, str]] = []

    for edge in graph.edges:
        t_pred = teacher(edge, graph)
        s_pred = student(edge, graph)

        t_ok = int(t_pred == edge.label)
        s_ok = int(s_pred == edge.label)

        t_correct += t_ok
        s_correct += s_ok

        bucket = "rare" if label_freq[edge.label] <= 2 else "common"

        for table, key in ((by_label, edge.label),
                           (by_subgraph, edge.subgraph),
                           (by_rarity, bucket)):
            table[key][0] += 1
            table[key][1] += t_ok
            table[key][2] += s_ok

        if t_pred != s_pred:
            disagreements.append((edge, t_pred, s_pred))

    def _to_segments(table: dict[str, list[int]]) -> list[SegmentMetrics]:
        out: list[SegmentMetrics] = []
        for key, (n, t_ok, s_ok) in table.items():
            out.append(SegmentMetrics(
                name=key,
                n=n,
                student_acc=s_ok / n if n else 0.0,
                teacher_acc=t_ok / n if n else 0.0,
                disagreement_rate=(n - (s_ok if s_ok <= t_ok else t_ok)) / n if n else 0.0,
            ))
        return sorted(out, key=lambda m: m.student_acc)  # los peores primero

    # Para "disagreement_rate" lo recalculamos de forma más limpia:
    def disagreement(table: dict[str, list[int]]) -> dict[str, float]:
        # Recorremos de nuevo para contar desacuerdos por segmento.
        # (Ligero sobrecoste, pero el grafo es pequeño y el código queda claro.)
        result: dict[str, float] = {}
        per_seg: dict[str, list[int]] = {k: [0, 0] for k in table}  # n, disagree
        for edge in graph.edges:
            bucket = edge.label if table is by_label else (
                edge.subgraph if table is by_subgraph else (
                    "rare" if label_freq[edge.label] <= 2 else "common"
                )
            )
            t_pred = teacher(edge, graph)
            s_pred = student(edge, graph)
            per_seg[bucket][0] += 1
            if t_pred != s_pred:
                per_seg[bucket][1] += 1
        for k, (n, d) in per_seg.items():
            result[k] = d / n if n else 0.0
        return result

    def _attach_disagreement(segs: list[SegmentMetrics], dis: dict[str, float]) -> list[SegmentMetrics]:
        for s in segs:
            s.disagreement_rate = dis.get(s.name, 0.0)
        return segs

    label_segs = _attach_disagreement(_to_segments(by_label), disagreement(by_label))
    sg_segs = _attach_disagreement(_to_segments(by_subgraph), disagreement(by_subgraph))
    rar_segs = _attach_disagreement(_to_segments(by_rarity), disagreement(by_rarity))

    # Top-k aristas donde student≠teacher y teacher acierta (fallo puro del student).
    disagreements = [d for d in disagreements if d[1] == d[0].label]
    top = sorted(disagreements, key=lambda x: (x[0].subgraph, x[0].label))[:top_k]

    return EvaluationReport(
        global_student_acc=s_correct / total if total else 0.0,
        global_teacher_acc=t_correct / total if total else 0.0,
        by_label=label_segs,
        by_subgraph=sg_segs,
        by_rarity=rar_segs,
        top_disagreements=top,
    )


# ---------------------------------------------------------------------------
# 4. Presentación del informe
# ---------------------------------------------------------------------------
def _print_row(name: str, m: SegmentMetrics) -> None:
    print(
        f"  {name:<22} n={m.n:<3} "
        f"student={m.student_acc:6.2%}  teacher={m.teacher_acc:6.2%}  "
        f"disagreement={m.disagreement_rate:6.2%}"
    )


def print_report(report: EvaluationReport) -> None:
    print("=" * 72)
    print("INFORME DE EVALUACIÓN DEL SLM (student) vs TEACHER")
    print("=" * 72)
    print(f"Accuracy global student : {report.global_student_acc:.2%}")
    print(f"Accuracy global teacher : {report.global_teacher_acc:.2%}")
    print(f"Brecha global           : "
          f"{(report.global_teacher_acc - report.global_student_acc):.2%}")
    print()

    print("— Por tipo de arista (etiqueta) —")
    for m in report.by_label:
        _print_row(m.name, m)
    print()

    print("— Por subgrafo —")
    for m in report.by_subgraph:
        _print_row(m.name, m)
    print()

    print("— Por rareza de la etiqueta —")
    for m in report.by_rarity:
        _print_row(m.name, m)
    print()

    print("— Top aristas donde student falla y teacher acierta —")
    for edge, t_pred, s_pred in report.top_disagreements:
        print(f"  {edge.subgraph:<8} {edge.src:>10} --{edge.label}--> "
              f"{edge.dst:<10} | teacher={t_pred}  student={s_pred}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# 5. Punto de entrada
# ---------------------------------------------------------------------------
def main() -> None:
    rng = random.Random(42)
    graph = build_sample_graph(rng)

    try:
        report = evaluate(graph, teacher_predict, student_predict, top_k=5)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] La evaluación falló: {exc}")
        raise

    print_report(report)

    # Resumen ejecutivo (para el artículo / diapositiva):
    worst_label = min(report.by_label, key=lambda m: m.student_acc)
    worst_sg = min(report.by_subgraph, key=lambda m: m.student_acc)
    print()
    print(f"Peor etiqueta  : {worst_label.name} "
          f"(student acc = {worst_label.student_acc:.2%})")
    print(f"Peor subgrafo  : {worst_sg.name} "
          f"(student acc = {worst_sg.student_acc:.2%})")
    print("Conclusión: el student degrada especialmente en subgrafos densos")
    print("y en etiquetas raras — la accuracy global no lo revelaba.")


if __name__ == "__main__":
    main()