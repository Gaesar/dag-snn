"""Continual learning metrics computed from the accuracy matrix.

``acc[j][i]`` is the test accuracy on task ``i`` after learning task ``j`` (``j >= i``).
"""


def continual_metrics(rows):
    """rows: a list of accuracy rows; row ``j`` holds the accuracies on tasks ``0..j``."""
    n = len(rows)
    if not n or any(len(row) != j + 1 for j, row in enumerate(rows)):
        raise ValueError("Expected one lower-triangular row per training stage")
    final = rows[-1]
    metrics = {
        "final_acc_per_task": [100.0 * value for value in final],
        "aac": 100.0 * sum(final) / max(1, n),  # average accuracy after the last task
    }
    if n > 1:
        incremental = [sum(row) / len(row) for row in rows]
        metrics["avg_incremental_acc"] = 100.0 * sum(incremental) / n
        metrics["bwt"] = 100.0 * sum(final[i] - rows[i][i] for i in range(n - 1)) / (n - 1)
        metrics["forgetting"] = (
            100.0 * sum(max(row[i] for row in rows[i:]) - final[i] for i in range(n - 1)) / (n - 1)
        )
    return metrics


def format_matrix(rows, digits=1):
    header = "task | " + " ".join("after%2d" % (j + 1) for j in range(len(rows)))
    lines = [header]
    for i, row in enumerate(rows):
        cells = [
            "%*d.%d" % (6, int(100.0 * value), int(round(10.0 * (100.0 * value % 1.0))) % 10)
            for value in row
        ]
        lines.append(" %3d | %s" % (i + 1, " ".join(cells)))
    return "\n".join(lines)
