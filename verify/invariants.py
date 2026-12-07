"""Formal verification of pdf_rag domain invariants using Z3.

Run with:
    /Users/amar/Codes/ak/_overhaul/.venv/bin/python verify/invariants.py
"""
import os
import sys

from z3 import And, If, Int, Not, Or, Solver, sat, unsat

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pdf_qa_system as rag


def prove_unsat(name: str, premises, property_expr):
    """Prove that premises => property_expr by checking UNSAT of premises & Not(property_expr)."""
    s = Solver()
    s.add(*premises)
    s.add(Not(property_expr))
    res = s.check()
    if res != unsat:
        raise AssertionError(f"[FAIL] {name}: counterexample found: {s.model()}")
    print(f"[PROVED UNSAT] {name}")


def find_counterexample(name: str, constraints):
    """Verify that omitting a guard yields a concrete SAT counterexample."""
    s = Solver()
    s.add(*constraints)
    res = s.check()
    if res != sat:
        raise AssertionError(f"[FAIL] {name}: expected SAT counterexample, got {res}")
    model = s.model()
    print(f"[COUNTEREXAMPLE FOUND] {name}: {model}")
    return model


def z3_min(a, b):
    return If(a <= b, a, b)


def z3_max(a, b):
    return If(a >= b, a, b)


def main():
    n = Int("n")
    chunk_size = Int("chunk_size")
    chunk_overlap = Int("chunk_overlap")
    step = chunk_size - chunk_overlap
    i = Int("i")

    # 1a. Counterexample without overlap < chunk_size guard (infinite loop!)
    m_loop = find_counterexample(
        "Unconstrained chunking allows non-positive step (infinite loop)",
        [chunk_size > 0, chunk_overlap >= 0, step <= 0],
    )
    cs_cex = m_loop[chunk_size].as_long()
    ov_cex = m_loop[chunk_overlap].as_long()
    try:
        rag.split_text("hello world", chunk_size=cs_cex, chunk_overlap=ov_cex)
        raise AssertionError("split_text failed to reject non-terminating parameters!")
    except ValueError:
        print(f"  -> Verified runtime guard: split_text rejects ({cs_cex}, {ov_cex}) with ValueError")

    # 1b. Prove termination under guard: 0 <= chunk_overlap < chunk_size => step >= 1
    valid_chunk_params = [n >= 1, chunk_size >= 1, chunk_overlap >= 0, chunk_overlap < chunk_size]
    prove_unsat(
        "Invariant 1: Chunking termination (step = chunk_size - chunk_overlap >= 1)",
        valid_chunk_params,
        step >= 1,
    )

    # 2. Prove chunk length bounds: 1 <= end - start <= chunk_size
    limit = z3_max(1, n - chunk_overlap)
    start = i * step
    end = z3_min(start + chunk_size, n)
    prove_unsat(
        "Invariant 2: Every emitted chunk has length in [1, chunk_size]",
        valid_chunk_params + [i >= 0, start < limit],
        And(end - start >= 1, end - start <= chunk_size),
    )

    # 3. Prove no gaps between consecutive chunks & full coverage to n
    next_start = (i + 1) * step
    prove_unsat(
        "Invariant 3a: No uncovered gap between consecutive chunks (next_start <= prev_end)",
        valid_chunk_params + [i >= 0, next_start < limit],
        next_start <= end,
    )

    # Last emitted index i_last satisfies start < limit <= next_start
    prove_unsat(
        "Invariant 3b: Last emitted chunk reaches end of text (last_end == n)",
        valid_chunk_params + [i >= 0, start < limit, next_start >= limit],
        end == n,
    )

    # 4. Prove exact overlap on non-truncated consecutive chunks
    prove_unsat(
        "Invariant 4: Consecutive chunks overlap by exactly chunk_overlap characters",
        valid_chunk_params + [i >= 0, next_start < limit, next_start + chunk_size <= n],
        end - next_start == chunk_overlap,
    )

    # 5. Prove range(0, max(1, n - overlap), step) is equivalent to while-loop breaking at end == n
    prove_unsat(
        "Invariant 5: Earlier chunks never reach n (no redundant trailing suffix chunks)",
        valid_chunk_params + [i >= 0, next_start < limit],
        start + chunk_size < n,
    )

    # 6a. Counterexamples for unguarded top-k
    N = Int("N")
    k = Int("k")
    m_neg_k = find_counterexample(
        "Unguarded top-k allows negative k",
        [N >= 0, k < 0],
    )
    k_cex = m_neg_k[k].as_long()
    try:
        rag.select_top_k([("a", 1.0)], k_cex)
        raise AssertionError("select_top_k failed to reject negative k!")
    except ValueError:
        print(f"  -> Verified runtime guard: select_top_k rejects k={k_cex} with ValueError")

    m_big_k = find_counterexample(
        "Unclamped top-k allows k > N",
        [N >= 0, k >= 0, k > N],
    )
    n_cex, k_big_cex = m_big_k[N].as_long(), m_big_k[k].as_long()
    clamped = rag.select_top_k([(idx, float(idx)) for idx in range(n_cex)], k_big_cex)
    assert len(clamped) == n_cex
    print(f"  -> Verified runtime clamp: select_top_k(N={n_cex}, k={k_big_cex}) returns {len(clamped)} items")

    # 6b. Prove clamped top-k bounds: 0 <= effective_k <= N and effective_k <= k
    effective_k = z3_min(k, N)
    prove_unsat(
        "Invariant 6: Top-k retrieval bounds (0 <= effective_k <= min(k, N))",
        [N >= 0, k >= 0],
        And(effective_k >= 0, effective_k <= N, effective_k <= k),
    )

    print("\nAll Z3 formal invariants proved (0 failures).")


if __name__ == "__main__":
    main()
