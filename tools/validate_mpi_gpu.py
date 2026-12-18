#!/usr/bin/env python3
"""Verify saved MPI+CUDA campaign results without running a solver."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import tempfile

import numpy as np


PI_BOUNDS = {"x": [-1.2, 1.2], "y": [-1.2, 1.2]}
WIDTH = 2.4
EPS = np.finfo(np.float64).eps
TIMINGS = (
    "total_seconds", "init_seconds", "finish_seconds", "loops_seconds",
    "halo_seconds", "collective_seconds", "h2d_seconds", "d2h_seconds",
)
OPTIONAL_TIMINGS = ("solve_seconds", "setup_seconds")
SCALAR_METRICS = ("solution_l2", "solution_min", "solution_max", "energy")
RESIDUAL_METRICS = ("residual_l2", "residual_rel")
CHECK_PROBLEMS = ((80, 80, False), (81, 121, False), (9, 11, False), (80, 80, True))
CPU_CONFIGS = (("seq", 1, 1), ("omp", 1, 20), ("mpi", 20, 1), ("hybrid", 20, 8))
GPU_CONFIGS = (("mpi_cuda", 1, 1), ("mpi_cuda", 2, 1))
BENCHMARK_MATRIX = (
    (800, 1200, 0, CPU_CONFIGS + GPU_CONFIGS),
    (12600, 18900, None, CPU_CONFIGS + GPU_CONFIGS),
    (17820, 26730, 16, CPU_CONFIGS + (GPU_CONFIGS[1],)),
)
TOLERANCES = {
    "field_max_abs": 1e-8,
    "field_l2_abs": 1e-8,
    "dense_max_abs": 2e-10,
    "dense_default_max_abs": 1e-8,
    "scalar_atol": 1e-8,
    "scalar_rtol": 1e-8,
    "converged_residual_atol": 1e-8,
    "converged_residual_rtol": 0.05,
    "fixed_step_atol": 1e-10,
    "fixed_step_rtol": 1e-7,
    "rhs_normalization_atol": 1e-13,
    "rhs_normalization_rtol": 1e-8,
    "max_converged_delta": 1e-8,
    "dense_max_delta": 1e-12,
}
PCI_ID = re.compile(r"(?:[0-9a-f]{4,8}:)?([0-9a-f]{2}:[0-9a-f]{2}\.[0-7])", re.IGNORECASE)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, name):
    require(type(value) in (float, int), f"{name} must be a number")
    require(math.isfinite(value), f"{name} must be finite")
    return value


def integer(data, key, minimum=0):
    value = data[key]
    require(type(value) is int and value >= minimum, f"{key} must be an integer >= {minimum}")
    return value


def close(actual, expected, name, atol=0.0, rtol=0.0):
    difference = abs(actual - expected)
    tolerance = atol + rtol * max(abs(actual), abs(expected))
    require(difference <= tolerance,
            f"{name}: {actual:.17g} vs {expected:.17g}, difference {difference:.5g} > {tolerance:.5g}")
    return {"absolute_difference": difference, "tolerance": tolerance}


def weighted_l2(values, hx, hy):
    return float(np.sqrt(hx * hy * np.sum(np.square(values))))


def interval_overlaps(intervals, lo, hi):
    # Cell endpoints 12*i ± 6 are expressed in units of h/12. At this scale
    # the physical edges -1, 0 and 1 are at n, 6*n and 11*n, respectively.
    nodes = 12 * np.arange(1, intervals, dtype=np.int64)
    return np.maximum(0, np.minimum(nodes + 6, hi) - np.maximum(nodes - 6, lo)) / 12


def physical_geometry(M, N):
    # D is the disjoint union of the left half and the lower-right quarter.
    return (
        interval_overlaps(M, M, 6 * M),
        interval_overlaps(M, 6 * M, 11 * M),
        interval_overlaps(N, N, 11 * N),
        interval_overlaps(N, N, 6 * N),
    )


def sine_coordinates(intervals):
    return (12.0 * np.arange(intervals + 1) - 6.0 * intervals) / (5.0 * intervals)


def sine_eigenvalue(hx, hy):
    return (4 * math.sin(hx / 2) ** 2 / hx ** 2 +
            4 * math.sin(hy / 2) ** 2 / hy ** 2)


@lru_cache(maxsize=None)
def rhs_norm(M, N, manufactured):
    """Weighted norm of correction RHS using separability, even on large grids."""
    hx, hy = WIDTH / M, WIDTH / N
    lam = sine_eigenvalue(hx, hy)
    x, y = sine_coordinates(M)[1:-1], sine_coordinates(N)[1:-1]
    sin_x, cos_x, sin_y, cos_y = np.sin(x), np.cos(x), np.sin(y), np.cos(y)
    scale = 2.0 - lam if manufactured else -lam
    terms = [(scale * sin_x, cos_y), (scale * cos_x, sin_y)]
    if not manufactured:
        left, right, full, bottom = physical_geometry(M, N)
        terms.extend(((left, full), (right, bottom)))
    squares = math.fsum(float(np.dot(ax, bx)) * float(np.dot(ay, by))
                        for ax, ay in terms for bx, by in terms)
    return math.sqrt(hx * hy * squares)


@lru_cache(maxsize=None)
def dense_reference(M, N):
    """Solve the original w system directly with physical-cell intersections."""
    hx, hy = WIDTH / M, WIDTH / N
    x, y = -1.2 + hx * np.arange(M + 1), -1.2 + hy * np.arange(N + 1)
    boundary = np.sin(x[:, None] + y[None, :])
    ax, ay = hx ** -2, hy ** -2
    count = (M - 1) * (N - 1)
    a, b = np.zeros((count, count)), np.zeros(count)

    def intersection(center, step, lo, hi):
        return max(0.0, min(center + step / 2, hi) - max(center - step / 2, lo))

    def index(i, j):
        return (i - 1) * (N - 1) + j - 1

    for i in range(1, M):
        for j in range(1, N):
            left = intersection(x[i], hx, -1, 0) * intersection(y[j], hy, -1, 1)
            lower_right = intersection(x[i], hx, 0, 1) * intersection(y[j], hy, -1, 0)
            fraction = np.clip((left + lower_right) / (hx * hy), 0.0, 1.0)
            reaction = (1 - fraction) / max(hx, hy) ** 4
            row = index(i, j)
            a[row, row] = 2 * ax + 2 * ay + reaction
            b[row] = fraction + reaction * boundary[i, j]
            neighbors = ((i - 1, j, ax), (i + 1, j, ax), (i, j - 1, ay), (i, j + 1, ay))
            for ni, nj, coefficient in neighbors:
                if 0 < ni < M and 0 < nj < N:
                    a[row, index(ni, nj)] = -coefficient
                else:
                    b[row] += coefficient * boundary[ni, nj]
    require(np.array_equal(a, a.T), "dense reference matrix is asymmetric")
    eigenvalue = float(np.linalg.eigvalsh(a)[0])
    require(eigenvalue > 0, "dense reference matrix is not positive definite")
    solution = np.linalg.solve(a, b)
    return solution.reshape(M - 1, N - 1), a, b, eigenvalue


def read_solution(path, M, N, x, y):
    field = np.full((M + 1, N + 1), np.nan)
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        require(reader.fieldnames == ["i", "j", "x", "y", "u", "in_domain"], "unexpected solution CSV header")
        for line, row in enumerate(reader, 2):
            require(None not in row and None not in row.values(), f"malformed CSV row {line}")
            i, j = int(row["i"]), int(row["j"])
            require(0 <= i <= M and 0 <= j <= N, f"invalid solution index ({i},{j})")
            require(np.isnan(field[i, j]), f"duplicate solution index ({i},{j})")
            close(finite(float(row["x"]), "CSV x"), x[i], f"x at ({i},{j})", atol=1e-12)
            close(finite(float(row["y"]), "CSV y"), y[j], f"y at ({i},{j})", atol=1e-12)
            inside = M < 12 * i < 11 * M and N < 12 * j < 11 * N and (12 * i < 6 * M or 12 * j < 6 * N)
            require(int(row["in_domain"]) == inside, f"incorrect D mask at ({i},{j})")
            field[i, j] = finite(float(row["u"]), f"u at ({i},{j})")
    require(np.isfinite(field).all(), "solution has missing nodes")
    return field


def verify_field(row, path):
    M, N = row["M"], row["N"]
    hx, hy = WIDTH / M, WIDTH / N
    x, y = sine_coordinates(M), sine_coordinates(N)
    field = read_solution(path, M, N, x, y)
    sine = np.sin(x[:, None] + y[None, :])
    difference = field - sine
    boundary = max(np.max(np.abs(difference[[0, -1], :])), np.max(np.abs(difference[:, [0, -1]])))
    require(boundary <= 1e-12, f"Dirichlet boundary difference {boundary:.5g} > 1e-12")
    # Verify a homogeneous-boundary correction assembled from the submitted w.
    difference[[0, -1], :] = 0.0
    difference[:, [0, -1]] = 0.0
    interior = field[1:-1, 1:-1]
    c = difference[1:-1, 1:-1]
    left, right, full, bottom = physical_geometry(M, N)
    fraction = left[:, None] * full + right[:, None] * bottom
    ax, ay = hx ** -2, hy ** -2
    reaction = (1 - fraction) / max(hx, hy) ** 4
    lam = sine_eigenvalue(hx, hy)
    s = sine[1:-1, 1:-1]
    rhs = (2.0 - lam) * s if row["test_manufactured"] else fraction - lam * s
    ac = ((2 * ax + 2 * ay + reaction) * c
          - ax * (difference[:-2, 1:-1] + difference[2:, 1:-1])
          - ay * (difference[1:-1, :-2] + difference[1:-1, 2:]))
    independent_residual = weighted_l2(rhs - ac, hx, hy)
    independent_energy = float(hx * hy * np.sum(c * (0.5 * ac - rhs)))
    # Recovering c from the printed w mixes rounded values and can amplify
    # a few ulps by the large diagonal reaction coefficient.
    field_roundoff = 16 * EPS * weighted_l2(4 * ax + 4 * ay + reaction, hx, hy)
    field_roundoff *= max(1.0, float(np.max(np.abs(field))))
    solution_l2 = weighted_l2(interior, hx, hy)
    close(row["solution_l2"], solution_l2, "field solution_l2", atol=1e-11, rtol=1e-11)
    close(row["solution_min"], float(np.min(field)), "field solution_min", atol=1e-12, rtol=1e-12)
    close(row["solution_max"], float(np.max(field)), "field solution_max", atol=1e-12, rtol=1e-12)
    close(row["energy"], independent_energy, "field energy", atol=1e-10, rtol=1e-10)
    close(row["residual_l2"], independent_residual, "field residual_l2", atol=field_roundoff, rtol=1e-6)
    metrics = {
        "nodes": field.size,
        "boundary_max_abs": float(boundary),
        "solution_l2": solution_l2,
        "independent_energy": independent_energy,
        "independent_residual_l2": independent_residual,
        "field_residual_roundoff_budget": float(field_roundoff),
    }
    if row["test_manufactured"]:
        error = float(np.max(np.abs(c)))
        close(row["max_manufactured_error"], error, "manufactured field error", atol=1e-13, rtol=1e-8)
        # Discrete maximum principle with barrier (1.2² - x²)/2.
        bound = 0.5 * 1.2 ** 2 * abs(2.0 - lam) + 1e-8
        require(error <= bound, f"manufactured error {error:.5g} exceeds discrete barrier {bound:.5g}")
        metrics.update(manufactured_error=error, manufactured_error_bound=bound)
    if (M, N) == (9, 11) and not row["test_manufactured"]:
        reference, a, b, eigenvalue = dense_reference(M, N)
        error = float(np.max(np.abs(interior - reference)))
        tolerance_key = ("dense_max_abs" if row["delta"] <= TOLERANCES["dense_max_delta"]
                         else "dense_default_max_abs")
        tolerance = TOLERANCES[tolerance_key]
        residual = float(np.linalg.norm(a @ interior.ravel() - b))
        bound = residual / eigenvalue + 1e-13
        require(error <= tolerance, f"9x11 dense field difference {error:.5g} > {tolerance:.5g}")
        require(float(np.linalg.norm(interior - reference)) <= bound,
                "9x11 dense field difference exceeds residual/eigenvalue bound")
        metrics.update(
            dense_max_difference=error,
            dense_max_tolerance=tolerance,
            dense_error_bound=bound,
            dense_min_eigenvalue=eigenvalue,
            dense_original_residual_l2=math.sqrt(hx * hy) * residual,
        )
    return field, metrics


def problem(row):
    return tuple(row[key] for key in ("M", "N", "steps_requested", "test_manufactured", "delta"))


def config(row):
    return tuple(row[key] for key in ("mode", "ranks", "threads"))


def verify_partition(row):
    px, py = integer(row, "px", 1), integer(row, "py", 1)
    require(px * py == row["ranks"], "process grid product does not match rank count")
    for intervals, parts in ((row["M"], px), (row["N"], py)):
        require(intervals // parts >= 2, "a process has no interior points")
    nx, ny = row["M"] // px + 1, row["N"] // py + 1
    nx_max, ny_max = nx + bool(row["M"] % px), ny + bool(row["N"] % py)
    require(nx_max <= 2 * ny and ny_max <= 2 * nx, "subdomain node aspect outside [1/2, 2]")


def verify_timing(row):
    total = row["total_seconds"]
    phase_tol = 1e-6
    require(total > 0 and row["wall_seconds"] > 0, "total and external wall times must be positive")
    require(row["loops_seconds"] > 0, "loop time must be positive")
    for key in TIMINGS + OPTIONAL_TIMINGS:
        if key in row:
            seconds = finite(row[key], key)
            require(0 <= seconds <= total + phase_tol, f"{key} is negative or exceeds total_seconds")
    require(total <= row["wall_seconds"] + max(0.02, 0.05 * row["wall_seconds"]),
            "internal total exceeds external wall clock")
    loops = row["loops"]
    require(isinstance(loops, dict) and loops, "loops timing map is missing or empty")
    for name, value in loops.items():
        seconds = finite(value, f"loops.{name}")
        require(0 <= seconds <= row["loops_seconds"] + phase_tol, f"invalid loop time {name}")
    # Separate MPI_MAX reductions mean the largest per-rank sum can be
    # smaller than the sum of the separately reduced loop buckets.
    require(row["loops_seconds"] <= math.fsum(loops.values()) + phase_tol,
            "loop total exceeds sum of loop buckets")
    if row["mode"] != "mpi_cuda":
        require(row["h2d_seconds"] == row["d2h_seconds"] == 0, "CPU result has CUDA transfer time")
    if row["mode"] in ("seq", "omp"):
        require(row["halo_seconds"] == row["collective_seconds"] == 0,
                "non-MPI result has MPI halo or collective time")


def verify_gpu(row):
    ranks = row["ranks"]
    require(ranks in (1, 2) and row["threads"] == 1, "expected one MPI rank per GPU and one thread per rank")
    name = row["device_name"]
    require(isinstance(name, str) and name.strip(), "empty GPU model")
    ids = row["device_ids"]
    require(isinstance(ids, list) and len(ids) == ranks, "missing rank-to-GPU mapping")
    identities = []
    for value in ids:
        require(isinstance(value, str) and PCI_ID.fullmatch(value), f"invalid PCI bus ID {value!r}")
        domain, _, bdf = value.lower().rpartition(":")
        # Normalize leading zeroes of the domain while preserving the bus.
        bus_domain, _, bus = domain.rpartition(":")
        identities.append((int(bus_domain or "0", 16), bus or domain, bdf))
    require(len(set(identities)) == ranks, "GPU ranks are not assigned to distinct PCI devices")
    capacity = integer(row, "gpu_total_bytes", 1)
    peak = integer(row, "gpu_bytes", 1)
    values = row["gpu_bytes_by_rank"]
    require(isinstance(values, list) and len(values) == ranks
            and all(type(value) is int and 0 < value <= capacity for value in values),
            "invalid gpu_bytes_by_rank")
    require(max(values) == peak, "gpu_bytes differs from maximum allocation over ranks")


def verify_record(data, metadata, run_id):
    role = metadata["role"]
    require(role in ("check", "benchmark", "pilot"), f"unexpected run role {role!r}")
    case_id = metadata["case_id"]
    require(isinstance(case_id, str) and case_id.strip(), "empty case_id")
    repeat = integer(metadata, "repeat")
    returncode = metadata["returncode"]
    require(type(returncode) is int, "returncode must be an integer")
    require(returncode == 0, f"run exited {returncode}")
    wall = finite(metadata["wall_seconds"], "wall_seconds")
    row = dict(data, role=role, case_id=case_id, repeat=repeat, wall_seconds=wall, returncode=0, run_id=run_id)
    M, N = integer(row, "M", 2), integer(row, "N", 2)
    ranks, threads = integer(row, "ranks", 1), integer(row, "threads", 1)
    mode = row["mode"]
    require(mode in ("seq", "omp", "mpi", "hybrid", "mpi_cuda"), f"unexpected mode {mode!r}")
    if mode in ("seq", "omp"):
        require(ranks == 1, f"{mode} has multiple ranks")
    if mode in ("seq", "mpi"):
        require(threads == 1, f"{mode} has multiple threads")
    verify_partition(row)
    require(row["pi_bounds"] == PI_BOUNDS, "incorrect computational rectangle")
    for name, expected in (("hx", WIDTH / M), ("hy", WIDTH / N), ("epsilon", max(WIDTH / M, WIDTH / N) ** 2)):
        close(finite(row[name], name), expected, name, rtol=1e-12)
    steps = integer(row, "steps_requested")
    iterations = integer(row, "iterations", 1)
    restarts = integer(row, "restarts")
    require(restarts <= min(20, iterations), "invalid number of PCG restarts")
    delta = finite(row["delta"], "delta")
    require(delta > 0, "delta must be positive")
    for key in (*SCALAR_METRICS, *RESIDUAL_METRICS, "update_norm"):
        finite(row[key], key)
    require(min(row[key] for key in (*RESIDUAL_METRICS, "update_norm", "solution_l2")) >= 0, "negative norm")
    require(row["solution_min"] <= row["solution_max"], "solution extrema reversed")
    require(row["energy"] <= 1e-12, "correction energy exceeds the zero initial energy")
    require(type(row["test_manufactured"]) is bool, "test_manufactured must be Boolean")
    if row["test_manufactured"]:
        require(finite(row["max_manufactured_error"], "max_manufactured_error") >= 0, "negative manufactured error")
    if steps:
        require(role != "check", "check runs require convergence")
        require(iterations == steps and row["converged"] is False, "fixed-step run did not complete its exact prefix")
    else:
        require(role == "pilot" or delta <= TOLERANCES["max_converged_delta"], "converged run uses delta > 1e-8")
        require(row["converged"] is True and row["update_norm"] < delta, "update convergence criterion not met")
        require(iterations <= min(200000, (M - 1) * (N - 1)), "iteration count exceeds solver cap")
    norm = rhs_norm(M, N, row["test_manufactured"])
    close(row["residual_rel"], row["residual_l2"] / norm, "relative residual normalization",
          atol=TOLERANCES["rhs_normalization_atol"], rtol=TOLERANCES["rhs_normalization_rtol"])
    row["independent_rhs_l2"] = norm
    verify_timing(row)
    if mode == "mpi_cuda":
        verify_gpu(row)
    return row


def compare(row, seq, fields):
    run_id, reference_id = row["run_id"], seq["run_id"]
    metrics = {}
    fixed = row["steps_requested"] > 0
    for name in SCALAR_METRICS + RESIDUAL_METRICS:
        if fixed:
            atol, rtol = TOLERANCES["fixed_step_atol"], TOLERANCES["fixed_step_rtol"]
        elif name in RESIDUAL_METRICS:
            atol, rtol = TOLERANCES["converged_residual_atol"], TOLERANCES["converged_residual_rtol"]
        else:
            atol, rtol = TOLERANCES["scalar_atol"], TOLERANCES["scalar_rtol"]
        metrics[name] = close(row[name], seq[name], name, atol=atol, rtol=rtol)
    iterations = 0 if fixed else max(2, math.ceil(0.01 * seq["iterations"]))
    metrics["iterations"] = close(row["iterations"], seq["iterations"], "iterations", atol=iterations)
    metrics["restarts"] = {"absolute_difference": abs(row["restarts"] - seq["restarts"]), "tolerance": None}
    if fixed:
        metrics["update_norm"] = close(
            row["update_norm"], seq["update_norm"], "update_norm",
            atol=TOLERANCES["fixed_step_atol"], rtol=TOLERANCES["fixed_step_rtol"],
        )
    else:
        metrics["update_norm"] = close(row["update_norm"], seq["update_norm"], "update_norm", atol=row["delta"])
    if row["test_manufactured"]:
        name = "max_manufactured_error"
        metrics[name] = close(row[name], seq[name], name, atol=TOLERANCES["field_max_abs"], rtol=1e-8)
    result = {
        "run_id": run_id,
        "reference_run_id": reference_id,
        "role": row["role"],
        "metrics": metrics,
    }
    if row["role"] == "check":
        difference = fields[run_id] - fields[reference_id]
        field_max = float(np.max(np.abs(difference)))
        field_l2 = weighted_l2(difference[1:-1, 1:-1], row["hx"], row["hy"])
        require(field_max <= TOLERANCES["field_max_abs"], f"field max_abs {field_max:.5g} > 1e-8")
        require(field_l2 <= TOLERANCES["field_l2_abs"], f"field weighted L2 {field_l2:.5g} > 1e-8")
        result.update(field_max_abs=field_max, field_l2_abs=field_l2)
    return result


def configuration_label(cfg):
    mode, ranks, threads = cfg
    return f"{mode} p{ranks} t{threads}"


def coverage(rows, notes):
    missing = []
    observed = defaultdict(set)
    for row in rows:
        observed[(row["role"], *problem(row))].add(config(row))
    required_checks = (CPU_CONFIGS[0], *GPU_CONFIGS)
    for M, N, manufactured in CHECK_PROBLEMS:
        label = f"check {M}x{N}" + (" manufactured" if manufactured else "")
        groups = [configs for (role, m, n, steps, test, delta), configs in observed.items()
                  if (role, m, n, steps, test) == ("check", M, N, 0, manufactured)]
        best = max(groups, key=lambda group: len(group.intersection(required_checks)), default=set())
        missing.extend(f"{label} missing {configuration_label(cfg)} at common delta"
                       for cfg in required_checks if cfg not in best)
        if (M, N, manufactured) == (80, 80, False):
            notes.extend(f"optional {label} missing {configuration_label(cfg)} at common delta"
                         for cfg in CPU_CONFIGS[1:] if cfg not in best)
    for M, N, required_steps, required in BENCHMARK_MATRIX:
        groups = [configs for (role, m, n, steps, test, delta), configs in observed.items()
                  if (role, m, n, test) == ("benchmark", M, N, False)
                  and (steps > 0 if required_steps is None else steps == required_steps)]
        best = max(groups, key=lambda group: len(group.intersection(required)), default=set())
        steps_label = "common positive prefix" if required_steps is None else f"K={required_steps}"
        missing.extend(f"benchmark {M}x{N} {steps_label} missing {configuration_label(cfg)} at common delta"
                       for cfg in required if cfg not in best)
    return missing


def stats(values):
    return {"min": min(values), "median": median(values), "max": max(values)}


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(*problem(row), *config(row))].append(row)
    result = []
    for key, runs in sorted(groups.items()):
        M, N, steps, test, delta, mode, ranks, threads = key
        timing = {name: stats([row[name] for row in runs]) for name in ("wall_seconds", *TIMINGS, *OPTIONAL_TIMINGS)
                  if all(name in row for row in runs)}
        loops = sorted(set.intersection(*(set(row["loops"]) for row in runs)))
        out = dict(
            M=M, N=N, steps_requested=steps, test_manufactured=test, delta=delta,
            mode=mode, ranks=ranks, threads=threads, count=len(runs), timings=timing,
            loops={name: stats([row["loops"][name] for row in runs]) for name in loops},
            run_ids=[row["run_id"] for row in runs],
        )
        if mode == "mpi_cuda":
            out["gpu_bytes"] = stats([row["gpu_bytes"] for row in runs])
            out["gpu_total_bytes"] = stats([row["gpu_total_bytes"] for row in runs])
        result.append(out)
    baselines = {problem(row): row["timings"] for row in result if row["mode"] == "seq"}
    for row in result:
        if problem(row) in baselines:
            baseline = baselines[problem(row)]
            row["speedups_vs_seq"] = {
                name: baseline[name]["median"] / row["timings"][name]["median"]
                for name in ("wall_seconds", "total_seconds", "solve_seconds")
                if name in baseline and name in row["timings"] and row["timings"][name]["median"] > 0
            }
    return result


def reject_constant(token):
    raise ValueError(f"non-JSON constant {token}")


def read_json(path, root, digests):
    payload = path.read_bytes()
    digests[path.relative_to(root).as_posix()] = hashlib.sha256(payload).hexdigest()
    value = json.loads(payload, parse_constant=reject_constant)
    require(isinstance(value, dict), f"{path.name} must contain a JSON object")
    return value


def validate(root, partial):
    rows, fields, errors, incomplete, pilot_issues, notes, digests = [], {}, [], [], [], [], {}
    raw = root / "raw"
    directories = sorted({path.parent for name in ("metadata.json", "result.json") for path in raw.rglob(name)})
    if not directories:
        errors.append("no run records under raw/")
    groups_seen = set()
    for directory in directories:
        run_id = directory.relative_to(root).as_posix()
        role = None
        try:
            meta = read_json(directory / "metadata.json", root, digests)
            role = meta.get("role")
            data = read_json(directory / "result.json", root, digests)
            row = verify_record(data, meta, run_id)
            signature = (role, *problem(row), *config(row), row["repeat"])
            require(signature not in groups_seen, "duplicate repeat for the same problem and configuration")
            if role == "check":
                path = directory / "solution.csv"
                field, row["field_metrics"] = verify_field(row, path)
                digests[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
                fields[run_id] = field
            groups_seen.add(signature)
            rows.append(row)
        except FileNotFoundError as exc:
            filename = Path(exc.filename).name
            if role == "pilot":
                pilot_issues.append(f"{run_id}: missing {filename}")
            elif role is not None and meta.get("returncode") != 0:
                errors.append(f"{run_id}: run exited {meta.get('returncode')}, missing {filename}")
            else:
                incomplete.append(f"{run_id}: missing {filename}")
        except (OSError, ValueError, TypeError, KeyError, OverflowError, csv.Error, np.linalg.LinAlgError) as exc:
            (pilot_issues if role == "pilot" else errors).append(f"{run_id}: {exc}")

    references = defaultdict(list)
    for row in rows:
        if row["mode"] == "seq" and row["role"] != "pilot":
            references[(row["role"], *problem(row))].append(row)

    comparisons = []
    for row in rows:
        role, run_id = row["role"], row["run_id"]
        if role == "pilot":
            continue
        candidates = references[(role, *problem(row))]
        if not candidates:
            incomplete.append(f"{run_id}: missing same-role sequential reference for identical grid, RHS, delta and steps")
            continue
        seq = min(candidates, key=lambda r: (r["repeat"] != row["repeat"], r["repeat"], r["run_id"]))
        if row["mode"] == "seq":
            seq = min(candidates, key=lambda r: (r["repeat"], r["run_id"]))
            if seq is row:
                continue
        try:
            comparison = compare(row, seq, fields)
            comparisons.append(comparison)
            for name in ("iterations", "restarts"):
                diff = comparison["metrics"][name]["absolute_difference"]
                if diff:
                    notes.append(f"{run_id} vs {seq['run_id']}: {name} differs by {diff}")
        except ValueError as exc:
            errors.append(f"{run_id} vs {seq['run_id']}: {exc}")

    missing = incomplete + coverage(rows, notes)
    checks = [row for row in rows if row["role"] == "check"]
    benchmarks = [row for row in rows if row["role"] == "benchmark"]
    pilots = [row for row in rows if row["role"] == "pilot"]
    benchmark_groups = aggregate(benchmarks)
    status = "failed" if errors or (missing and not partial) else "partial" if missing else "passed"
    summary = dict(
        checks=len(checks), benchmarks=len(benchmarks), pilots=len(pilots),
        benchmark_groups=len(benchmark_groups), comparisons=len(comparisons),
        errors=len(errors), missing=len(missing), warnings=len(notes), pilot_issues=len(pilot_issues),
        max_check_field_abs=max((row["field_max_abs"] for row in comparisons if row["role"] == "check"), default=None),
        max_check_field_l2=max((row["field_l2_abs"] for row in comparisons if row["role"] == "check"), default=None),
        max_dense_difference=max((row["field_metrics"]["dense_max_difference"] for row in checks
                                  if "dense_max_difference" in row["field_metrics"]), default=None),
    )
    return dict(
        schema_version=1, status=status, errors=errors, missing=missing, warnings=notes, pilot_issues=pilot_issues,
        tolerances=TOLERANCES, summary=summary, checks=checks, benchmarks=benchmarks, pilots=pilots,
        benchmark_groups=benchmark_groups, comparisons=comparisons, source_sha256=digests,
        methods={
            "reference": "Sequential run in the same role, with the same M, N, RHS, delta and step mode. "
                         "Prefer the matching repeat where available.",
            "field_max_abs": "Maximum absolute pointwise difference on the entire computational grid.",
            "field_l2_abs": "Square root of hx*hy times the sum of squared differences at interior nodes.",
            "dense_9x11": "Dense original nonzero-Dirichlet system assembled from physical-cell intersections "
                          "with two disjoint rectangles. Compare the field and verify the residual/eigenvalue error bound.",
            "benchmark": "Compare the reported solution norm, extrema, functional, true residual, relative residual "
                         "and update to the matched reference. Reconstruct the correction RHS norm independently. "
                         "Compare timings and numerical results only at matching workload and stopping mode.",
            "scalar_comparison": "Allow absolute plus relative tolerance scaled by the larger magnitude. "
                                 "Residuals at convergence allow 5 percent variation near the stopping iteration. "
                                 "Fixed prefixes use a tighter common scalar tolerance, with exactly K steps.",
            "timing": "Report raw durations and min/median/max summaries, excluding pilots. Speedup is the "
                      "matched sequential median divided by the run group median for the same timing field.",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("received/v8_mpi_gpu"))
    parser.add_argument("--output", type=Path, help="Defaults to ROOT/validation.json")
    parser.add_argument("--partial", action="store_true", help="Report missing coverage without failing on it")
    args = parser.parse_args()
    output = args.output or args.root / "validation.json"
    result = validate(args.root, args.partial)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as file:
        temporary = Path(file.name)
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    temporary.replace(output)
    print(f"{result['status'].upper()} {output}")
    for key, count in result["summary"].items():
        if isinstance(count, int):
            print(f"  {key} {count}")
    for error in result["errors"]:
        print(f"  ERROR {error}")
    return int(result["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
