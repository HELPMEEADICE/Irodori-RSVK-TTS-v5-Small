"""Read a single-process Nsight Systems SQLite export. Never use trace sums as wall time."""
import argparse
from contextlib import closing
import csv
from pathlib import Path
import sqlite3


def report(db, output, *, graph_only=False, demangle=False):
    # Keep launches with different resource requirements distinct, even if
    # the library gives them the same shortName (notably Kernel2).
    name_id = "demangledName" if demangle else "shortName"
    where = "WHERE k.graphId>0" if graph_only else ""
    kernels = db.execute(f"""
        SELECT s.value AS kernel, k.deviceId AS device,
               k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ,
               k.registersPerThread, k.staticSharedMemory, k.dynamicSharedMemory,
               COUNT(*) AS launches, SUM(CASE WHEN k.graphId>0 THEN 1 ELSE 0 END) AS graph_nodes,
               SUM(k.end-k.start) AS total_ns
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.{name_id}=s.id
        {where}
        GROUP BY 1,2,3,4,5,6,7,8,9,10,11
        ORDER BY total_ns DESC, kernel, device, gridX, gridY, gridZ
    """)
    rows = kernels.fetchall()
    count, ns = db.execute(
        f"SELECT COUNT(*),SUM(end-start) FROM CUPTI_ACTIVITY_KIND_KERNEL k {where}"
    ).fetchone()
    if not rows or sum(row[-3] for row in rows) != count or sum(row[-1] for row in rows) != ns:
        raise ValueError("Incomplete kernel names or empty capture")
    print(f"{count} launches, {sum(r[-2] for r in rows)} graph nodes, {ns / 1e6:.3f} ms cumulative")
    if not graph_only:
        for name, n, size, elapsed in db.execute("""
            SELECT e.label,COUNT(*),SUM(m.bytes),SUM(m.end-m.start)
            FROM CUPTI_ACTIVITY_KIND_MEMCPY m
            LEFT JOIN ENUM_CUDA_MEMCPY_OPER e ON m.copyKind=e.id
            GROUP BY m.copyKind ORDER BY m.copyKind
        """):
            print(f"{name} {n} copies, {size} bytes, {elapsed / 1e6:.3f} ms")
    with output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow([column[0] for column in kernels.description])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--graph-only", action="store_true",
                        help="restrict kernel statistics to graph nodes and omit process-wide copies")
    parser.add_argument("--demangle", action="store_true",
                        help="distinguish cuBLAS templates that share a short name")
    args = parser.parse_args()
    uri = args.capture.resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        report(connection, args.output, graph_only=args.graph_only, demangle=args.demangle)
