import os, random, statistics, struct, subprocess as sp, shlex
from pathlib import Path

W = Path(os.environ["Q4_WORK"]) / "engine"
dest = W / "gaps"
build = W / "build"


def call(cmd, cwd=dest, **kw):
    print(shlex.join(map(str, cmd)), flush=True)
    return sp.run(cmd, cwd=cwd, check=True, **kw)


def unit():
    cpp = dest / "selector.cpp"
    cpp.write_text(
        '#include "ggml.h"\n#include "router.hpp"\n#include <iostream>\n'
        "int main(){float w[16]; double t[32]={}; while(std::cin>>w[0]) {"
        "for(int j=1;j<16;j++) std::cin>>w[j]; for(int m=6;m<=8;m++) "
        'std::cout<<q4route::select_k(w,8,16,m,0,t,0)<<" ";std::cout<<std::endl;}}'
    )
    call(
        [
            "/usr/bin/c++",
            "-std=c++17",
            "-O2",
            "-I",
            W / "src/ggml/include",
            "-I",
            W / "src/src",
            cpp,
            "-L",
            build / "bin",
            "-lggml-base",
            "-Wl,-rpath," + str(build / "bin"),
            "-o",
            "selector",
        ]
    )
    rng = random.Random(263)
    tests = [
        [0.025] * 12 + [0.01] * 4,
        [1] * 16,
        [1] * 8 + [0.75] * 8,
        [1] * 15 + [0.5],
        [1] * 8 + [0.75] * 4 + [0.5625] * 4,
        [5] * 9 + [4] * 7,
        [1] * 8 + [0.85] * 4 + [0.4] * 4,
        [1] * 12 + [0] * 4,
    ]
    tests += [sorted([rng.random() for _ in range(16)], reverse=True) for _ in range(2000)]
    expected = []
    for a in tests:
        w = struct.unpack("16f", struct.pack("16f", *a))
        g = [(x - y) / max(x, 1e-30) for x, y in zip(w[7:], w[8:])]
        med = statistics.median(g)
        th = max(0.1, med + 3 * 1.4826 * statistics.median(abs(x - med) for x in g))
        expected.append(
            [
                8 + g.index(max(g)) if max(g) > 0 else 16,
                next((i for i, v in enumerate(g, 8) if v >= 0.2), 16),
                next((i for i, v in enumerate(g, 8) if v > th), 16),
            ]
        )
    raw = call(
        ["./selector"],
        input="".join(" ".join(map(str, x)) + "\n" for x in tests),
        text=True,
        stdout=sp.PIPE,
    ).stdout
    actual = [list(map(int, line.split())) for line in raw.splitlines()]
    assert actual == expected and actual[0] == [12] * 3 and actual[1] == [16] * 3
    return dict(vectors=len(actual), comparisons=len(actual) * 3, edges=actual[:8], seed=263)


print(unit())
