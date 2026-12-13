"""Original migration audits and delegated analyses built on frozen public material."""

import csv
from io import StringIO
from pathlib import Path

from . import public
from .artifacts import grade_object

LONG = ("long-pools", "long-queue", "long-glob", "long-stats")
TEAM = ("team-majors", "team-ratings", "team-movies", "team-basketball")
CACHE = public.CACHE.parent / "context-team"
CPYTHON = "60403a5409ff2c3f3b07dd2ca91a7a3e096839c7"  # v3.13.0
PY_URL = f"https://github.com/python/cpython/tree/{CPYTHON}"
DATA_URL = f"https://github.com/{public.FIVETHIRTYEIGHT}/tree/{public.FIVE_REV}"
SOURCES = {
    **{task: PY_URL for task in LONG},
    "team-majors": DATA_URL + "/college-majors",
    "team-ratings": DATA_URL + "/fandango",
    "team-movies": DATA_URL + "/bechdel",
    "team-basketball": DATA_URL + "/nba-elo",
}

# Upstream paths, byte counts and integrity pins required by public.source_bytes.
PY_FILES = {
    "Doc/whatsnew/3.11.rst": (110741, "12c9a1516911c76c2f68eb33ad5896d0b391315445425a9214e8f239dbda7f28"),
    "Doc/whatsnew/3.12.rst": (94325, "79736511e354c2e7b5841c6cb09fec1b417d509d75db9c8068d15ceb037c1ff6"),
    "Doc/whatsnew/3.13.rst": (105803, "313d882ef4a593f3cca9bf73da1a6b16e5c55aecb3e044ee7864a1a07b5aac6c"),
    "Doc/library/concurrent.futures.rst": (22467, "b7badfc7248121ef632865bcecec4ce344fdd79818adeb94a65f5859376512f8"),
    "Doc/library/os.rst": (202419, "c4a4a02e0c37b60cebe1f21aabb1a3ba576d27277342822412492b1ebac3749f"),
    "Doc/library/pathlib.rst": (61084, "c1d6793810ecd9a20d75030ce5489cd94151a1b71063b3052e4ae529351eda4c"),
    "Doc/library/queue.rst": (11427, "b5079e5d58c36582f7cce6154785a0c2e614b1b598e33e787d14bf2cc95138c0"),
    "Doc/library/statistics.rst": (43667, "97a7ce318597d6cb9a7f8bfc1f123cd70077249bef13e21e58e1334a72902bbb"),
    "Lib/concurrent/futures/process.py": (35748, "422227f6bef1376fde12f37b02440544df1de3c787fd8b2f0139d7552019d750"),
    "Lib/concurrent/futures/thread.py": (8900, "0c3e352765009bc8ecab1bf8f0487fd95692f411e3b8371584ae9ab5ccd1c70f"),
    "Lib/pathlib/_local.py": (31468, "cca3cb1978b8ffc85c1a1cb29d84bd40f2bc174472bed1e1f2decf650951c0cf"),
    "Lib/queue.py": (13481, "15d3d5e1acaa7cb3a2f836ff2c9001f6a9272107e73b9c6f4e71fee62cb654a1"),
    "Lib/statistics.py": (61831, "0f618d7c13e99f5289d5e2a20ba8b7340be27ab424f2bffb739ab3be291fe261"),
}
CSV_FILES = {
    "college-majors/recent-grads.csv": (26872, "754566bc1b3717e03d0da656971dacee733e45e2f6a30a902f8260cc536b0f37"),
    "college-majors/all-ages.csv": (17902, "8ccbbf3eca55c863da4c1e0a9e20f326e41cb0c4239004235715b4335052d5ff"),
    "fandango/fandango_scrape.csv": (17468, "cd34c96e640ca2c2c82a771f4cdbe1ea5802b86cc488d5181aa8dde1c574797d"),
    "fandango/fandango_score_comparison.csv": (15144, "f7d626fe7bf22f65f7e862e0aad68c9f228cb05951ce24d862b1638bf70f51f1"),
    "bechdel/movies.csv": (207689, "69310a39f8b318450d48cd08a7060de37a5185ca1870ce4194418e2092d392c4"),
    "nba-elo/nbaallelo.csv": (18173265, "d46ed3540ee8d9eca31b3e94cc8c777e0be5156173d814ebf65b8195e8d616bc"),
}

AUDIT = (
    "This is a custom migration audit based on the supplied public CPython 3.13.0 snapshot. "
    "Use Doc/whatsnew, Doc/library and Lib, not the installed Python version. "
    "Provide evidence as an array of 1-based physical line numbers (count blank lines), "
    "one integer per requested location in order. "
)
DELEGATE = (
    "This is a custom analysis of public FiveThirtyEight data. Use two native subagents "
    "in parallel, one per input file. Launch both before waiting; have each independently "
    "compute and return its findings without writing files. As the parent, reconcile both "
    "reports and write the deliverable yourself. The entire team shares 20 model requests; "
    "aim for at most 4 per worker. "
)
OUTPUT = " Save a single JSON object in result.json at workspace root, with exactly the requested keys."

QUESTIONS = {
    "long-pools": (
        "Plan default concurrent.futures capacity on 96-CPU hosts. Report counter as the new "
        "fully qualified CPU counting function name without parentheses. Report linux and windows "
        "as arrays each containing three [thread workers, process workers] pairs for the cases "
        "where that function returns 6, 96, and None respectively (max_workers omitted, no overrides). "
        "Include evidence: the What's New concurrent.futures bullet line naming the new counter; "
        "its os.rst function directive; the concurrent.futures.rst line stating the explicit "
        "Windows maximum numerically (first such line); the thread.py default assignment "
        "using the counter; and the process.py default assignment using the counter."
    ),
    "long-queue": (
        "A queue.Queue gets 9 successful puts, then 4 gets and 2 task_done calls. No other "
        "operations race with shutdown. Compare shutting down now with default arguments "
        "versus immediate=True. Return default and immediate, each as [items remaining, "
        "unfinished_tasks, would join return without further task_done calls (boolean)] right "
        "after shutdown. Return put_error as the unqualified exception name raised by a new "
        "put_nowait on either queue. Include evidence: the What's New bullet introducing this "
        "synchronous shutdown; its queue.rst method directive; the queue.py line decrementing "
        "the counter inside shutdown; and the while statement in Queue.join."
    ),
    "long-glob": (
        "Audit Path.rglob('*.py') on case-sensitive POSIX. The search root contains only a "
        "real directory src with a.py and B.PY, plus a directory symlink alias pointing to src. "
        "Return defaults and expanded as lexicographically sorted arrays of matching paths "
        "relative to the root (use /, do not resolve aliases), first with default options, then "
        "with both case-insensitive matching and recursive symlink traversal enabled. Return "
        "options as the exact keyword arguments object for the latter, and versions as two "
        "major.minor strings when the case and symlink options respectively first appeared. "
        "Include evidence: the What's New bullet start for each option in that same order; "
        "the pathlib.rst Path.rglob method directive; and the _local.py line inside rglob "
        "that prepends the recursive wildcard to the pattern."
    ),
    "long-stats": (
        "Audit a streaming report migrating to statistics. Return single as quantiles([17], n=5), "
        "and empty_error as the unqualified exception name for quantiles([]). To plot a cumulative "
        "distribution estimate with the default kernel, report kde_options as the explicit keyword "
        "arguments object for just the kernel name and cumulative switch. Return local_kernels as "
        "the alphabetically sorted list of every bandwidth-limited kernel name including aliases "
        "listed under kde in the library reference. Include evidence: the What's New bullet start "
        "introducing kde (not the sampler); the statistics.rst line beginning the sentence about "
        "kernels that only give weight within the bandwidth; the quantiles versionchanged directive "
        "for singleton inputs; and the statistics.py singleton return line in quantiles."
    ),
    "team-majors": (
        "Compare recent-grads.csv and all-ages.csv. In each, keep Business majors with Employed "
        "at least 10000. Select the four highest Median values, ranking majors by descending "
        "Median then ascending Major_code. Return recent and all_ages as ranked arrays of "
        "[Major_code string, Median dollars]. For majors on both shortlists, return gaps as "
        "[Major_code string, all-ages minus recent Median dollars] pairs sorted by code."
    ),
    "team-ratings": (
        "Audit fandango_scrape.csv and fandango_score_comparison.csv separately. Keep films "
        "with at least 1000 Fandango votes where displayed Fandango stars exceed the underlying "
        "Fandango rating by at least 0.4 (exact decimal arithmetic). Return scrape and comparison "
        "each as [qualifying film count, sum of their Fandango votes]. Match qualifying films "
        "by exact FILM; return overlap as the intersection count and scrape_only as the "
        "alphabetically sorted array of qualifying FILM strings exclusive to the scrape."
    ),
    "team-movies": (
        "Compare the two Bechdel film cohorts in 1990s.csv and 2000s.csv. In each, require "
        "binary PASS, budget_2013$ at least 50000000, and a numeric domgross_2013$. Compute "
        "domgross_2013$ minus budget_2013$ for each qualifying film. Return early and late, "
        "each as [qualifying count, sum of differences, imdb ID with greatest difference, "
        "greatest difference] (tie by smallest ID). Return change as late sum minus early sum."
    ),
    "team-basketball": (
        "Compare NBA playoff upsets in seasons-2000-04.csv and seasons-2010-14.csv. Count "
        "winning away-team rows only (game_location A, game_result W, is_playoffs 1, lg_id NBA, "
        "forecast strictly below 0.30). Keep both _iscopy values; each game has two perspectives. "
        "Return early and late, each as [qualifying count, game_id with largest winning margin, "
        "that margin in points] (tie by smallest ID). Return repeat as an alphabetically sorted "
        "array of fran_id strings with at least two qualifying wins in EACH period."
    ),
}

EXPECTED = {
    "long-pools": {
        "counter": "os.process_cpu_count",
        "linux": [[10, 6], [32, 96], [5, 1]],
        "windows": [[10, 6], [32, 61], [5, 1]],
        "evidence": [766, 5532, 253, 145, 660],
    },
    "long-queue": {
        "default": [5, 7, False], "immediate": [0, 2, False],
        "put_error": "ShutDown", "evidence": [1151, 239, 252, 107],
    },
    "long-glob": {
        "defaults": ["src/a.py"],
        "expanded": ["alias/B.PY", "alias/a.py", "src/B.PY", "src/a.py"],
        "options": {"case_sensitive": False, "recurse_symlinks": True},
        "versions": ["3.12", "3.13"], "evidence": [810, 1106, 1319, 619],
    },
    "long-stats": {
        "single": [17, 17, 17, 17], "empty_error": "StatisticsError",
        "kde_options": {"kernel": "normal", "cumulative": True},
        "local_kernels": ["biweight", "cosine", "epanechnikov", "parabolic", "quartic",
                          "rectangular", "triangular", "triweight", "uniform"],
        "evidence": [1225, 287, 712, 1079],
    },
    "team-majors": {
        "recent": [["6212", 51000], ["6204", 50000], ["6207", 47000], ["6205", 46000]],
        "all_ages": [["6212", 72000], ["6201", 65000], ["6204", 65000], ["6205", 65000]],
        "gaps": [["6204", 15000], ["6205", 19000], ["6212", 21000]],
    },
    "team-ratings": {
        "scrape": [25, 130753], "comparison": [23, 127796], "overlap": 23,
        "scrape_only": ["Baahubali: The Beginning (2015)", "Bajrangi Bhaijaan (2015)"],
    },
    "team-movies": {
        "early": [57, 3641726367, "tt0120338", 665642731],
        "late": [129, 3207221044, "tt0298148", 457793564],
        "change": -434505323,
    },
    "team-basketball": {
        "early": [25, "200005220LAL", 29], "late": [33, "201005110CLE", 32],
        "repeat": ["Pacers", "Sixers"],
    },
}


def _periods(workspace, content, year_field, ranges):
    """Split by publication year or season only; preserve all columns and both team views."""
    rows = csv.reader(StringIO(content.decode("utf-8"), newline=""))
    header = next(rows)
    index = header.index(year_field)
    with (
        (workspace / ranges[0][0]).open("w", newline="", encoding="utf-8") as first,
        (workspace / ranges[1][0]).open("w", newline="", encoding="utf-8") as second,
    ):
        writers = [csv.writer(first), csv.writer(second)]
        for writer in writers:
            writer.writerow(header)
        for row in rows:
            for writer, (_, start, stop) in zip(writers, ranges):
                if start <= int(row[index]) <= stop:
                    writer.writerow(row)


def prepare(task_id: str, workspace: Path) -> str:
    question = QUESTIONS[task_id]
    workspace.mkdir(parents=True, exist_ok=True)
    if task_id in LONG:
        for path, (size, digest) in PY_FILES.items():
            source = public._source("python/cpython", CPYTHON, path, digest, size,
                                    "PSF-2.0", PY_URL + "/LICENSE")
            target = workspace / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(public.source_bytes(source, cache=CACHE))
        return AUDIT + question + OUTPUT

    directory = SOURCES[task_id].removeprefix(DATA_URL + "/")
    for path, (size, digest) in CSV_FILES.items():
        if Path(path).parent.name != directory:
            continue
        source = public._source(public.FIVETHIRTYEIGHT, public.FIVE_REV, path, digest, size,
                                "CC-BY-4.0", public.FIVE_LICENSE)
        content = public.source_bytes(source, cache=CACHE)
        if task_id == "team-movies":
            _periods(workspace, content, "year",
                     [("1990s.csv", 1990, 1999), ("2000s.csv", 2000, 2009)])
        elif task_id == "team-basketball":
            _periods(workspace, content, "year_id",
                     [("seasons-2000-04.csv", 2000, 2004), ("seasons-2010-14.csv", 2010, 2014)])
        else:
            (workspace / source["filename"]).write_bytes(content)
    return DELEGATE + question + OUTPUT


def grade(task_id: str, workspace: Path) -> dict[str, bool]:
    if workspace.is_symlink():
        return {"artifact_fields": False}
    return grade_object(workspace, EXPECTED[task_id])
