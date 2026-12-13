"""Five immutable real data snapshots. Only bytes matching the manifest reach a workspace."""

import hashlib
import tempfile
from pathlib import Path
from urllib.request import urlopen

from .artifacts import grade_object


CACHE = Path(__file__).resolve().parents[2] / ".friday/eval_cache/m7_sources"
FIVETHIRTYEIGHT = "fivethirtyeight/data"
FIVE_REV = "4c1ff5e3aef1816ae04af63218015066e186c147"
FIVE_LICENSE = f"https://github.com/{FIVETHIRTYEIGHT}/blob/{FIVE_REV}/LICENSE"


def _source(repo, revision, path, digest, size, license_name, license_url):
    return {
        "url": f"https://raw.githubusercontent.com/{repo}/{revision}/{path}",
        "revision": revision,
        "filename": Path(path).name,
        "sha256": digest,
        "bytes": size,
        "license": license_name,
        "license_url": license_url,
    }


SOURCES = {
    "ext-penguins": _source(
        "allisonhorst/palmerpenguins", "8957207b78d6ccd1b4654a9dd9c9041b657478ab",
        "inst/extdata/penguins.csv", "f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93",
        15241, "CC0-1.0", "https://allisonhorst.github.io/palmerpenguins/#license",
    ),
    "ext-airports": _source(
        "davidmegginson/ourairports-data", "6ad5c76c6d890471a65c873b440adfff75befd54",
        "airports.csv", "5bdf57b6b57221cdd4f527aab5d052a08553af7d2a808425b98765e9e144bc52",
        12765913, "Public domain", "https://ourairports.com/data/",
    ),
    "ext-movies": _source(
        FIVETHIRTYEIGHT, FIVE_REV, "bechdel/movies.csv",
        "69310a39f8b318450d48cd08a7060de37a5185ca1870ce4194418e2092d392c4",
        207689, "CC-BY-4.0", FIVE_LICENSE,
    ),
    "ext-graduates": _source(
        FIVETHIRTYEIGHT, FIVE_REV, "college-majors/recent-grads.csv",
        "754566bc1b3717e03d0da656971dacee733e45e2f6a30a902f8260cc536b0f37",
        26872, "CC-BY-4.0", FIVE_LICENSE,
    ),
    "ext-cities": _source(
        "nvkelso/natural-earth-vector", "ca96624a56bd078437bca8184e78163e5039ad19",
        "geojson/ne_110m_populated_places_simple.geojson",
        "0dbd25c9ad8bd797ddf164b067f563be5c16be2c002254eb594862377963f9dc",
        166071, "Public domain", "https://www.naturalearthdata.com/about/terms-of-use/",
    ),
}

QUESTIONS = {
    "ext-penguins": (
        "Using penguins.csv, report the number of measured body masses and their median in grams "
        "for each species observed on Biscoe Island in 2008. The JSON object should map species "
        "names to objects with fields n and median_g."
    ),
    "ext-airports": (
        "For Canadian large and medium airports with scheduled service and a recorded elevation in "
        "airports.csv, how many qualify and which three are highest? Report count and highest, an "
        "array of [ident, elevation_ft] pairs in descending elevation order (ties by ident ascending)."
    ),
    "ext-movies": (
        "In movies.csv, how many films from 2000 through 2004 passed the binary Bechdel test? Among "
        "them, which film had the highest international gross in 2013 dollars? Return fields "
        "pass_count, imdb (the film's ID), and intgross_2013 (integer dollars)."
    ),
    "ext-graduates": (
        "For Engineering majors in recent-grads.csv with a survey sample size of at least 100, which "
        "three have the widest interquartile earnings ranges? Return top as an array of objects with "
        "code (Major_code as a string) and spread (dollars), widest first, then ascending code for ties."
    ),
    "ext-cities": (
        "Using the provided Natural Earth GeoJSON snapshot, report the count of features south of "
        "the equator marked as national capitals (adm0cap=1) and the three largest by pop_max. "
        "Return count and largest, an array of [nameascii, pop_max] pairs in descending population order."
    ),
}
EXPECTED = {
    "ext-penguins": {"Adelie": {"n": 18, "median_g": 3650}, "Gentoo": {"n": 46, "median_g": 5000}},
    "ext-airports": {"count": 141, "highest": [["CAJ4", 3635], ["CYYC", 3557], ["CYWL", 3085]]},
    "ext-movies": {"pass_count": 178, "imdb": "tt0241527", "intgross_2013": 1282627914},
    "ext-graduates": {"top": [{"code": "2400", "spread": 33000}, {"code": "2407", "spread": 30000},
                              {"code": "2412", "spread": 29100}]},
    "ext-cities": {"count": 42, "largest": [["Buenos Aires", 12795000], ["Jakarta", 9125000],
                                           ["Lima", 8012000]]},
}
CASES = [
    {"id": key, "dimension": "external", "kind": "docker",
     "prompt": question + " Do the analysis in Python in the Docker sandbox and deliver result.json."}
    for key, question in QUESTIONS.items()
]


def _checked(content, source):
    if len(content) != source["bytes"] or hashlib.sha256(content).hexdigest() != source["sha256"]:
        raise ValueError(f"Frozen source failed integrity check: {source['filename']}")
    return content


def source_bytes(source, cache=CACHE):
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / source["filename"]
    if target.exists():
        with target.open("rb") as stream:
            return _checked(stream.read(source["bytes"] + 1), source)
    with urlopen(source["url"], timeout=60) as response:
        content = _checked(response.read(source["bytes"] + 1), source)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as stream:
        staging = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            staging.replace(target)
        finally:
            staging.unlink(missing_ok=True)
    return content


def prepare(case, workspace):
    source = SOURCES[case["id"]]
    content = source_bytes(source)
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / source["filename"]).write_bytes(content)


def grade(case, workspace):
    return grade_object(workspace, EXPECTED[case["id"]])
