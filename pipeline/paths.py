#!/usr/bin/env python3
"""Where everything outside this project lives. The only file that knows.

    python3 pipeline/paths.py            show what was found and what is missing

Each item is looked up in its usual places. To use another location, set the
variable before running `source env.sh`, for example:

    export CHESS_STOCKFISH=/opt/stockfish/stockfish

  CHESS_STUDIO      SystemOne Studio / LayaStudio app folder (contains layastudio/)
  CHESS_PYTHON      Python that has PyTorch (default: the one inside Studio)
  CHESS_JULIA       base Julia model folder (contains julia/ and tokenizer/)
  CHESS_LAYA        base Laya model folder (contains tokenizer/)
  CHESS_STOCKFISH   Stockfish program
  CHESS_LICHESS     lichess_db_standard_rated_*.pgn.zst
"""
import glob, os, shlex, shutil, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = "~/.cache/systemone/models"


class Missing(SystemExit):
    """Stops the program with a readable message instead of a traceback."""


def _find(var, what, check, patterns, extra=()):
    """The variable if set, else the first match; the newest name wins in a folder."""
    own = os.environ.get(var)
    if own:
        own = os.path.abspath(os.path.expanduser(own))
        if check(own):
            return own
        raise Missing(f"{var} is set to {own}, but that is not {what}.")
    for path in extra:
        if path and check(path):
            return path
    for pattern in patterns:
        pattern = os.path.join(ROOT, os.path.expanduser(pattern))
        for path in sorted(glob.glob(pattern), reverse=True):
            if check(path):
                return os.path.normpath(path)
    raise Missing(f"Could not find {what}. Set {var} to its location; "
                  "see Setup in README.md.")


def _has(*names):
    return lambda p: all(os.path.exists(os.path.join(p, n)) for n in names)


def _program(p):
    return os.path.isfile(p) and os.access(p, os.X_OK)


def studio():
    return _find("CHESS_STUDIO", "the SystemOne Studio app folder", _has("layastudio"),
                 ["~/.local/share/systemone/studio/app", "../LayaStudio", "~/LayaStudio"])


def julia():
    return _find("CHESS_JULIA", "the base Julia model folder", _has("julia", "tokenizer"),
                 [f"{MODELS}/supersonic-labs--julia-1/snapshots/*"])


def laya():
    return _find("CHESS_LAYA", "the base Laya model folder",
                 _has("tokenizer", "rl_agent_config.json"),
                 [f"{MODELS}/convai-innovations--laya/snapshots/*"])


def stockfish():
    return _find("CHESS_STOCKFISH", "the Stockfish program", _program,
                 ["~/tools/stockfish/stockfish*", "~/tools/stockfish/stockfish/stockfish*",
                  "stockfish/stockfish*", "../stockfish/stockfish*", "~/stockfish/stockfish*",
                  "~/Downloads/stockfish/stockfish*"],
                 extra=[shutil.which("stockfish")])


def lichess():
    name = "lichess_db_standard_rated_*.pgn.zst"
    return _find("CHESS_LICHESS", "a Lichess game file (" + name + ")", os.path.isfile,
                 [name, "data/" + name, "../" + name, "~/Downloads/" + name])


def python():
    def in_studio():
        try:
            return os.path.join(studio(), ".venv/bin/python")
        except Missing:
            return None
    return _find("CHESS_PYTHON", "a Python with PyTorch", _program, [], extra=[in_studio()])


def pythonpath():
    return os.pathsep.join([os.path.join(ROOT, "pipeline/pylibs"), studio(), julia()])


def shell():
    """Lines for env.sh to evaluate."""
    for key, value in (("CHESS_FT_DIR", ROOT), ("PY", python()), ("PYTHONPATH", pythonpath())):
        print(f"export {key}={shlex.quote(value)}")


def show():
    missing = 0
    for label, find, needed in (
            ("Python", python, "everything"), ("Studio", studio, "everything"),
            ("Julia base", julia, "everything"), ("Laya base", laya, "first Laya training"),
            ("Stockfish", stockfish, "scoring; matches without --no-eval"),
            ("Lichess file", lichess, "making training data")):
        try:
            print(f"  ok       {label:13s} {find()}")
        except Missing as e:
            missing += 1
            print(f"  MISSING  {label:13s} {e}\n{'':25s}needed for: {needed}")
    libs = os.path.join(ROOT, "pipeline/pylibs")
    if _has("chess", "zstandard")(libs):
        print(f"  ok       {'Libraries':13s} {libs}")
    else:
        missing += 1
        print(f"  MISSING  {'Libraries':13s} run: python3 -m pip install --target "
              "pipeline/pylibs chess==2.1.0 zstandard==0.26.0")
    return missing


if __name__ == "__main__":
    if "--shell" in sys.argv:
        shell()
    else:
        sys.exit(1 if show() else 0)
