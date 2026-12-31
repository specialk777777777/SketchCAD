"""What the packaged app starts. Also:
    SketchCAD build PROJECT -o part.stl         as on the command line
    SketchCAD --self-test PROJECT shot.png      build in the real window, save a picture of it, quit
                                                (the release workflow runs this on every package)
With SKETCHCAD_LOG=file, everything it has to say goes there, and it gives up after 5 minutes
instead of waiting behind a message box."""
import os
import sys

LOG = os.environ.get("SKETCHCAD_LOG")
if LOG:
    import faulthandler
    sys.stdout = sys.stderr = open(LOG, "a", encoding="utf-8", buffering=1)
    faulthandler.enable(sys.stderr)
    faulthandler.dump_traceback_later(300, exit=True, file=sys.stderr)

if sys.stdout is None:                      # a windowed app on Windows has no console to write to
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

def self_test(project: str, shot: str) -> int:
    import time

    from PySide6.QtWidgets import QApplication
    from sketchcad import petrel_qt as P
    from sketchcad.app import EXTRA_QSS, MainWindow, dispose
    app = QApplication(sys.argv[:1])
    P.apply(app, EXTRA_QSS)
    print("self test: opening the window", flush=True)
    w = MainWindow(project)
    w.resize(1500, 900)
    w.show()
    print("self test: building", flush=True)
    w.build_model()
    end = time.time() + 240
    while time.time() < end and (w.shape is None or w._thread is not None):
        app.processEvents()
        time.sleep(0.02)
    for _ in range(100):
        app.processEvents()
        time.sleep(0.02)
    ok = w.shape is not None and w.preview.gl is not None and w.grab().save(shot)
    print("self test:", "built, picture saved" if ok else "FAILED", flush=True)
    w._ok_to_leave = lambda: True               # no question about unsaved changes
    w.close()
    dispose(app, w)
    print("self test: closed", flush=True)
    return 0 if ok else 1


def run() -> int:
    from sketchcad import lite
    lite.install()
    if len(sys.argv) == 4 and sys.argv[1] == "--self-test":
        return self_test(*sys.argv[2:])         # and leaves the way the app does, to test that too
    from sketchcad.cli import main
    return main()


if __name__ == "__main__":
    try:
        sys.exit(run())
    except Exception:
        if not LOG:
            raise
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
