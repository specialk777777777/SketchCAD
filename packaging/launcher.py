"""What the packaged app starts. Also:
    SketchCAD build PROJECT -o part.stl         as on the command line
    SketchCAD --self-test PROJECT shot.png      build in the real window, save a picture of it, quit
                                                (the release workflow runs this on every package)"""
import os
import sys

if sys.stdout is None:                      # a windowed app on Windows has no console to write to
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

from sketchcad import lite  # noqa: E402

lite.install()


def self_test(project: str, shot: str) -> int:
    import time

    from PySide6.QtWidgets import QApplication
    from sketchcad import petrel_qt as P
    from sketchcad.app import EXTRA_QSS, MainWindow
    app = QApplication(sys.argv[:1])
    P.apply(app, EXTRA_QSS)
    w = MainWindow(project)
    w.resize(1500, 900)
    w.show()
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
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--self-test":
        code = self_test(*sys.argv[2:])
        os._exit(code)                      # the window would ask about unsaved changes
    from sketchcad.cli import main
    sys.exit(main())
