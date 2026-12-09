import argparse
import sys

from PySide6.QtWidgets import QApplication

from disha_darshak.app import DishaDarshakApp


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Disha Darshak overhead localization"
    )
    parser.add_argument(
        "--video",
        help="replay a video file instead of opening a webcam",
    )
    args, qt_args = parser.parse_known_args(argv)
    app = QApplication([sys.argv[0], *qt_args])
    window = DishaDarshakApp(video_path=args.video)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
