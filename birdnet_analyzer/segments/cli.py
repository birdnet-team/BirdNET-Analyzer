import logging
import os

from birdnet_analyzer.utils import runtime_error_handler

logger = logging.getLogger(__name__)


@runtime_error_handler
def main():
    from birdnet_analyzer import cli, segments

    parser = cli.segments_parser()
    args = parser.parse_args()

    if args.percent is not None and args.collection_mode == "balanced":
        parser.error("--percent can't be used with --collection_mode balanced.")

    for path in (args.audio_input, args.results):
        if path:
            os.stat(path)

    if not segments(**vars(args)):
        raise ValueError(
            "No segments were extracted: no recording in the audio folder has a "
            "result file with detections between --min_conf and --max_conf. "
            "Segments are read from the Raven selection tables, csv and Kaleidoscope "
            "results of an analysis, one combined file or one file per recording, "
            "and from Audacity labels with one file per recording; parquet results "
            "cannot be read."
        )

    logger.info("The segments are saved in %s", args.output or args.audio_input)
