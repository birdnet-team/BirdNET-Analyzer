import logging
import os

from birdnet_analyzer.utils import runtime_error_handler

logger = logging.getLogger(__name__)

_DETECTION_OPTIONS = (
    "results",
    "max_segments",
    "percent",
    "slist",
    "species_min_conf",
    "min_conf",
    "max_conf",
    "seg_length",
    "collection_mode",
    "n_bins",
)
_ANNOTATION_OPTIONS = ("columns_annotations", "non_event_segments")


def _changed(parser, args, names) -> list[str]:
    return [
        f"--{name}" for name in names if getattr(args, name) != parser.get_default(name)
    ]


def _training_segments(parser, args):
    from birdnet_analyzer.segments import training_segments

    detection_options = _changed(parser, args, _DETECTION_OPTIONS)

    if detection_options:
        parser.error(
            f"{', '.join(detection_options)} can't be used with --annotations, which "
            "cuts the annotated stretches of the recordings into segments as long as "
            "a training sample instead of extracting detections."
        )

    if not args.output:
        parser.error("--annotations needs --output, a folder without training data.")

    for path in (args.audio_input, args.annotations):
        os.stat(path)

    if not training_segments(
        args.audio_input,
        args.annotations,
        args.output,
        columns=args.columns_annotations,
        audio_speed=args.audio_speed,
        non_event_segments=args.non_event_segments,
        threads=args.threads,
    ):
        raise ValueError(
            "No training data was extracted: the annotation tables hold no annotations "
            "of a recording in the audio folder. The warnings above name what was not "
            "used."
        )

    logger.info(
        "The training data is saved in %s. Train with --audio_speed %g.",
        args.output,
        args.audio_speed,
    )


@runtime_error_handler
def main():
    from birdnet_analyzer import cli, segments

    parser = cli.segments_parser()
    args = parser.parse_args()

    if args.annotations is not None:
        _training_segments(parser, args)
        return

    annotation_options = _changed(parser, args, _ANNOTATION_OPTIONS)

    if annotation_options:
        parser.error(
            f"{', '.join(annotation_options)} can only be used with --annotations."
        )

    del args.annotations, args.columns_annotations, args.non_event_segments

    if args.collection_mode == "balanced":
        if args.percent is not None:
            parser.error("--percent can't be used with --collection_mode balanced.")

        if args.max_segments < args.n_bins:
            parser.error(
                f"--max_segments {args.max_segments} is below --n_bins {args.n_bins}: "
                "the balanced collection mode divides the maximum among the bins, "
                "rounded down, so every bin would stay empty."
            )

    for path in (args.audio_input, args.results):
        if path:
            os.stat(path)

    if not segments(**vars(args)):
        detections = (
            "detections of the species in --slist" if args.slist else "detections"
        )
        minimum = (
            "--min_conf (or a species' own in --species_min_conf)"
            if args.species_min_conf
            else "--min_conf"
        )
        raise ValueError(
            "No segments were extracted: no recording in the audio folder has a "
            f"result file with {detections} between {minimum} and --max_conf. "
            "Segments are read from the Raven selection tables, csv and Kaleidoscope "
            "results of an analysis, one combined file or one file per recording, "
            "and from Audacity labels with one file per recording; parquet results "
            "cannot be read."
        )

    logger.info("The segments are saved in %s", args.output or args.audio_input)
