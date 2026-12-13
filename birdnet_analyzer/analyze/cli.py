import contextlib
import io
import logging

from birdnet_analyzer import analyze
from birdnet_analyzer.progress import ConsoleProgress
from birdnet_analyzer.utils import runtime_error_handler

logger = logging.getLogger(__name__)


@runtime_error_handler
def main():
    import os
    from multiprocessing import freeze_support

    from birdnet_analyzer import cli, params

    freeze_support()

    parser = cli.analyzer_parser()
    cli.apply_params_file_defaults(parser, params.load_analysis_params)
    args = parser.parse_args()

    quiet = not logger.isEnabledFor(logging.INFO)

    if not quiet:
        with contextlib.suppress(Exception):
            if os.get_terminal_size().columns >= 64:
                print(cli.ASCII_LOGO, flush=True)

    if (
        "additional_columns" in args
        and args.additional_columns
        and ("csv" not in args.rtype and "parquet" not in args.rtype)
    ):
        logger.warning(
            "The --additional_columns argument is only valid for CSV and parquet "
            "output. It will be ignored."
        )

    if args.use_perch and args.classifier:
        raise ValueError(
            "The --use_perch and --classifier arguments cannot be used together."
        )

    analyze_args = vars(args)
    analyze_args.pop("use_perch")  # handled via model param
    analyze_args.pop("load_params")  # already applied as defaults
    progress = ConsoleProgress("Analyzing")
    writing = ConsoleProgress("Writing results")

    # The inference library prints its summary of the run.
    summary = contextlib.redirect_stdout(io.StringIO()) if quiet else None

    try:
        with summary or contextlib.nullcontext():
            analyze(
                **analyze_args,
                on_update=progress,
                on_write=writing.counted,
                save_params=True,
            )
    except KeyboardInterrupt as ex:
        if os.path.isdir(args.audio_input):
            ex.add_note(
                "Run the same command again to continue the analysis: the files "
                "that are done are kept and skipped."
            )

        raise
    finally:
        progress.close()
        writing.close()
