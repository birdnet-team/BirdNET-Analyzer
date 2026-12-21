# ruff: noqa: E501
import argparse
import logging
import math
import os
from typing import cast, get_args

from birdnet.globals import (
    ACOUSTIC_MODEL_VERSIONS,
    MODEL_LANGUAGE_EN_US,
)

from birdnet_analyzer.config import (
    ALL_MODEL_LANGUAGES,
    AUTOTUNE_METRICS,
    CROP_MODES,
    DEFAULT_ACOUSTIC_MODEL_VERSION,
    GEO_MODEL_LANGUAGES,
    RESULT_TYPES,
    SAMPLE_CROP_MODES,
    SCORE_FUNCTIONS,
    TRAIN_EPOCHS,
    TRAINED_MODEL_OUTPUT_FORMATS,
    TRAINED_MODEL_SAVE_MODES,
    UPSAMPLING_MODES,
)
from birdnet_analyzer.logs import setup_logging

ASCII_LOGO = r"""                        
                          .                                     
                       .-=-                                     
                    .:=++++.                                    
                 ..-======#=:.                                  
                .-%%%#*+=-#+++:..                               
              .-+***======++++++=..                             
                  .=====+==++++++++-.                           
                  .=+++====++++++++++=:.                        
                  .++++++++=======----===:                      
                   =+++++++====-----+++++++-.                   
                   .=++++==========-=++=====+=:.                
                     -++======---:::::-=++++***+:.              
                     ..---::::::::::::::::-=*****+-.            
                       ..--------::::::::::::--+##-.:.          
  ++++=::::::...         ..-------------::::::-::.::.           
           ..::-------:::.-=.:::::+-....   ....:--:..           
                    ..::-======--+::......      .:---:.         
                              ..:--==+++++==-..    .-+==-       
                                   ......::----:      **=--     
                                            ..-=-:.     *+=:=   
                                              ..-====  +++ =+** 
                                                 ========+      
                                                 **=====        
                                               ***+==           
                                              ****+             
"""  # noqa: W291


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    def _get_help_string(self, action):
        if action.default is None:
            return action.help

        return super()._get_help_string(action)


def _number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan

    if math.isnan(value):
        raise argparse.ArgumentTypeError(f"'{text}' is not a number")

    return value


def _whole_number(text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a whole number") from None


def columns_arg(value: str) -> dict[str, str | None]:
    """argparse type for an option naming the columns of tables: a JSON object."""
    import json

    try:
        columns = json.loads(value)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"not valid JSON: {e}") from e

    if not isinstance(columns, dict) or not all(
        column is None or isinstance(column, str) for column in columns.values()
    ):
        raise argparse.ArgumentTypeError(
            'must be a JSON object of column names, such as {"Class": "Species"}'
        )

    return columns


class _Bounded(argparse.Action):
    """Stores the nearest value within [low, high] and warns when it differs."""

    def __init__(self, option_strings, dest, low=None, high=None, **kwargs):
        super().__init__(option_strings, dest, **kwargs)
        self.low = low
        self.high = high

    def __call__(self, parser, namespace, values, option_string=None):
        used, limit = values, None

        if self.low is not None and values < self.low:
            used, limit = self.low, "below the minimum"
        elif self.high is not None and values > self.high:
            used, limit = self.high, "above the maximum"

        if limit:
            logging.getLogger(__name__).warning(
                f"{option_string} {values:g} is {limit} of {used:g}, so {used:g} is used."
            )

        setattr(namespace, self.dest, used)


def apply_params_file_defaults(parser, loader, argv=None):
    """Makes the values of a ``--load_params`` file the defaults of a parser.

    Reads the file before the actual parsing, so arguments given on the command line
    override the values from the file, which in turn override the built-in defaults.
    Values the parser has no argument for are ignored.

    Args:
        parser: The fully built argument parser.
        loader: Reads the parameters file into keyword arguments, e.g.
            :func:`birdnet_analyzer.params.load_analysis_params`.
        argv: The command line to read the file path from. Defaults to ``sys.argv``.

    Returns:
        The values read from the file, or an empty dict without one.
    """
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--load_params")
    known, _ = pre_parser.parse_known_args(argv)

    if not known.load_params:
        return {}

    try:
        values = loader(known.load_params)
    except ValueError as e:
        parser.error(str(e))

    # The model has no argument of its own: the model options set it.
    dests = {action.dest for action in parser._actions} | set(parser._defaults)
    parser.set_defaults(**{key: value for key, value in values.items() if key in dests})

    return values


def load_params_args(run: str, files_hint: str):
    """
    Creates an argument parser for reading the settings of a previous run.

    Args:
        run: What the parameters file belongs to, e.g. "analysis".
        files_hint: The file names to point the user to.

    Returns:
        argparse.ArgumentParser: The argument parser with the `--load_params`
        argument.
    """
    p = argparse.ArgumentParser(add_help=False)

    p.add_argument(
        "--load_params",
        metavar="PARAMS_FILE",
        help=f"Read default settings from the parameters file of a previous {run} "
        f"({files_hint}). Arguments given on the command line take precedence. "
        "Parameters files of earlier BirdNET-Analyzer versions are understood too.",
    )

    return p


def store_model_action(model_name: str):
    class StoreModelAction(argparse.Action):
        def __init__(
            self,
            option_strings,
            dest,
            default=False,
            required=False,
            help=None,  # noqa: A002
        ):
            super().__init__(
                option_strings=option_strings,
                dest=dest,
                nargs=0,
                const=True,
                default=default,
                required=required,
                help=help,
            )

        def __call__(self, parser, namespace, values, option_string=None):
            setattr(namespace, self.dest, True)
            namespace.model = model_name

    return StoreModelAction


def set_model_action(model_name: str):
    class SetModelAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            setattr(namespace, self.dest, values)

            namespace.model = model_name

    return SetModelAction


def birdnet_arg():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument(
        "--birdnet",
        default=DEFAULT_ACOUSTIC_MODEL_VERSION,
        const=DEFAULT_ACOUSTIC_MODEL_VERSION,
        nargs="?",
        choices=get_args(ACOUSTIC_MODEL_VERSIONS),
        action=set_model_action("birdnet"),
        help="Use the BirdNET model. Specify the version to use.",
    )

    return p


class _VerbosityAction(argparse.Action):
    """Reconfigures the console log level as soon as the flag is parsed.

    Stores nothing in the namespace, so the flag never reaches the keyword arguments
    the entry points pass into the feature functions.
    """

    def __init__(self, option_strings, dest, level=logging.INFO, **kwargs):
        super().__init__(
            option_strings, dest, nargs=0, default=argparse.SUPPRESS, **kwargs
        )
        self._level = level

    def __call__(self, parser, namespace, values, option_string=None):
        setup_logging(self._level)


def verbosity_args():
    """
    Creates an argument parser for the console verbosity.

    -q is not available as a short form of --quiet, because search uses it for the
    query file.

    Returns:
        argparse.ArgumentParser: The argument parser with the verbosity arguments.
    """
    p = argparse.ArgumentParser(add_help=False)
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "-v",
        "--verbose",
        action=_VerbosityAction,
        level=logging.DEBUG,
        help="Also show debug messages and stacktraces on the console.",
    )
    g.add_argument(
        "--quiet",
        action=_VerbosityAction,
        level=logging.WARNING,
        help="Only show warnings and errors on the console.",
    )

    return p


def io_args():
    """Argument parser for input and output paths."""
    p = argparse.ArgumentParser(add_help=False)

    p.add_argument(
        "audio_input",
        metavar="INPUT",
        help="Path to input file or folder.",
    )
    p.add_argument(
        "-o", "--output", help="Path to output folder. Defaults to the input path."
    )

    return p


def bandpass_args():
    """Argument parser for bandpass filter frequencies (--fmin, --fmax)."""
    p = argparse.ArgumentParser(add_help=False)

    p.add_argument(
        "--fmin",
        type=_whole_number,
        action=_Bounded,
        low=0,
        high=15000,
        default=0,
        help="Minimum frequency for bandpass filter in Hz.",
    )
    p.add_argument(
        "--fmax",
        type=_whole_number,
        action=_Bounded,
        low=0,
        high=15000,
        default=15000,
        help="Maximum frequency for bandpass filter in Hz.",
    )

    return p


def species_list_args(add_species_list_hint=False):
    """Argument parser for the species-list filter arguments."""
    p = argparse.ArgumentParser(add_help=False)

    slist_hint = (
        " Cannot be used together with --slist, use either the species list or the location coordinates."
        if add_species_list_hint
        else ""
    )

    p.add_argument(
        "--lat",
        type=_number,
        help="Recording location latitude in decimal degrees." + slist_hint,
    )
    p.add_argument(
        "--lon",
        type=_number,
        help="Recording location longitude in decimal degrees." + slist_hint,
    )
    p.add_argument(
        "--week",
        type=_whole_number,
        help="Week of the year when the recording was made. Values in [1, 48] (4 weeks per month). Only effective when --lat and --lon are provided. Leave blank for year-round species list.",
    )
    p.add_argument(
        "--sf_thresh",
        type=_number,
        action=_Bounded,
        low=0.0001,
        high=0.99,
        default=0.03,
        help="Minimum species occurrence frequency threshold for location filter. Values in [0.0001, 0.99].",
    )

    return p


def species_args():
    """Argument parser for species arguments, including the species-list arguments."""
    p = species_list_args(add_species_list_hint=True)

    p.add_argument(
        "--slist",
        help='Path to species list file or folder. If folder is provided, species list needs to be named "species_list.txt". Cannot be used together with --lat and --lon, use either the species list or the location coordinates.',
    )

    return p


def sigmoid_args():
    """Argument parser for the sigmoid detection sensitivity."""
    p = argparse.ArgumentParser(add_help=False)

    p.add_argument(
        "--sensitivity",
        type=_number,
        action=_Bounded,
        low=0.5,
        high=1.5,
        default=1.0,
        help="Detection sensitivity; Higher values result in higher sensitivity. Values in [0.5, 1.5]. Values other than 1.0 will shift the sigmoid function on the x-axis. Use complementary to the cut-off threshold. Applies to every BirdNET model and custom classifier; ignored for Perch.",
    )

    return p


def overlap_args(
    help_string="Overlap of prediction segments. Values in [0.0, 2.9].", maximum=2.9
):
    """Argument parser for the overlap of prediction segments."""
    p = argparse.ArgumentParser(add_help=False)

    p.add_argument(
        "--overlap",
        type=_number,
        action=_Bounded,
        low=0.0,
        high=maximum,
        default=0.0,
        help=help_string,
    )

    return p


def audio_speed_args():
    """Argument parser for the audio speed factor (--audio_speed)."""
    p = argparse.ArgumentParser(add_help=False)

    p.add_argument(
        "--audio_speed",
        type=_number,
        action=_Bounded,
        low=0.01,
        default=1.0,
        help="Speed factor for audio playback. Values < 1.0 will slow down the audio, values > 1.0 will speed it up. At a 10x decrease (audio speed 0.1), a 384 kHz recording becomes a 38.4 kHz recording.",
    )

    return p


def threads_args():
    """Argument parser for --threads (default: half the CPU cores, capped at 8)."""
    import multiprocessing

    p = argparse.ArgumentParser(add_help=False)

    p.add_argument(
        "-t",
        "--threads",
        type=_whole_number,
        action=_Bounded,
        low=1,
        default=min(8, max(1, multiprocessing.cpu_count() // 2)),
        help="Number of CPU threads.",
    )

    return p


def min_conf_args():
    """Argument parser for the minimum confidence threshold (--min_conf)."""
    p = argparse.ArgumentParser(add_help=False)

    p.add_argument(
        "--min_conf",
        default=0.25,
        type=_number,
        action=_Bounded,
        low=0.00001,
        high=0.99,
        help="Minimum confidence threshold. Values in [0.00001, 0.99]. Perch "
        "confidences are softmax probabilities: simultaneous vocalizations "
        "share the probability mass, so dense soundscapes may need a lower "
        "threshold than BirdNET models.",
    )

    return p


def _locale(value: str) -> str:
    """Takes the spellings of v2.4.0: any case, and ``en`` for its English."""
    value = value.lower()

    return MODEL_LANGUAGE_EN_US if value == "en" else value


def locale_args(languages=None):
    """Argument parser for the --locale of translated species common names.

    Args:
        languages: The locale codes to offer. Defaults to the union of every model
            version's languages; the birdnet library validates the concrete
            (model version, locale) pair when the model is loaded. Pass a narrower
            set for commands bound to a single model (e.g. the geo model).
    """
    p = argparse.ArgumentParser(add_help=False)

    locale_choices = list(languages) if languages is not None else ALL_MODEL_LANGUAGES
    p.add_argument(
        "-l",
        "--locale",
        default=cast("str", MODEL_LANGUAGE_EN_US),
        type=_locale,
        choices=locale_choices,
        help="Locale for translated species common names.",
    )

    return p


def bs_args(default=1):
    """Argument parser for the batch size (-b/--batch_size)."""
    p = argparse.ArgumentParser(add_help=False)

    p.add_argument(
        "-b",
        "--batch_size",
        type=_whole_number,
        action=_Bounded,
        low=1,
        default=default,
        help="Number of samples to process at the same time. A custom classifier trained on BirdNET 3.0 always processes 1.",
    )

    return p


def computing_resources_args():
    """Argument parser for worker and producer process counts."""
    p = argparse.ArgumentParser(add_help=False)

    p.add_argument(
        "--n_workers",
        type=_whole_number,
        help=(
            "Number of worker processes for audio processing. On the CPU, the "
            "default is chosen from the available memory, the CPU cores and the "
            "batch size, at most one per core."
        ),
    )
    p.add_argument(
        "--n_producers",
        type=_whole_number,
        default=1,
        help="Number of producer processes for audio processing. Defaults to 1.",
    )

    return p


def _device(value: str) -> str:
    from birdnet_analyzer.model_utils import parse_device

    try:
        return parse_device(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def device_args():
    """Argument parser for the device of an analysis (--device)."""
    p = argparse.ArgumentParser(add_help=False)

    p.add_argument(
        "--device",
        type=_device,
        default="CPU",
        metavar="{CPU,GPU,GPU:<index>}",
        help="Analyze on the CPU or on an NVIDIA graphics card; GPU:<index> picks one "
        "of several cards. Only BirdNET 3.0 analyzes on a GPU, and only with the GPU "
        "build of ONNX Runtime installed in place of the CPU build, as the "
        "documentation page 'Using a GPU' describes. On a GPU, --n_workers defaults "
        "to 1; raise --batch_size to 16 or more. --load_params does not set the "
        "device.",
    )

    return p


def db_args():
    """Argument parser for the database path (-db/--database)."""
    p = argparse.ArgumentParser(add_help=False)

    p.add_argument(
        "-db",
        "--database",
        help="Path to the database folder.",
        required=True,
    )

    return p


def analyzer_parser():
    """Build the argument parser for the analyze CLI."""
    from birdnet_analyzer.analyze import POSSIBLE_ADDITIONAL_COLUMNS

    parents = [
        birdnet_arg(),
        io_args(),
        bandpass_args(),
        species_args(),
        sigmoid_args(),
        overlap_args(
            help_string="Overlap of prediction segments. Values in [0.0, 2.9], or "
            "[0.0, 4.9] with --use_perch.",
            maximum=4.9,
        ),
        audio_speed_args(),
        min_conf_args(),
        locale_args(),
        bs_args(),
        computing_resources_args(),
        device_args(),
        load_params_args("analysis", "birdnet.analyze-params.csv"),
        verbosity_args(),
    ]

    parser = argparse.ArgumentParser(
        formatter_class=_HelpFormatter,
        parents=parents,
    )

    class UniqueListAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            setattr(
                namespace, self.dest, list(dict.fromkeys(v.lower() for v in values))
            )

    parser.add_argument(
        "--rtype",
        default=["table"],
        choices=get_args(RESULT_TYPES),
        nargs="+",
        help="Specifies output format.",
        action=UniqueListAction,
    )
    parser.add_argument(
        "--additional_columns",
        choices=POSSIBLE_ADDITIONAL_COLUMNS,
        nargs="+",
        help="Additional columns to include in the output, only applied to the csv and parquet output formats.",
        action=UniqueListAction,
    )
    parser.add_argument(
        "-c",
        "--classifier",
        action=set_model_action("birdnet"),
        help="Path to custom trained classifier. Its species names come from its labels file, so --locale is ignored. --lat and --lon keep only its species that the geo model predicts there, or, with a warning, all of them if it predicts none.",
    )
    parser.add_argument(
        "--cc_species_list",
        help="Path to custom species list file for the custom classifier. The default search path is <custom_classifier_without_extension>_Labels.txt in the same directory.",
    )
    parser.add_argument(
        "--top_n",
        type=_whole_number,
        action=_Bounded,
        low=1,
        help="Saves at most the top N predictions for each segment. --min_conf still applies.",
    )
    parser.add_argument(
        "--species_min_conf",
        metavar="FILE",
        help="A file with a species and its minimum confidence on each line, separated by a comma, semicolon or tab, e.g. 'Turdus merula,0.7'. For each species it names, as --slist names them, its minimum confidence replaces --min_conf. Every species it names must be in the model. Values in [0, 1).",
    )
    parser.add_argument(
        "--merge_consecutive",
        type=_whole_number,
        default=1,
        help="Maximum number of consecutive detections above the threshold to merge for each detected species. This will result in fewer entries in the result file with segments longer than 3 seconds. Set to 0 or 1 to disable merging. A merged detection has the mean score of the detections it was made of.",
    )
    parser.add_argument(
        "--use_perch",
        action=store_model_action("perch"),
        help="Use the Perch model for detection.",
    )
    parser.add_argument(
        "--split_tables",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Saves separate result tables for each input audio file in the output.",
    )
    parser.add_argument(
        "--strict",
        dest="strict_species_list",
        action="store_true",
        help="Fail if any species in --slist is not in the model. By default such "
        "species are skipped with a warning: labels drift across model versions (a "
        "renamed genus or common name), so the list is matched to the model by "
        "scientific and common name first, and only genuinely unknown species are "
        "dropped.",
    )
    parser.set_defaults(model="birdnet")

    return parser


def embeddings_parser():
    """Build the argument parser for extracting feature embeddings."""

    parents = [
        db_args(),
        bandpass_args(),
        audio_speed_args(),
        overlap_args(),
        bs_args(default=8),
        computing_resources_args(),
        verbosity_args(),
    ]
    parser = argparse.ArgumentParser(
        formatter_class=_HelpFormatter,
        parents=parents,
    )

    parser.add_argument(
        "-i",
        "--input",
        dest="audio_input",
        required=True,
        help="Path to input file or folder.",
    )

    parser.add_argument(
        "--birdnet",
        choices=get_args(ACOUSTIC_MODEL_VERSIONS),
        help="BirdNET version to extract the embeddings with. Defaults to the version of the database if it exists, and to the newest version for a new one.",
    )

    parser.add_argument(
        "--file_output",
        help="Saves all embeddings contained in the database in a csv file.",
    )

    return parser


def search_parser():
    """Build the argument parser for searching BirdNET embeddings."""

    parents = [overlap_args(), db_args(), verbosity_args()]
    parser = argparse.ArgumentParser(formatter_class=_HelpFormatter, parents=parents)

    parser.add_argument(
        "-q", "--queryfile", required=True, help="Path to the query file."
    )
    parser.add_argument(
        "-o", "--output", required=True, help="Path to the output folder."
    )
    parser.add_argument(
        "--n_results",
        default=10,
        type=_whole_number,
        help="Number of results to return.",
    )

    parser.add_argument(
        "--score_function",
        default="cosine",
        choices=get_args(SCORE_FUNCTIONS),
        help="Scoring function to use.",
    )
    parser.add_argument(
        "--crop_mode",
        default="center",
        choices=get_args(CROP_MODES),
        help="Crop mode for the query sample.",
    )

    parser.add_argument(
        "--audio_root",
        required=True,
        help="Folder that the audio paths in the database are relative to: the "
        "parent of the input path the embeddings were extracted from.",
    )

    return parser


def segments_parser():
    """Build the argument parser for extracting segments from audio files."""
    parser = argparse.ArgumentParser(
        formatter_class=_HelpFormatter,
        parents=[
            audio_speed_args(),
            threads_args(),
            min_conf_args(),
            verbosity_args(),
        ],
    )

    parser.add_argument(
        "audio_input", metavar="INPUT", help="Path to folder containing audio files."
    )
    parser.add_argument(
        "-r",
        "--results",
        help="Path to folder containing result files. Defaults to the `input` path.",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output folder path for extracted segments. Defaults to the `input` path.",
    )
    parser.add_argument(
        "--annotations",
        metavar="PATH",
        help="Extract training data for a custom classifier from annotations instead of segments of detections: an annotation table, or a folder searched for them (.txt, .csv), such as Raven selection tables with a class column. The annotated stretches of the recordings are cut into segments as long as a training sample, 3 seconds at --audio_speed 1, and each is saved in the folder of the classes annotated in it. Needs --output, a folder without training data.",
    )
    parser.add_argument(
        "--columns_annotations",
        type=columns_arg,
        help='With --annotations: a JSON object naming the annotation tables\' column for "Start Time", "End Time", "Class" and "Recording"; the fields it leaves out are detected from the tables\' headers.',
    )
    parser.add_argument(
        "--non_event_segments",
        type=_whole_number,
        action=_Bounded,
        low=0,
        default=0,
        help="With --annotations: the most segments without annotations to save in the folder 'Noise' as non-event data, picked at random. Only right if every call in the recordings is annotated.",
    )
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument(
        "--max_segments",
        type=_whole_number,
        action=_Bounded,
        low=1,
        default=100,
        help="Maximum number of segments extracted per species.",
    )
    limit.add_argument(
        "--percent",
        type=_number,
        action=_Bounded,
        low=1.0,
        high=100.0,
        help="Percentage of each species' detections to extract instead of --max_segments, rounded up so every species keeps at least one. Not available in the balanced collection mode. Values in [1, 100].",
    )
    parser.add_argument(
        "--slist",
        help='Extract segments only of the species in this species list: a file with one species per line, or a folder holding "species_list.txt". A species is named by its "Scientific name_Common name" label as in the species lists of the analysis, by its scientific name or by its common name.',
    )
    parser.add_argument(
        "--species_min_conf",
        metavar="FILE",
        help="A file with a species and its minimum confidence on each line, separated by a comma, semicolon or tab, e.g. 'Turdus merula,0.7'. For each species it names, as --slist names them, its minimum confidence replaces --min_conf. Values in [0, 1), below --max_conf.",
    )
    parser.add_argument(
        "--seg_length",
        type=_number,
        action=_Bounded,
        low=1.0,
        default=3.0,
        help="Minimum length of extracted segments in seconds. If a segment is shorter than this value, it will be padded with audio from the source file.",
    )
    parser.add_argument(
        "--max_conf",
        default=1.0,
        type=_number,
        action=_Bounded,
        low=0.00001,
        high=1.0,
        help="Maximum confidence threshold. Values in [0.00001, 1.0].",
    )
    parser.add_argument(
        "--collection_mode",
        default="random",
        choices=["random", "confidence", "balanced"],
        help="Collection mode for selecting the segments. Can be 'random', 'confidence' or 'balanced'.",
    )
    parser.add_argument(
        "--n_bins",
        type=_whole_number,
        action=_Bounded,
        low=2,
        default=10,
        help="Number of confidence bins of the balanced collection mode. Each bin gets at most --max_segments divided by this number, rounded down, so --max_segments has to be at least this number.",
    )

    return parser


def species_parser():
    """Build the argument parser for retrieving a species list."""
    parser = argparse.ArgumentParser(
        formatter_class=_HelpFormatter,
        parents=[
            species_list_args(),
            # The geo model's languages, which the default acoustic model shares.
            locale_args(languages=GEO_MODEL_LANGUAGES),
            verbosity_args(),
        ],
    )

    parser.add_argument(
        "output",
        metavar="OUTPUT",
        help="Path to output file or folder. If this is a folder, file will be named 'species_list.txt'.",
    )

    return parser


def train_parser():
    """Build the argument parser for training a custom classifier."""
    parser = argparse.ArgumentParser(
        formatter_class=_HelpFormatter,
        parents=[
            bandpass_args(),
            audio_speed_args(),
            threads_args(),
            bs_args(32),
            overlap_args(
                help_string="Overlap of training data segments in seconds if crop_mode is 'segments'. Values in [0.0, 2.9]."
            ),
            load_params_args("training run", "*.birdnet.train-params.csv"),
            verbosity_args(),
        ],
    )
    # Relative to the working directory: writing into the installed package
    # directory fails on read-only installs and loses the classifier on upgrade.
    c = os.path.join("checkpoints", "custom", "Custom_Classifier")

    parser.add_argument(
        "audio_input",
        metavar="INPUT",
        help="Path to training data folder. Subfolder names are used as labels. Can also be path to cache file",
    )
    parser.add_argument(
        "--test_data",
        help="Path to test data folder. It is only used to evaluate the trained classifier; tuning and early stopping use the validation split of the training data.",
    )
    parser.add_argument(
        "--crop_mode",
        default="center",
        choices=get_args(SAMPLE_CROP_MODES),
        help="Crop mode for training data.",
    )
    parser.add_argument(
        "--birdnet",
        default=DEFAULT_ACOUSTIC_MODEL_VERSION,
        choices=get_args(ACOUSTIC_MODEL_VERSIONS),
        help="BirdNET version to train on. Its embeddings are the classifier's input, so the classifier only works with this version. A cache file keeps the version it was created with.",
    )
    parser.add_argument(
        "--device",
        type=_device,
        default="CPU",
        metavar="{CPU,GPU,GPU:<index>}",
        help="Embed the training and test data on the CPU or on an NVIDIA graphics card; GPU:<index> picks one of several cards. Only BirdNET 3.0 embeds on a GPU, and only with the GPU build of ONNX Runtime installed in place of the CPU build, as the documentation page 'Using a GPU' describes. The classifier itself is always trained on the CPU, and a cache file is already embedded.",
    )
    parser.add_argument(
        "-o", "--output", default=c, help="Path to trained classifier model output."
    )
    parser.add_argument(
        "--epochs",
        type=_whole_number,
        default=TRAIN_EPOCHS,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--val_split",
        type=_number,
        default=0.2,
        help="The share of each class's training files that is not used for training, but for validation scores and early stopping during training. All segments of a file stay on the same side. Must be above 0.",
    )
    parser.add_argument(
        "--learning_rate",
        type=_number,
        help="Learning rate. If not set, the one measured for the base model: 0.1 for BirdNET 3.0, 0.01 for BirdNET 2.4. One read with --load_params applies only to the base model it was recorded for.",
    )
    parser.add_argument(
        "--focal-loss",
        dest="use_focal_loss",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use focal loss for training (helps with imbalanced classes and hard examples).",
    )
    parser.add_argument(
        "--focal-loss-gamma",
        default=2.0,
        type=_number,
        help="Focal loss gamma parameter (focusing parameter). Higher values give more weight to hard examples.",
    )
    parser.add_argument(
        "--focal-loss-alpha",
        default=0.25,
        type=_number,
        help="Focal loss alpha parameter (balancing parameter). Controls weight between positive and negative examples.",
    )
    parser.add_argument(
        "--hidden_units",
        type=_whole_number,
        default=0,
        help="Number of hidden units. If set to >0, a two-layer classifier is used.",
    )
    parser.add_argument(
        "--dropout",
        type=_number,
        action=_Bounded,
        low=0.0,
        high=0.9,
        default=0.0,
        help="Dropout rate. Higher values result in more regularization. Values in [0.0, 0.9].",
    )
    parser.add_argument(
        "--label_smoothing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to use label smoothing for training.",
    )
    parser.add_argument(
        "--mixup",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to use mixup for training.",
    )
    parser.add_argument(
        "--upsampling_ratio",
        type=_number,
        action=_Bounded,
        low=0.0,
        high=1.0,
        default=0.0,
        help="Balance train data and upsample minority classes. Values between 0 and 1.",
    )
    parser.add_argument(
        "--upsampling_mode",
        default="repeat",
        choices=get_args(UPSAMPLING_MODES),
        help="Upsampling mode.",
    )
    parser.add_argument(
        "--model_formats",
        nargs="+",
        default=["tflite"],
        choices=get_args(TRAINED_MODEL_OUTPUT_FORMATS),
        help="Model output format(s).",
    )
    parser.add_argument(
        "--model_save_mode",
        default="replace",
        choices=get_args(TRAINED_MODEL_SAVE_MODES),
        help="Model save mode. 'replace' will overwrite the original classification layer and 'append' will combine the original classification layer with the new one.",
    )
    parser.add_argument(
        "--save_cache_to",
        help="Path to save the extracted training data to, as a cache file that later runs can use as INPUT. No cache is written unless this is set.",
    )
    parser.add_argument(
        "--autotune",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to use automatic hyperparameter tuning (this will execute multiple training runs to search for optimal hyperparameters).",
    )
    parser.add_argument(
        "--autotune_trials",
        type=_whole_number,
        default=50,
        help="Number of training runs for hyperparameter tuning.",
    )
    parser.add_argument(
        "--autotune_n_splits",
        type=_whole_number,
        default=1,
        help="Number of folds for cross-validation during hyperparameter tuning. If set to >1, the training data will be split into k folds and each training run will be executed k times with a different fold as validation data and the rest as training data. A fold takes whole files. This multiplies the tuning time and is mainly worth it for small datasets of a few hundred files.",
    )
    parser.add_argument(
        "--autotune_n_repeats",
        type=_whole_number,
        default=1,
        help="Number of repetitions for each training run during hyperparameter tuning. If set to >1, each training run will be executed multiple times and the average validation score across all repetitions will be used as the score for the training run. This can help to get more robust estimates of the validation scores for each training run, but it will also increase the runtime of the hyperparameter tuning process. Only used when --autotune_n_splits is greater than 1.",
    )
    parser.add_argument(
        "--autotune_metric",
        default="val_AUPRC",
        choices=get_args(AUTOTUNE_METRICS),
        help="Validation metric to optimize during hyperparameter tuning. Training also stops early on it and keeps the weights of its best epoch.",
    )

    return parser
