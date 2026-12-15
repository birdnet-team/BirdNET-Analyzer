<div align="center">
  <h1>BirdNET-Analyzer</h1>
    <a href="https://birdnet-team.github.io/BirdNET-Analyzer/">
        <img src="https://github.com/birdnet-team/BirdNET-Analyzer/blob/main/docs/_static/logo_birdnet_big.png?raw=true" width="300" alt="BirdNET-Logo" />
    </a>
</div>
<br>
<div align="center">

![License](https://img.shields.io/github/license/birdnet-team/BirdNET-Analyzer)
![OS](https://badgen.net/badge/OS/Linux%2C%20Windows%2C%20macOS/blue)
[![Python 3.11 | 3.12 | 3.13 | 3.14](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/downloads/)
![Species](https://badgen.net/badge/Species/11709/blue)
![Downloads](https://www-user.tu-chemnitz.de/~johau/birdnet_total_downloads_badge.php)

[![Docker](https://github.com/birdnet-team/BirdNET-Analyzer/actions/workflows/docker-build.yml/badge.svg)](https://github.com/birdnet-team/BirdNET-Analyzer/actions/workflows/docker-build.yml)
[![Reddit](https://img.shields.io/badge/Reddit-FF4500?style=flat&logo=reddit&logoColor=white)](https://www.reddit.com/r/BirdNET_Analyzer/)
![GitHub stars](https://img.shields.io/github/stars/birdnet-team/BirdNET-Analyzer)

[![GitHub release](https://img.shields.io/github/v/release/birdnet-team/BirdNET-Analyzer)](https://github.com/birdnet-team/BirdNET-Analyzer/releases/latest)
[![PyPI - Version](https://img.shields.io/pypi/v/birdnet_analyzer?logo=pypi)](https://pypi.org/project/birdnet-analyzer/)

[![Sponsor](https://img.shields.io/badge/Support%20our%20work-8A2BE2?logo=data:image/svg+xml;base64,PHN2ZyBoZWlnaHQ9IjE2IiB2aWV3Qm94PSIwIDAgMTYgMTYiIHZlcnNpb249IjEuMSIgd2lkdGg9IjE2IiBkYXRhLXZpZXctY29tcG9uZW50PSJ0cnVlIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciPg0KICAgIDxwYXRoIGQ9Im04IDE0LjI1LjM0NS42NjZhLjc1Ljc1IDAgMCAxLS42OSAwbC0uMDA4LS4wMDQtLjAxOC0uMDFhNy4xNTIgNy4xNTIgMCAwIDEtLjMxLS4xNyAyMi4wNTUgMjIuMDU1IDAgMCAxLTMuNDM0LTIuNDE0QzIuMDQ1IDEwLjczMSAwIDguMzUgMCA1LjUgMCAyLjgzNiAyLjA4NiAxIDQuMjUgMSA1Ljc5NyAxIDcuMTUzIDEuODAyIDggMy4wMiA4Ljg0NyAxLjgwMiAxMC4yMDMgMSAxMS43NSAxIDEzLjkxNCAxIDE2IDIuODM2IDE2IDUuNWMwIDIuODUtMi4wNDUgNS4yMzEtMy44ODUgNi44MThhMjIuMDY2IDIyLjA2NiAwIDAgMS0zLjc0NCAyLjU4NGwtLjAxOC4wMS0uMDA2LjAwM2gtLjAwMlpNNC4yNSAyLjVjLTEuMzM2IDAtMi43NSAxLjE2NC0yLjc1IDMgMCAyLjE1IDEuNTggNC4xNDQgMy4zNjUgNS42ODJBMjAuNTggMjAuNTggMCAwIDAgOCAxMy4zOTNhMjAuNTggMjAuNTggMCAwIDAgMy4xMzUtMi4yMTFDMTIuOTIgOS42NDQgMTQuNSA3LjY1IDE0LjUgNS41YzAtMS44MzYtMS40MTQtMy0yLjc1LTMtMS4zNzMgMC0yLjYwOS45ODYtMy4wMjkgMi40NTZhLjc0OS43NDkgMCAwIDEtMS40NDIgMEM2Ljg1OSAzLjQ4NiA1LjYyMyAyLjUgNC4yNSAyLjVaIj48L3BhdGg+DQo8L3N2Zz4=)](https://give.birds.cornell.edu/page/132162/donate/1)

</div>

BirdNET-Analyzer finds birds and other animals in sound recordings.
It runs the [BirdNET](https://birdnet.cornell.edu) models on your own computer, as an application for Windows, macOS and Linux or from the command line.
It is made for people who work with large collections of recordings, with or without programming experience.

<div align="center">
    <a href="https://birdnet-team.github.io/BirdNET-Analyzer/">
        <img src="https://github.com/birdnet-team/BirdNET-Analyzer/blob/main/docs/_static/gui-hero.png?raw=true" width="720" alt="The Single analysis tab after the analysis of a recording: the audio player and the table of detections with species and confidence scores" />
    </a>
</div>

## What you can do with it

- **Analyze** single recordings or whole folders of wav, flac, mp3, ogg and aiff files. A long analysis can be paused and continued, and the results are written as Raven selection tables, Audacity labels, Kaleidoscope tables, CSV or Parquet files.
- **Limit the species** to the ones you expect, from your own list or from a location and week of the year.
- **Check the detections**: cut out the detected segments, listen to them, mark them right or wrong and choose a confidence threshold for each species.
- **Train a custom classifier** for species or sounds BirdNET does not know, from your own labeled recordings.
- **Evaluate** how well a model works on your recordings by comparing its detections with your annotations.
- **Search** large collections for sounds similar to an example.

The analysis runs on your computer, and recordings and results stay there.

## Models

| Model | Classes | |
| --- | --- | --- |
| BirdNET 3.0 | 11,725 | The default. 9,788 bird species, about 1,900 other animals (insects, amphibians, mammals, fish and reptiles) and 16 other sounds such as engines and sirens. |
| BirdNET 2.4 | 6,522 | The model of BirdNET-Analyzer 1.x and 2.x, to continue a project that was started with it. |
| Perch v2 | 14,795 | A bioacoustics model by Google, with 5-second segments and scientific names only. |

On the WABAD benchmark, expert-annotated soundscape recordings from 66 sites, BirdNET 3.0 reaches about twice the average precision of BirdNET 2.4 (0.552 and 0.272).
[What's new in 3.0](https://birdnet-team.github.io/BirdNET-Analyzer/stable/whats-new.html) has the comparison, and the [models page](https://birdnet-team.github.io/BirdNET-Analyzer/stable/models.html) describes each model.

The model files are on Zenodo: [BirdNET 3.0](https://zenodo.org/records/24362980) and [BirdNET 2.4](https://zenodo.org/records/15050749).

## Download

Installers and packages are attached to each release on the [releases page](https://github.com/birdnet-team/BirdNET-Analyzer/releases/latest):

| System | File | Needs |
| --- | --- | --- |
| Windows | `BirdNET-Analyzer-<version>-win_amd64.exe` | Windows 10 or 11, 64-bit |
| macOS | `BirdNET-Analyzer-<version>-mac_arm64.dmg` | a Mac with Apple silicon (M1 or newer) and macOS 15 or later |
| Linux | `BirdNET-Analyzer-<version>-linux_x86_64.AppImage` or `birdnet-analyzer_<version>_amd64.deb` | x86_64 with glibc 2.35 or newer, such as Ubuntu 22.04, Debian 12 or Fedora 36 |

They contain BirdNET 3.0, so the first analysis needs no internet connection. The Mac app also contains BirdNET 2.4. Every other model is downloaded the first time it is used.

On Windows, once the package is listed in the Windows Package Manager, you can also install it with:

```powershell
winget install BirdNETTeam.BirdNETAnalyzer
```

The [installation documentation](https://birdnet-team.github.io/BirdNET-Analyzer/stable/installation.html) describes each system.

If you used version 2.4 or earlier: version 3.0 analyzes with the BirdNET 3.0 model unless you select BirdNET 2.4, and the results of the two models should not be mixed. [Upgrading from 2.4](https://birdnet-team.github.io/BirdNET-Analyzer/stable/upgrading.html) explains what else changes for your results and files.

## Python package and command line

Install the package from PyPI (Python 3.11 to 3.14):

```bash
pip install birdnet_analyzer
```

The package cannot be installed on a Mac with an Intel processor, because TensorFlow publishes no builds for it. Use the Docker image there.

This provides the command line tools `birdnet-analyze`, `birdnet-segments`, `birdnet-species`, `birdnet-train` and `birdnet-evaluate`.
Additional feature sets are available as extras:

| Extra | Adds |
| --- | --- |
| `embeddings` | embedding extraction and similarity search (`birdnet-embeddings`, `birdnet-search`) |
| `train` | hyperparameter autotuning when training custom classifiers |
| `gui` | the graphical user interface (`birdnet-gui`), including `embeddings` and `train` |
| `all` | everything above (currently the same set as `gui`) |

```bash
pip install "birdnet_analyzer[all]"
```

Analyze a folder of recordings. The first analysis downloads the BirdNET 3.0 model, about 350 MB:

```bash
birdnet-analyze /path/to/recordings -o /path/to/results
```

Keep only the species expected at a location in one week, with a confidence of 0.5 or more. Weeks are counted four to a month, from 1 to 48, so week 4 is the last week of January:

```bash
birdnet-analyze /path/to/recordings -o /path/to/results --lat 42.5 --lon -76.45 --week 4 --min_conf 0.5
```

With version 3.0.0, a location needs the `birdnet` library below 1.7: `pip install "birdnet<1.7"`.

The same analysis from Python. It starts worker processes, which is why the call belongs under the `__main__` guard:

```python
from birdnet_analyzer import analyze

if __name__ == "__main__":
    analyze("/path/to/recordings", "/path/to/results", min_conf=0.5)
```

`--help` lists the options of each command, and the [command line documentation](https://birdnet-team.github.io/BirdNET-Analyzer/stable/usage/cli.html) describes them.

### Docker

An image with the command line tools of the base package and BirdNET 3.0 is published for each release, for `linux/amd64` and `linux/arm64`:

```bash
docker run --rm -v "$PWD:/audio" ghcr.io/birdnet-team/birdnet-analyzer -m birdnet_analyzer.analyze /audio -o /audio/output
```

See the [Docker documentation](https://birdnet-team.github.io/BirdNET-Analyzer/stable/usage/docker.html).

## Documentation

The [documentation](https://birdnet-team.github.io/BirdNET-Analyzer/) covers the application, the command line and the work after an analysis:

- [Installation](https://birdnet-team.github.io/BirdNET-Analyzer/stable/installation.html), also for computers without internet access
- [Using the GUI](https://birdnet-team.github.io/BirdNET-Analyzer/stable/usage/gui.html)
- Guides for [species lists](https://birdnet-team.github.io/BirdNET-Analyzer/stable/best-practices/species-lists.html), [segment review](https://birdnet-team.github.io/BirdNET-Analyzer/stable/best-practices/segment-review.html), [training custom classifiers](https://birdnet-team.github.io/BirdNET-Analyzer/stable/best-practices/training.html), [evaluation](https://birdnet-team.github.io/BirdNET-Analyzer/stable/best-practices/evaluation-tool.html) and [embeddings and search](https://birdnet-team.github.io/BirdNET-Analyzer/stable/best-practices/embeddings.html)
- [FAQ](https://birdnet-team.github.io/BirdNET-Analyzer/stable/faq.html)

## Other BirdNET tools

BirdNET-Analyzer is the program for analyzing recordings on a computer. To identify a bird with your phone, see the BirdNET app at https://birdnet.cornell.edu. For other uses:

| Project | |
| --- | --- |
| [birdnet](https://github.com/birdnet-team/birdnet) | The Python library BirdNET-Analyzer runs its analyses with, to use the models in your own code (`pip install birdnet`). |
| [birdnetR](https://birdnet-team.github.io/birdnetR/) | BirdNET in R. |
| [birdnet-V3.0-dev](https://github.com/birdnet-team/birdnet-V3.0-dev) | The BirdNET 3.0 model: architecture, training, code examples and benchmarks. |
| [BirdNET-Tiny Forge](https://github.com/birdnet-team/BirdNET-Tiny-Forge) | Training and deployment of small models for microcontrollers. |
| [Showroom](https://birdnet-team.github.io/BirdNET-Analyzer/stable/showroom.html) | Community projects and devices that use the BirdNET models, such as BirdNET-Pi, BirdNET-Go and BirdWeather. They are separate projects with their own releases. |

## Citation

Feel free to use BirdNET for your acoustic analyses and research.
If you do, please cite as:

```bibtex
@article{kahl2021birdnet,
  title={BirdNET: A deep learning solution for avian diversity monitoring},
  author={Kahl, Stefan and Wood, Connor M and Eibl, Maximilian and Klinck, Holger},
  journal={Ecological Informatics},
  volume={61},
  pages={101236},
  year={2021},
  publisher={Elsevier}
}
```

Please also state the version of BirdNET-Analyzer and the model you used, which are two different numbers, for example "BirdNET-Analyzer 3.0.0 with the BirdNET 3.0 model".

## About

Developed by the [K. Lisa Yang Center for Conservation Bioacoustics](https://www.birds.cornell.edu/ccb/) at the [Cornell Lab of Ornithology](https://www.birds.cornell.edu/home) in collaboration with [Chemnitz University of Technology](https://www.tu-chemnitz.de/index.html.en).

Go to https://birdnet.cornell.edu to learn more about the project.

Want to use BirdNET to analyze a large dataset? Don't hesitate to contact us: ccb-birdnet@cornell.edu

Questions are welcome in the [discussions](https://github.com/birdnet-team/BirdNET-Analyzer/discussions) and on [Reddit](https://www.reddit.com/r/BirdNET_Analyzer/). To report a problem or suggest a feature, use the [issue forms](https://github.com/birdnet-team/BirdNET-Analyzer/issues/new/choose); if you do not use GitHub, write to ccb-birdnet@cornell.edu. Pull requests are welcome.

## License

- **Source Code**: The source code for this project is licensed under the [MIT License](https://opensource.org/licenses/MIT).
- **Models**: The BirdNET 3.0 models, the acoustic model and its geolocation model, are licensed under the [Apache License 2.0](https://github.com/birdnet-team/model-converter/blob/main/MODEL_LICENSE.md) and come with an [acceptable use policy](https://github.com/birdnet-team/model-converter/blob/main/ACCEPTABLE_USE.md). BirdNET 2.4 and the older BirdNET models are licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/). Perch v2 has its own license, which its [model page](https://www.kaggle.com/models/google/bird-vocalization-classifier) states.

Please ensure you review and adhere to the specific license terms provided with each model.

All educational and research purposes are considered non-commercial use, so you may use the BirdNET models freely for them.

## Funding

Our work in the K. Lisa Yang Center for Conservation Bioacoustics is made possible by the generosity of K. Lisa Yang to advance innovative conservation technologies to inspire and inform the conservation of wildlife and habitats.

The development of BirdNET is supported by the German Federal Ministry of Research, Technology and Space (FKZ 01|S22072), the German Federal Ministry for the Environment, Climate Action, Nature Conservation and Nuclear Safety (FKZ 67KI31040E), the German Federal Ministry of Economic Affairs and Energy (FKZ 16KN095550), the Deutsche Bundesstiftung Umwelt (project 39263/01) and the European Social Fund.

## Partners

BirdNET is a joint effort of partners from academia and industry.
Without these partnerships, this project would not have been possible.
Thank you!

![Logos of all partners](https://tuc.cloud/index.php/s/KSdWfX5CnSRpRgQ/download/box_logos.png)
