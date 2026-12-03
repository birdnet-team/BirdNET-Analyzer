.. _gpu-analysis:

GPU analysis
============

An analysis with BirdNET 3.0 can run on an NVIDIA graphics card (a GPU) instead of the
processor (the CPU). On the computer it was tested on, the GPU analyzed 11 recordings of
10 minutes in about 6 seconds at batch size 64; the CPU took about 32 seconds.

This works from the command line and from Python, with BirdNET-Analyzer installed as a
Python package. The GUI, the installers, the Linux packages and the Docker image analyze
on the CPU.

Only BirdNET 3.0 analyzes on a GPU. An analysis with BirdNET 2.4, Perch or a custom
classifier runs on the CPU: asked for a GPU, it stops with an error before it starts.
The species range model, which a location filter uses, always runs on the CPU.

Installation
------------

You need:

- an NVIDIA graphics card with its driver. ``nvidia-smi`` lists the card and, at the
  top, the highest CUDA version the driver supports;
- CUDA 12 and cuDNN 9, installed where the system finds them, for example from NVIDIA's
  packages for your Linux distribution;
- Linux or Windows on a 64-bit Intel or AMD processor, and Python 3.11 to 3.14: the GPU
  build of ONNX Runtime has packages for these only.

BirdNET-Analyzer comes with the CPU build of ONNX Runtime, the library that runs
BirdNET 3.0. Replace it with the GPU build:

.. code-block:: bash

   pip install birdnet_analyzer
   pip uninstall -y onnxruntime onnxruntime-gpu
   pip install onnxruntime-gpu==1.26.0

Both builds install into the same folder. Uninstall both, then install the GPU build:
with both installed, the one installed last is used, and uninstalling only one of them
breaks the other.

``onnxruntime-gpu`` 1.26.0 is the last release built for CUDA 12. Later releases need
CUDA 13.

.. important::

   Installing or upgrading BirdNET-Analyzer installs the CPU build again, and a GPU
   analysis then stops with an error. Run the last two commands again afterwards.

Running an analysis
-------------------

On the command line, add ``--device GPU`` and a larger batch size:

.. code-block:: bash

   birdnet-analyze /path/to/recordings -o /path/to/results --device GPU --batch_size 64

In Python:

.. code-block:: python

   from birdnet_analyzer import analyze

   if __name__ == "__main__":
       analyze("/path/to/recordings", "/path/to/results", device="GPU", batch_size=64)

``GPU`` is the first card. On a computer with several, ``GPU:1`` is the second in the
order CUDA counts them.

If BirdNET 3.0 cannot use the GPU, the analysis stops with an error instead of running
on the CPU. To watch the card at work, run ``nvidia-smi`` during an analysis: it lists a
Python process that uses the card's memory.

Batch size and workers
----------------------

The batch size is the number of 3-second segments the card scores at once. It is 1
unless you set it. On the computer it was tested on, for 11 recordings of 10 minutes:

.. list-table::
   :header-rows: 1

   * - Device
     - Batch size
     - Time
     - Memory on the card
   * - CPU
     - 1
     - 32 s
     -
   * - GPU
     - 1
     - 11 s
     - 0.8 GB
   * - GPU
     - 16
     - 7 s
     - 1.3 GB
   * - GPU
     - 64
     - 6 s
     - 1.3 GB

On a GPU, the analysis starts one worker process unless ``--n_workers`` says otherwise.
Each worker loads its own copy of the model onto the card, so two workers need twice the
memory. A batch size or a number of workers that does not fit into the card's memory
stops the analysis with an error that contains ``Failed to allocate memory``.

Scores on a GPU
---------------

With version 1.6.0 of the birdnet library, which runs the models, scores from the tested
card differ from those of the CPU, because the card computes with fewer digits. The
largest difference seen in tests with 109 recordings was about 0.02; other recordings
can differ more. A detection whose score is close to the minimum confidence can
therefore appear in the results of one device and not of the other. A change of the
batch size changes the scores on the card too, by up to about 0.006 in the same tests.
Analyzing the same recordings again with the same batch size gives the same scores.

If you need the CPU's scores on the card, set the environment variable
``NVIDIA_TF32_OVERRIDE`` to 0 for the analysis. On Linux:

.. code-block:: bash

   NVIDIA_TF32_OVERRIDE=0 birdnet-analyze /path/to/recordings -o /path/to/results --device GPU --batch_size 64

In the same tests, the scores then agreed to about 0.00003. A detection exactly at the
minimum confidence can still differ.

The setting makes larger batches slower. On the tested card, the 11 recordings above
took about a fifth longer at batch sizes 16 and 64 and about a third longer at 128. For
ten times as many recordings, it was about a third and about a half. At batch size 1, it
made almost no difference.

On Windows, run ``set NVIDIA_TF32_OVERRIDE=0`` in the command prompt first. This has not
been tested.

An interrupted GPU analysis only continues on the GPU and with the same batch size;
otherwise it starts over (see :ref:`resumable-analysis`). It does not notice a change of
``NVIDIA_TF32_OVERRIDE``: continue it with the same setting, or its results mix scores
of both kinds.

The parameters file of an analysis, ``birdnet.analyze-params.csv``, records the device.
``--load_params`` does not apply it: the device is the one on the command line.

When it does not work
---------------------

``Only BirdNET 3.0 analyzes on a GPU``
   The analysis uses BirdNET 2.4, Perch or a custom classifier. Leave out ``--device``.

``The installed ONNX Runtime cannot use an NVIDIA GPU``
   The CPU build of ONNX Runtime is in use, for example after an upgrade of
   BirdNET-Analyzer. Run the two ``pip`` commands of the installation again.

``ONNX Runtime ... was asked for 'CUDAExecutionProvider' ... but could not create it``
   The GPU build cannot load CUDA or cuDNN, or there is no card with that number. The
   lines above this error name what is missing. ``Require cuDNN 9.* and CUDA 13.*``, for
   example, means a release of ``onnxruntime-gpu`` that needs CUDA 13.

``Failed to allocate memory``
   The card's memory is full. Lower ``--batch_size`` or ``--n_workers``.

What has been tested
--------------------

GPU analyses were tested on one computer: Ubuntu 22.04, an NVIDIA GeForce RTX 3080 Ti
with driver 575 (CUDA 12.9), CUDA 12.9 and cuDNN 9 installed system-wide, Python 3.13
and ``onnxruntime-gpu`` 1.26.0.

Nobody has tested Windows, CUDA 13 with ``onnxruntime-gpu`` 1.27 or later, CUDA and
cuDNN from pip packages instead of a system installation, other NVIDIA cards, or a
computer with several cards. Macs and graphics cards of other makers are not supported:
there, a GPU analysis stops with an error.
