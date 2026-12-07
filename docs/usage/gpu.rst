.. _gpu-analysis:

Using a GPU
===========

An analysis with BirdNET 3.0 can run on an NVIDIA graphics card (a GPU) instead of the
processor (the CPU). On the computer it was tested on, the GPU analyzed 11 recordings of
10 minutes in about 6 seconds at batch size 64; the CPU took about 32 seconds. The
training of a custom classifier on BirdNET 3.0 can compute its embeddings on the card:
see `Training a custom classifier`_.

This works from the command line and from Python, with BirdNET-Analyzer installed as a
Python package. The GUI, the installers, the Linux packages and the Docker image use the
CPU only.

Only BirdNET 3.0 runs on a GPU. An analysis with BirdNET 2.4, Perch or a custom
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

   Installing or upgrading BirdNET-Analyzer installs the CPU build again, and a
   request for a GPU then stops with an error. Run the last two commands again
   afterwards.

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
largest difference was 0.015 at batch size 1 and 0.014 at batch sizes 16, 64 and 128. A
detection whose score is close to the minimum confidence can therefore appear in the
results of one device and not of the other. A change of the batch size changes the
scores on the card too, by up to 0.003 in the same tests. Analyzing the same recordings
again with the same batch size gives the same scores.

For the same reason, an interrupted GPU analysis only continues on the GPU and with the
same batch size; otherwise it starts over (see :ref:`resumable-analysis`).

The parameters file of an analysis, ``birdnet.analyze-params.csv``, records the device.
``--load_params`` does not apply it: the device is the one on the command line.

Training a custom classifier
----------------------------

Before a classifier is trained, BirdNET computes an embedding for every segment of the
training and test data. Without autotune, this step takes most of the time once there is
a lot of data, and with BirdNET 3.0 the card can do it:

.. code-block:: bash

   birdnet-train /path/to/training_data -o /path/to/classifier --device GPU

In Python, pass ``device="GPU"`` to ``train``.

On the computer it was tested on, for 2,000 recordings of 5 seconds in 50 classes, the
whole command took:

.. list-table::
   :header-rows: 1

   * - Crop mode
     - Segments
     - CPU
     - GPU
   * - ``center``
     - 2,000
     - 48 s
     - 23 s
   * - ``segments`` with an overlap of 2 seconds
     - 6,000
     - 104 s
     - 30 s

The card held 1.3 GB of memory meanwhile.

The classifier itself is always trained on the CPU, where a model this small trains
faster than on a card. That includes the trainings autotune runs to find its settings.
They then take most of the time, so the card shortens a training with autotune by a
smaller share.

A training with BirdNET 2.4 that is asked for a GPU stops with an error before it
starts. Training from a cache file computes no embeddings, so the device is not used
there, whichever version of BirdNET the cache was made with.

The embeddings from the card differ from those of the CPU, for the same reason as the
scores, and for some recordings of loud noise clearly. In a test this did not change how
good the classifier was. The 2,000 recordings are the ESC-50 data set, which comes in
five parts. With each part in turn as the test data, classifiers trained on embeddings
from the card reached a mean AUPRC of 0.885 on test embeddings from the CPU, and
classifiers trained on embeddings from the CPU 0.886. The trained classifier analyzes on
the CPU, like every custom classifier.

When it does not work
---------------------

``Only BirdNET 3.0 runs on a GPU``
   The analysis or the training uses BirdNET 2.4, or the analysis uses Perch or a custom
   classifier. Leave out ``--device``.

``The installed ONNX Runtime cannot use an NVIDIA GPU``
   The CPU build of ONNX Runtime is in use, for example after an upgrade of
   BirdNET-Analyzer. Run the two ``pip`` commands of the installation again.

``ONNX Runtime ... was asked for 'CUDAExecutionProvider' ... but could not create it``
   The GPU build cannot load CUDA or cuDNN, or there is no card with that number. The
   lines above this error name what is missing. ``Require cuDNN 9.* and CUDA 13.*``, for
   example, means a release of ``onnxruntime-gpu`` that needs CUDA 13.

``Failed to allocate memory``
   The card's memory is full. For an analysis, lower ``--batch_size`` or
   ``--n_workers``. A training always embeds 32 segments at a time with one worker:
   close other programs that use the card.

What has been tested
--------------------

GPU analyses and trainings were tested on one computer: Ubuntu 22.04, an NVIDIA GeForce
RTX 3080 Ti with driver 575 (CUDA 12.9), CUDA 12.9 and cuDNN 9 installed system-wide,
Python 3.13 and ``onnxruntime-gpu`` 1.26.0.

Nobody has tested Windows, CUDA 13 with ``onnxruntime-gpu`` 1.27 or later, CUDA and
cuDNN from pip packages instead of a system installation, other NVIDIA cards, or a
computer with several cards. Macs and graphics cards of other makers are not supported:
there, a request for a GPU stops with an error.
