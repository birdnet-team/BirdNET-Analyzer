:bn-script: download

Download
========

.. rst-class:: bn-dl-lead

BirdNET-Analyzer |bn-version| runs on Windows, macOS and Linux computers.

.. download.js finds the three system sections through the ids in aria-controls, which
   come from their headings. Texts that only download.js shows sit in data-bn-text
   attributes, out of the page text that search results and reader views quote.

.. raw:: html

   <p class="bn-dl-status bn-dl-swap">
     <span class="bn-dl-released" data-bn-text="Released {date}."></span>
     <span class="bn-dl-older" data-bn-text="Version |bn-version| has not been released yet. These are the files of {latest}, the latest release."></span>
   </p>
   <div class="admonition note bn-dl-handheld">
     <p>The files on this page do not run on phones or tablets. To identify birds with a
       phone, use the <a href="https://birdnet.cornell.edu/app/">BirdNET app</a>.</p>
   </div>
   <div class="bn-dl-tabs" role="tablist" aria-label="Operating system" data-bn-download="|bn-version|">
     <button class="bn-dl-tab" type="button" role="tab" id="bn-dl-tab-windows" aria-controls="windows">Windows</button>
     <button class="bn-dl-tab" type="button" role="tab" id="bn-dl-tab-macos" aria-controls="macos">macOS</button>
     <button class="bn-dl-tab" type="button" role="tab" id="bn-dl-tab-linux" aria-controls="linux">Linux</button>
   </div>

.. rst-class:: bn-dl-system

Windows
-------

For Windows 10 or 11, 64-bit.

.. raw:: html

   <div class="bn-dl-get" data-bn-file="windows">
     <a class="bn-btn bn-btn-outline bn-dl-btn bn-dl-main" href="|bn-url-windows|">
       <svg class="bn-icon" aria-hidden="true"><use href="#bi-download"/></svg>
       <span class="bn-dl-text"><span class="bn-dl-label">Download the Windows installer</span> <span class="bn-dl-name">|bn-file-windows|</span></span>
     </a>
     <div class="bn-dl-missing">
       <svg class="bn-icon" aria-hidden="true"><use href="#bi-clock-history"/></svg>
       <span class="bn-dl-text"><span class="bn-dl-label" data-bn-text="Installer: not available yet"></span> <span class="bn-dl-why bn-dl-swap"><span data-bn-text="It has not been added to the release yet."></span></span></span>
     </div>
   </div>
   <p class="bn-dl-size bn-dl-swap" data-bn-file="windows"><span class="bn-dl-known" data-bn-text="Download size: {size}"></span><a class="bn-dl-wait" data-bn-text="Release page on GitHub"></a></p>

.. rubric:: After the download
   :heading-level: 3

1. Double-click the file. On a first installation, Setup asks whether to install for you
   only or for all users of the computer. :guilabel:`Install for me only (recommended)`
   needs no administrator rights.
2. Accept the license and follow the remaining pages; you can keep the suggested folder.
3. Start BirdNET-Analyzer from the Start menu.

If an earlier version is installed, Setup replaces it. If that version was installed for all
users, this needs administrator rights. The `installation page <installation.html#windows>`__
describes the rest: the disk space the program takes, removing it, where the models are
kept, and :ref:`computers without internet access <install-offline>`.

.. rst-class:: bn-dl-system

macOS
-----

For Macs with Apple silicon (M1 or newer) and macOS 15 or later. There is no version of the
application for Macs with an Intel processor. On such a Mac, the :doc:`Docker image
<usage/docker>` runs the analysis from the command line.

.. raw:: html

   <div class="bn-dl-get" data-bn-file="macos">
     <a class="bn-btn bn-btn-outline bn-dl-btn bn-dl-main" href="|bn-url-macos|">
       <svg class="bn-icon" aria-hidden="true"><use href="#bi-download"/></svg>
       <span class="bn-dl-text"><span class="bn-dl-label">Download the disk image for Apple silicon Macs</span> <span class="bn-dl-name">|bn-file-macos|</span></span>
     </a>
     <div class="bn-dl-missing">
       <svg class="bn-icon" aria-hidden="true"><use href="#bi-clock-history"/></svg>
       <span class="bn-dl-text"><span class="bn-dl-label" data-bn-text="Disk image: not available yet"></span> <span class="bn-dl-why bn-dl-swap"><span data-bn-text="It has not been added to the release yet."></span></span></span>
     </div>
   </div>
   <p class="bn-dl-size bn-dl-swap" data-bn-file="macos"><span class="bn-dl-known" data-bn-text="Download size: {size}"></span><a class="bn-dl-wait" data-bn-text="Release page on GitHub"></a></p>

.. rubric:: After the download
   :heading-level: 3

1. Open the disk image.
2. Drag BirdNET-Analyzer-GUI onto the Applications folder. If an earlier version is there,
   the Finder asks whether to replace it.
3. Start BirdNET-Analyzer-GUI from the Applications folder.

The app also contains the BirdNET 2.4 model. A location filter with BirdNET 2.4 downloads
its species range model, about 46 MB, when it is first used. The `installation page
<installation.html#macos>`__ describes the rest: where the settings and the models are kept,
and :ref:`computers without internet access <install-offline>`.

.. rst-class:: bn-dl-system

Linux
-----

For Ubuntu 22.04, Debian 12, Fedora 36 and later, and other 64-bit x86 systems (x86_64)
with glibc 2.35 or newer. There is no package for ARM processors. On 64-bit ARM, the
:doc:`Docker image <usage/docker>` runs the analysis from the command line.

.. raw:: html

   <div class="bn-dl-get" data-bn-file="appimage">
     <a class="bn-btn bn-btn-outline bn-dl-btn bn-dl-main" href="|bn-url-appimage|">
       <svg class="bn-icon" aria-hidden="true"><use href="#bi-download"/></svg>
       <span class="bn-dl-text"><span class="bn-dl-label">Download the AppImage</span> <span class="bn-dl-name">|bn-file-appimage|</span></span>
     </a>
     <div class="bn-dl-missing">
       <svg class="bn-icon" aria-hidden="true"><use href="#bi-clock-history"/></svg>
       <span class="bn-dl-text"><span class="bn-dl-label" data-bn-text="AppImage: not available yet"></span> <span class="bn-dl-why bn-dl-swap"><span data-bn-text="It is added about half an hour after a release."></span><span data-bn-text="It has not been added to the release yet."></span></span></span>
     </div>
   </div>
   <p class="bn-dl-size bn-dl-swap" data-bn-file="appimage"><span class="bn-dl-known" data-bn-text="Download size: {size}"></span><a class="bn-dl-wait" data-bn-text="Release page on GitHub"></a></p>

.. rst-class:: bn-dl-which

The AppImage runs without installation and without administrator rights.

.. raw:: html

   <div class="bn-dl-get" data-bn-file="deb">
     <a class="bn-btn bn-btn-outline bn-dl-btn" href="|bn-url-deb|">
       <svg class="bn-icon" aria-hidden="true"><use href="#bi-download"/></svg>
       <span class="bn-dl-text"><span class="bn-dl-label">Download the Debian package</span> <span class="bn-dl-name">|bn-file-deb|</span></span>
     </a>
     <div class="bn-dl-missing">
       <svg class="bn-icon" aria-hidden="true"><use href="#bi-clock-history"/></svg>
       <span class="bn-dl-text"><span class="bn-dl-label" data-bn-text="Debian package: not available yet"></span> <span class="bn-dl-why bn-dl-swap"><span data-bn-text="It is added about half an hour after a release."></span><span data-bn-text="It has not been added to the release yet."></span></span></span>
     </div>
   </div>
   <p class="bn-dl-size bn-dl-swap" data-bn-file="deb"><span class="bn-dl-known" data-bn-text="Download size: {size}"></span><a class="bn-dl-wait" data-bn-text="Release page on GitHub"></a></p>

.. rst-class:: bn-dl-which

The Debian package is for Debian, Ubuntu and systems based on them. It is installed with
the command below, which needs administrator rights.

.. rubric:: After the download
   :heading-level: 3

The AppImage: in a terminal, in the folder with the download, make the file executable and
start it.

.. code-block:: bash
   :class: bn-dl-code

   chmod +x |bn-file-appimage|
   ./|bn-file-appimage|

The Debian package: in a terminal, in the folder with the download, install it. It adds a
menu entry and the commands ``birdnet-analyzer-gui`` and ``birdnet-analyze``.

.. code-block:: bash
   :class: bn-dl-code

   sudo apt install ./|bn-file-deb|

The `installation page <installation.html#linux>`__ describes the rest: the command line
tools in the two packages, updating, where the settings and the models are kept, and
:ref:`computers without internet access <install-offline>`.

All files
---------

.. rst-class:: bn-dl-files-intro

All files of version |bn-version|, for example to download them for another computer. Each
contains the BirdNET 3.0 model, so the first analysis needs no internet connection.

.. raw:: html

   <div class="bn-table-wrap bn-dl-wrap">
   <table class="docutils bn-dl-files" role="table">
     <thead role="rowgroup">
       <tr role="row">
         <th scope="col" role="columnheader">System and requirements</th>
         <th scope="col" role="columnheader">File</th>
         <th scope="col" role="columnheader" class="bn-dl-col-size"><span class="bn-dl-size-head">Size</span></th>
       </tr>
     </thead>
     <tbody role="rowgroup">
       <tr role="row" data-bn-os="windows" data-bn-file="windows">
         <th scope="row" role="rowheader"><span class="bn-dl-os">Windows</span> <span class="bn-dl-yours" data-bn-text="(your system)"></span> <span class="bn-dl-needs">10 or 11, 64-bit</span></th>
         <td role="cell"><a class="bn-dl-link" href="|bn-url-windows|">|bn-file-windows|</a> <span class="bn-dl-what">Installer</span></td>
         <td role="cell" class="bn-dl-col-size"><span class="bn-dl-mb"></span><span class="bn-dl-not" data-bn-text="not available yet"></span></td>
       </tr>
       <tr role="row" data-bn-os="macos" data-bn-file="macos">
         <th scope="row" role="rowheader"><span class="bn-dl-os">macOS</span> <span class="bn-dl-yours" data-bn-text="(your system)"></span> <span class="bn-dl-needs">15 or later, Apple silicon (M1 or newer). There is no version for Macs with an Intel processor; on such a Mac, use the <a href="usage/docker.html">Docker image</a>.</span></th>
         <td role="cell"><a class="bn-dl-link" href="|bn-url-macos|">|bn-file-macos|</a> <span class="bn-dl-what">Disk image; the app also contains BirdNET 2.4</span></td>
         <td role="cell" class="bn-dl-col-size"><span class="bn-dl-mb"></span><span class="bn-dl-not" data-bn-text="not available yet"></span></td>
       </tr>
       <tr role="row" data-bn-os="linux" data-bn-file="appimage">
         <th scope="rowgroup" role="rowheader" rowspan="2"><span class="bn-dl-os">Linux</span> <span class="bn-dl-yours" data-bn-text="(your system)"></span> <span class="bn-dl-needs">x86_64 with glibc 2.35 or newer, such as Ubuntu 22.04, Debian 12 or Fedora 36 and later</span></th>
         <td role="cell"><a class="bn-dl-link" href="|bn-url-appimage|">|bn-file-appimage|</a> <span class="bn-dl-what">AppImage: runs without installation</span></td>
         <td role="cell" class="bn-dl-col-size"><span class="bn-dl-mb"></span><span class="bn-dl-not" data-bn-text="not available yet"></span></td>
       </tr>
       <tr role="row" data-bn-os="linux" data-bn-file="deb">
         <td role="cell"><a class="bn-dl-link" href="|bn-url-deb|">|bn-file-deb|</a> <span class="bn-dl-what">Debian package: for Debian, Ubuntu and systems based on them</span></td>
         <td role="cell" class="bn-dl-col-size"><span class="bn-dl-mb"></span><span class="bn-dl-not" data-bn-text="not available yet"></span></td>
       </tr>
     </tbody>
     <tfoot role="rowgroup">
       <tr role="row">
         <td role="cell" colspan="3"><span class="bn-dl-foot bn-dl-swap">
           <span class="bn-dl-on">To check a file after the download, see <a href="#checking-a-download">Checking a download</a>.</span>
           <span class="bn-dl-later"><span data-bn-text="The Linux packages are added about half an hour after a release is published."></span> <a class="bn-dl-page" data-bn-text="Release page on GitHub"></a></span>
           <span class="bn-dl-later"><span data-bn-text="Not every file has been added to the release yet."></span> <a class="bn-dl-page" data-bn-text="Release page on GitHub"></a></span>
         </span></td>
       </tr>
     </tfoot>
   </table>
   </div>

Checking a download
-------------------

A download is complete and undamaged when its SHA-256 checksum is the one listed for its
file. If the checksum differs, download the file again.

.. raw:: html

   <div class="bn-dl-sums-area">
   <div class="bn-dl-sums-known">
   <div class="bn-table-wrap bn-dl-wrap">
   <table class="docutils bn-dl-sums" role="table">
     <thead role="rowgroup">
       <tr role="row">
         <th scope="col" role="columnheader">File and size in bytes</th>
         <th scope="col" role="columnheader">SHA-256 checksum</th>
       </tr>
     </thead>
     <tbody role="rowgroup">
       <tr role="row" data-bn-file="windows">
         <th scope="row" role="rowheader"><span class="bn-dl-fname">|bn-file-windows|</span> <span class="bn-dl-bytes" data-bn-text="{bytes} bytes" data-bn-missing="not available yet"></span></th>
         <td role="cell" data-label="SHA-256 checksum"><span class="bn-dl-sum"><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr></span></td>
       </tr>
       <tr role="row" data-bn-file="macos">
         <th scope="row" role="rowheader"><span class="bn-dl-fname">|bn-file-macos|</span> <span class="bn-dl-bytes" data-bn-text="{bytes} bytes" data-bn-missing="not available yet"></span></th>
         <td role="cell" data-label="SHA-256 checksum"><span class="bn-dl-sum"><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr></span></td>
       </tr>
       <tr role="row" data-bn-file="appimage">
         <th scope="row" role="rowheader"><span class="bn-dl-fname">|bn-file-appimage|</span> <span class="bn-dl-bytes" data-bn-text="{bytes} bytes" data-bn-missing="not available yet"></span></th>
         <td role="cell" data-label="SHA-256 checksum"><span class="bn-dl-sum"><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr></span></td>
       </tr>
       <tr role="row" data-bn-file="deb">
         <th scope="row" role="rowheader"><span class="bn-dl-fname">|bn-file-deb|</span> <span class="bn-dl-bytes" data-bn-text="{bytes} bytes" data-bn-missing="not available yet"></span></th>
         <td role="cell" data-label="SHA-256 checksum"><span class="bn-dl-sum"><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr><span data-bn-text="00000000"></span><wbr></span></td>
       </tr>
     </tbody>
   </table>
   </div>
   <p>This page counts a megabyte as 1,000,000 bytes and a gigabyte as 1,000 megabytes.
     Windows and GitHub count 1,048,576 bytes as a megabyte and so show smaller numbers.</p>
   </div>
   <p class="bn-dl-elsewhere">The <a href="|bn-url-release|">release page of version |bn-version|</a> lists the SHA-256 checksum of each file.</p>
   </div>

To compute the checksum, run the command for your system in the folder with the download.

.. rst-class:: bn-dl-commands

Windows, in PowerShell
   ``Get-FileHash |bn-file-windows| -Algorithm SHA256``

macOS, in a terminal
   ``shasum -a 256 |bn-file-macos|``

Linux, in a terminal
   | ``sha256sum |bn-file-appimage|``
   | ``sha256sum |bn-file-deb|``

PowerShell prints the checksum in capital letters, which makes no difference.

The Windows installer is signed by Cornell University. The macOS disk image is signed with
an Apple Developer ID and notarized by Apple. The Linux packages are not signed.

Other downloads
---------------

.. rst-class:: bn-dl-commands

Python package
   ``pip install birdnet_analyzer==|bn-version|`` installs the command line tools;
   ``pip install "birdnet_analyzer[gui]==|bn-version|"`` installs the graphical interface as
   well. The package needs Python 3.11 to 3.14 and cannot be installed on a Mac with an
   Intel processor. The `installation page <installation.html#python-package>`__ lists its
   other extras.

Docker image
   ``docker pull ghcr.io/birdnet-team/birdnet-analyzer:|bn-version|`` gets an image with the
   :doc:`command line tools of the base package <usage/docker>`. It is published for
   ``linux/amd64`` and ``linux/arm64``, so it also runs on a Mac with an Intel processor.

Earlier versions
   The installers of earlier versions are on the `releases page
   <https://github.com/birdnet-team/BirdNET-Analyzer/releases>`__ on GitHub.
