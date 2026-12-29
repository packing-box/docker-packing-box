# +--------------------------------------------------------------------------------------------------------------------+
# |                                         CREATE THE BOX BASED ON UBUNTU                                             |
# +--------------------------------------------------------------------------------------------------------------------+
# define global arguments
ARG USER=user
ARG HOME=/home/$USER
ARG UOPT=$HOME/.opt
ARG UBIN=$HOME/.local/bin \
    PBWS=$HOME/.packing-box \
    PBOX=$UOPT/tools/packing-box \
    FILES=src/files \
    VENV=$UOPT/venv
# start creating the box
FROM ubuntu:26.04 AS base
LABEL org.opencontainers.image.authors="alexandre.dhondt@gmail.com"  \
      org.opencontainers.image.created="Feb 5, 2021" \
      org.opencontainers.image.licenses="GPL-3.0" \
      org.opencontainers.image.source="https://github.com/orgs/packing-box/repositories" \
      org.opencontainers.image.title="Packing-Box: Experimental toolkit for static detection of executable packing" \
      org.opencontainers.image.url="https://github.com/packing-box/docker-packing-box" \
      org.opencontainers.image.version="2.1.0"
ARG USER HOME VENV
ENV DEBCONF_NOWARNINGS=yes \
    DEBIAN_FRONTEND=noninteractive \
    TERM=xterm-256color \
    PIP_ROOT_USER_ACTION=ignore
# configure locale
RUN apt-get update \
 && apt-get -y install locales \
 && locale-gen en_US.UTF-8
# apply upgrade
RUN echo "debconf debconf/frontend select Noninteractive" | debconf-set-selections \
 && apt-get -y install dialog apt-utils \
 && apt-get update \
 && apt-get -y upgrade \
 && apt-get -y autoremove \
 && apt-get autoclean
# add a non-privileged account
RUN usermod -l $USER ubuntu \
 && groupmod -n $USER ubuntu \
 && usermod -d $HOME -m $USER \
 && apt-get install -y sudo \
 && echo $USER ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USER \
 && chmod 0440 /etc/sudoers.d/$USER
# install common dependencies and libraries
RUN apt-get -y install apt-transport-https apt-utils \
 && apt-get -y install bash-completion build-essential clang cmake software-properties-common \
 && apt-get -y install libavcodec-dev libavformat-dev libavutil-dev libbsd-dev libboost-regex-dev libcapstone-dev \
                       libgirepository1.0-dev libelf-dev libffi-dev libfontconfig1-dev libgif-dev libjpeg-dev \
 && apt-get -y install libboost-program-options-dev libboost-system-dev libboost-filesystem-dev libc6-dev-i386 \
                       libdwarf-dev libcairo2-dev libdbus-1-dev libegl1-mesa-dev libfreetype6-dev libfuse-dev \
                       libgl1-mesa-dev libglib2.0-dev libglu1-mesa-dev libpulse-dev libssl-dev libsvm-dev libsvm-java \
                       libtiff5-dev libudev-dev libxcursor-dev libxkbfile-dev libxml2-dev libxrandr-dev libfuzzy-dev
# install useful tools
RUN apt-get update \
 && apt-get -y install colordiff colortail cython3 dos2unix dosbox git kmod less ltrace meson nasm tree strace \
 && apt-get -y install gcab genisoimage iproute2 jlha-utils jq nftables nodejs npm rubygems ssdeep swig unar yarnpkg \
 && apt-get -y install python3-pip python3-pygraphviz python3-setuptools python3-venv vim visidata xclip yq \
 && apt-get -y install bc curl ffmpeg imagemagick psmisc tesseract-ocr unrar unzip wget wimtools x11-apps zstd \
 && apt-get -y install bats binutils-dev binwalk dwarfdump ent foremost rpm2cpio tmate tmux weka xdotool xterm xvfb
RUN wget -qO /tmp/b.deb https://github.com/sharkdp/bat/releases/download/v0.26.0/bat_0.26.0_amd64.deb \
 && dpkg -i /tmp/b.deb \
 && rm -f /tmp/b.deb
# install .NET runtime (necessary for ilspycmd)
RUN apt-get -y install dotnet-sdk-10.0 dotnet-runtime-10.0
# install wine (for running Windows software on Linux)
#  NB: WineHQ's builds for recent Ubuntu releases are WoW64-only (32-bit apps run without i386 packages, hence no wine32)
#  NB: the Gecko MSI's are the exact ones the installed Wine expects, as named in its appwiz.cpl (no version to maintain)
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates gnupg \
 && install -d -m 0755 /etc/apt/keyrings \
 && wget -qO- https://dl.winehq.org/wine-builds/winehq.key | gpg --dearmor -o /etc/apt/keyrings/winehq-archive.gpg \
 && chmod 0644 /etc/apt/keyrings/winehq-archive.gpg \
 && rm -f /etc/apt/sources.list.d/winehq.list /etc/apt/sources.list.d/winehq-*.sources \
 && . /etc/os-release \
 && echo "deb [signed-by=/etc/apt/keyrings/winehq-archive.gpg] https://dl.winehq.org/wine-builds/ubuntu/ ${UBUNTU_CODENAME:-$VERSION_CODENAME} main" \
        > /etc/apt/sources.list.d/winehq.list \
 && apt-get update \
 && apt-get -y install --install-recommends winehq-stable winetricks \
 && mkdir -p /opt/wine-stable/share/wine/gecko \
 && for f in /opt/wine-stable/lib/wine/*-windows/appwiz.cpl; do \
      msi=$(strings -el "$f" | grep -m1 '^wine-gecko-.*\.msi$') && v=${msi#wine-gecko-} && v=${v%%-*} \
      && wget -qO /opt/wine-stable/share/wine/gecko/$msi https://dl.winehq.org/wine/wine-gecko/$v/$msi || exit 1; \
    done
# install MingW
RUN apt-get -y install --install-recommends clang mingw-w64 \
 && git clone https://github.com/tpoechtrager/wclang \
 && cd wclang \
 && cmake -DCMAKE_INSTALL_PREFIX=_prefix_ . \
 && make \
 && make install \
 && mv _prefix_/bin/* /usr/local/bin/ \
 && cd /tmp \
 && rm -rf wclang \
 && rm -rf /var/lib/apt/lists/*
# install mono (for running .NET apps on Linux)
RUN apt-get update \
 && apt-get install -y --no-install-recommends mono-complete \
 && rm -rf /var/lib/apt/lists/*
# install darling (for running MacOS software on Linux)
#RUN apt-get install -y --no-install-recommends cmake clang bison flex pkg-config linux-headers-generic gcc-multilib \
# && GIT_CLONE_PROTECTION_ACTIVE=false git clone --recursive https://github.com/darlinghq/darling.git /tmp/darling \
# && cd /tmp/darling \
# && mkdir build \
# && cd build \
# && cmake .. \
# && make -j2 \
# && make install
# install Go
RUN apt-get update \
 && apt-get install -y --no-install-recommends golang-go \
 && go version \
 && rm -rf /var/lib/apt/lists/*
# ensure $HOME is completely owned by user
RUN chown -R user:user $HOME
USER $USER
# install uv, the fast Python package and project manager written in Rust
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="$VENV/bin:$HOME/.local/bin:$PATH"
# setup a virtual environment for the Python packages
RUN uv venv $VENV --python 3.14
ENV VIRTUAL_ENV=$VENV
# install former versions of Python for backward compatibility of some tools
RUN uv python install 3.12 3.13 \
 && uv venv ~/.python3.12 --python 3.12 \
 && uv venv ~/.python3.13 --python 3.13
# install/update Python packages (install dl8.5 with root separately to avoid wheel's build failure)
RUN uv pip install capstone jinja2 meson poetry pythonnet pwntools thefuck tinyscript tldr vt-py \
 && uv pip install angr capa lightgbm lmstudio pandas pydl8.5 scikit-learn scikit-learn-extra weka
# install ILSpyCmd
RUN dotnet tool install --global ilspycmd
# install Rust (user-level)
RUN curl https://sh.rustup.rs -sSf | bash -s -- -y
# install user-level tools
RUN go install github.com/antonmedv/fx@latest
# +--------------------------------------------------------------------------------------------------------------------+
# |                                     CUSTOMIZE THE BOX (refine the terminal)                                        |
# +--------------------------------------------------------------------------------------------------------------------+
FROM base AS customized
ARG USER VENV
ENV TERM=xterm-256color \
    VIRTUAL_ENV=$VENV \
    PATH="$VENV/bin:/usr/local/cargo/bin:$PATH"
# copy customized files for root
USER root
COPY src/term/[^profile]* /tmp/term/
RUN for f in `ls /tmp/term/`; do cp -r "/tmp/term/$f" "/root/.${f##*/}"; done \
 && rm -rf /tmp/term
# switch to the unprivileged account
USER $USER
# copy customized files
COPY --chown=$USER src/term /tmp/term
RUN for f in `ls /tmp/term/`; do cp "/tmp/term/$f" "/home/$USER/.${f##*/}"; done \
 && rm -rf /tmp/term
# +--------------------------------------------------------------------------------------------------------------------+
# |                                              ADD FRAMEWORK ITEMS                                                   |
# +--------------------------------------------------------------------------------------------------------------------+
FROM customized AS framework
ARG USER HOME UOPT PBWS PBOX FILES VENV
USER $USER
ENV TERM=xterm-256color \
    VIRTUAL_ENV=$VENV \
    PATH="$VENV/bin:$PATH"
# set the base files and folders for further setup (explicitly create ~/.cache/pip to avoid it not being owned by user)
COPY --chown=$USER src/conf/*.yml $PBWS/conf/
RUN sudo mkdir -p /mnt/packing-box /mnt/projects \
 && sudo chown $USER /mnt/packing-box /mnt/projects \
 && mkdir -p $UOPT/bin $UOPT/tools $UOPT/analyzers $UOPT/detectors $UOPT/packers $UOPT/unpackers $UOPT/logs \
             /tmp/analyzers /tmp/detectors /tmp/packers /tmp/unpackers
# copy executable format related data
COPY --chown=$USER src/data $PBWS/data
# install LLM-related dependencies before pbox so they benefit from a separate cache layer
RUN uv pip install llama-cpp-python huggingface_hub
# install llama.cpp's script for converting LLMs from the Hugging Face format (.safetensors files) to GGUF, taken from
#  the very version of llama.cpp vendored by llama-cpp-python (for the converted models to be supported), with its
#  requirements (including CPU-only PyTorch) in a dedicated virtual environment as they pin versions that may conflict
#  with pbox's ones
RUN LCP_VERSION=$(python3 -c "from importlib.metadata import version; print(version('llama-cpp-python'))") \
 && git clone --quiet --depth 1 --branch v$LCP_VERSION --recurse-submodules --shallow-submodules \
              https://github.com/abetlen/llama-cpp-python /tmp/llama-cpp-python \
 && mv /tmp/llama-cpp-python/vendor/llama.cpp $UOPT/llama.cpp \
 && rm -rf /tmp/llama-cpp-python \
 && uv venv --quiet $UOPT/llama.cpp/.venv \
 && uv pip install --python $UOPT/llama.cpp/.venv/bin/python --index-strategy unsafe-best-match \
               -r $UOPT/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
# copy and install pbox (main library for tools) and pboxtools (lightweight library for items)
COPY --chown=$USER src/lib /tmp/lib
RUN uv pip install "/tmp/lib" \
 && . ~/.python3.12/bin/activate \
 && uv pip install "/tmp/lib" --python 3.12 \
 && . ~/.python3.13/bin/activate \
 && uv pip install "/tmp/lib" --python 3.13 \
 && . ~/.opt/venv/bin/activate \
 && rm -rf /tmp/lib
COPY --chown=$USER $FILES/tools/packing-box $PBOX
# install items, keeping a verbose setup log per item class in $UOPT/logs (setup always exits 0, so the build goes on
#  whatever fails ; see the statistics computed with setup-stats hereafter)
# install analyzers
COPY --chown=$USER $FILES/analyzers/* /tmp/analyzers/
RUN find /tmp/analyzers -type f -executable -exec mv {} $UOPT/bin/ \; \
 && $PBOX -v setup analyzer 2>&1 | tee $UOPT/logs/setup-analyzer.log
# install detectors (including wrapper scripts)
# note: the .yar file shall remain in /tmp/detectors as PyPeid's setup copies it from there
COPY --chown=$USER $FILES/detectors/* /tmp/detectors/
RUN find /tmp/detectors -type f -executable -exec mv {} $UOPT/bin/ \; \
 && find /tmp/detectors -type f -regextype posix-extended -regex ".*\.(json|txt)$" -exec mv {} $UOPT/detectors/ \; \
 && $PBOX -v setup detector 2>&1 | tee $UOPT/logs/setup-detector.log
# install packers
COPY --chown=$USER $FILES/packers/* /tmp/packers/
RUN $PBOX -v setup packer 2>&1 | tee $UOPT/logs/setup-packer.log
# install unpackers
#COPY ${FILES}/unpackers/* /tmp/unpackers/  # leave this commented as long as $FILES/unpackers has no file
RUN $PBOX -v setup unpacker 2>&1 | tee $UOPT/logs/setup-unpacker.log
# copy pre-built utils and tools
# note: libgtk is required for bytehist, even though it can be used in no-GUI mode
COPY --chown=$USER $FILES/utils/* $UOPT/utils/
COPY --chown=$USER $FILES/tools/* $UOPT/tools/
# report setup statistics per item class (use 'docker build --progress=plain' to see them)
RUN $UOPT/utils/setup-stats $UOPT/logs/setup-*.log | tee $UOPT/logs/setup-stats.txt
RUN mv $UOPT/tools/help $UOPT/tools/?
RUN wget https://github.com/packing-box/packer-masking-tool/raw/main/notpacked%2b%2b -O $UOPT/utils/notpacked++ \
 && chmod +x $UOPT/utils/notpacked++
# generate Bash completions
COPY --chown=$USER $FILES/utils/_pbox-compgen $UOPT/utils/
COPY --chown=$USER $FILES/utils/pbox-completions.json $UOPT/utils/
RUN $UOPT/utils/_pbox-compgen $UOPT/utils/pbox-completions.json -f $HOME/.bash_completion
# dirty fix to a version issue with 'unicorn'
RUN rm -rf $HOME/.local/lib/python3.*/site-packages/unicorn* \
 && uv pip uninstall unicorn \
 && uv pip install unicorn
# ----------------------------------------------------------------------------------------------------------------------
RUN find $UOPT/bin -type f -exec chmod +x {} \;
ENV UOPT=$UOPT
# set PATH here as in .bashrc (same folders, same order), as this is only read by interactive shells: a program started
#  directly (e.g. as an entrypoint) shall also find the wrappers from ~/.opt/bin before the homonymous tools of the venv
ENV PATH="$UOPT/bin:$UOPT/utils:$UOPT/tools:$HOME/.gem/bin:$HOME/.cargo/bin:$HOME/go/bin:$HOME/.dotnet/tools:$PATH"
ENTRYPOINT $UOPT/tools/startup
WORKDIR /mnt/packing-box
