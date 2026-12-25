# An image with sluice, built from this source tree by tools/setup.sh (docs/dev/build.md, "The Containerfile").
# NOBODY HAS BUILT OR RUN THIS IMAGE YET. The author's first run of it is its first test.
#
# Build it on the laptop that will run it: the programs are for the CPU of the machine that builds them (-march=native).
#   podman build -t sluice .
# Run it with the folder of the model files as a volume; the models are not part of the image:
#   podman run --rm -it --device /dev/dri --group-add keep-groups --security-opt label=disable --ulimit memlock=-1 \
#       -v "$PWD/models:/sluice/models:ro" sluice build/sluice -m models/<model file> --tui -P chat
# sluice locks its memory: rootless podman cannot raise memlock above the hard limit of your user (ulimit -Hl).
# Not tried in a container: the sandbox of sluice-agent (bubblewrap needs user namespaces).

# No digest: a digest would freeze the system without its security updates. The script pins the versions that sluice's results depend on.
FROM ubuntu:26.04

WORKDIR /sluice
COPY . .
# As root, so the script needs no sudo. No other apt command here: the script is the one list of what sluice needs.
RUN tools/setup.sh --route build --yes

RUN useradd --create-home sluice
USER sluice
CMD ["build/sluice", "--help"]
