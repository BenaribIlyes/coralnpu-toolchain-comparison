# Command to set-up the Bazel apt repository on a Debian-based system

sudo apt install apt-transport-https curl gnupg -y
curl -fsSL https://bazel.build/bazel-release.pub.gpg | gpg --dearmor >bazel-archive-keyring.gpg
sudo mv bazel-archive-keyring.gpg /usr/share/keyrings
echo "deb [arch=amd64 signed-by=/usr/share/keyrings/bazel-archive-keyring.gpg] https://storage.googleapis.com/bazel-apt stable jdk1.8" | sudo tee /etc/apt/sources.list.d/bazel.list

# Install Bazel specific version (7.4.1 in this case)
sudo apt update && sudo apt install bazel-7.4.1

# To upgrade Bazel later, run:
# $ sudo apt update && sudo apt full-upgrade

# The bazel package always installs the latest stable version of Bazel. You can install specific, older versions of Bazel in addition to the latest one, such as this:
# $ sudo apt install bazel-1.0.0
# This installs Bazel 1.0.0 as /usr/bin/bazel-1.0.0 on your system. This can be useful if you need a specific version of Bazel to build a project, for example because it uses a .bazelversion file to explicitly state with which Bazel version it should be built.

# Optionally, you can set bazel to a specific version by creating a symlink:

# $ sudo ln -s /usr/bin/bazel-1.0.0 /usr/bin/bazel
# $ bazel --version  # 1.0.0

# Command to set up SRecord toolchain on a Debian-based system
sudo add-apt-repository ppa:pmiller-opensource/ppa
sudo apt-get update
sudo apt-get install srecord