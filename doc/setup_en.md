# Installation Guide

## System Requirements

- **Operating System**: Recommended Ubuntu 18.04 or later  
- **GPU**: Nvidia GPU  
- **Driver Version**: Recommended version 525 or later  

---

## 1. Creating a Virtual Environment

It is recommended to run training or deployment programs in a virtual environment. Conda is recommended for creating virtual environments. If Conda is already installed on your system, you can skip step 1.1.

### 1.1 Download and Install MiniConda

MiniConda is a lightweight distribution of Conda, suitable for creating and managing virtual environments. Use the following commands to download and install:

```bash
mkdir -p ~/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm ~/miniconda3/miniconda.sh
```

After installation, initialize Conda:

```bash
~/miniconda3/bin/conda init --all
source ~/.bashrc
```

### 1.2 Create a New Environment

Use the following command to create a virtual environment:

```bash
conda create -n unitree-rl python=3.8
```

### 1.3 Activate the Virtual Environment

```bash
conda activate unitree-rl
```

---

## 2. Installing Dependencies

### 2.1 Install PyTorch

PyTorch is a neural network computation framework used for model training and inference. Install it using the following command:

```bash
conda install pytorch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 pytorch-cuda=12.1 -c pytorch -c nvidia
```

### 2.2 Install Isaac Gym

Isaac Gym is a rigid body simulation and training framework provided by Nvidia.

#### 2.2.1 Download

Download [Isaac Gym](https://developer.nvidia.com/isaac-gym) from Nvidia’s official website.

#### 2.2.2 Install

After extracting the package, navigate to the `isaacgym/python` folder and install it using the following commands:

```bash
cd isaacgym/python
pip install -e .
```

#### 2.2.3 Verify Installation

Run the following command. If a window opens displaying 1080 balls falling, the installation was successful:

```bash
cd examples
python 1080_balls_of_solitude.py
```

If you encounter any issues, refer to the official documentation at `isaacgym/docs/index.html`.

### 2.3 Install rsl_rl

`rsl_rl` is a library implementing reinforcement learning algorithms.

#### 2.3.1 Download

Clone the repository using Git:

```bash
git clone https://github.com/leggedrobotics/rsl_rl.git
```

#### 2.3.2 Select the version

Check out the v1.0.2 tag.

```bash
cd rsl_rl
git checkout v1.0.2
```

**LSTM training with v1.0.2** (including the G1 recurrent policy)

As reported in [#102](https://github.com/unitreerobotics/unitree_rl_gym/issues/102), the pinned version passes the actor's LSTM state to the critic when preparing recurrent mini-batches. To keep the v1.0.2 API, edit [the critic assignment in `rsl_rl/storage/rollout_storage.py`](https://github.com/leggedrobotics/rsl_rl/blob/v1.0.2/rsl_rl/storage/rollout_storage.py#L230) in this checkout before installation. Change only the last operand on that line.

```diff
-                hid_c_batch = hid_c_batch[0] if len(hid_c_batch)==1 else hid_a_batch
+                hid_c_batch = hid_c_batch[0] if len(hid_c_batch)==1 else hid_c_batch
```

This keeps the critic's own hidden and cell states. The single-state GRU case is unchanged. The same correction is part of the [upstream v2 update](https://github.com/leggedrobotics/rsl_rl/commit/51d06cff9287e29ca3acc4095f293aab1bc51a7f), alongside other API changes.

#### 2.3.3 Install

```bash
pip install -e .
```

### 2.4 Install unitree_rl_gym

#### 2.4.1 Download

Clone the repository using Git:

```bash
git clone https://github.com/unitreerobotics/unitree_rl_gym.git
```

#### 2.4.2 Install

Navigate to the directory and install it:

```bash
cd unitree_rl_gym
pip install -e .
```

### 2.5 Install unitree_sdk2py (Optional)

`unitree_sdk2py` is a library used for communication with real robots. If you need to deploy the trained model on a physical robot, install this library.

#### 2.5.1 Download

Clone the repository using Git:

```bash
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
```

#### 2.5.2 Install

Navigate to the directory and install it:

```bash
cd unitree_sdk2_python
pip install -e .
```

---

## Summary

After completing the above steps, you are ready to run the related programs in the virtual environment. If you encounter any issues, refer to the official documentation of each component or check if the dependencies are installed correctly.

