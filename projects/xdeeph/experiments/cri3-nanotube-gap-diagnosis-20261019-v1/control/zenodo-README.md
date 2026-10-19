# xDeepH

--------------------------------------------------------------------------------
The current code is the implementation of the xDeepH (extended Deep Hamiltonian) method described in the paper *Deep-learning electronic-structure calculation of magnetic superstructures*.

## Requirements

To train the xDeepH model, Python 3.9 interpreter and following packages are required：
- NumPy
- SciPy
- PyTorch = 1.9.1
- PyTorch Geometric = 1.7.2
- e3nn = 0.3.5
- pymatgen
- h5py
- TensorBoard
- pathos
- psutil

In Linux, you can quickly achieve the requirements by running

```bash
# install miniconda with python 3.9
wget https://repo.anaconda.com/miniconda/Miniconda3-py39_4.10.3-Linux-x86_64.sh
bash Miniconda3-py39_4.10.3-Linux-x86_64.sh

# install packages by conda
conda install numpy
conda install scipy
conda install pytorch==1.9.1 ${pytorch_config}
conda install pytorch-geometric=1.7.2 -c rusty1s -c conda-forge
conda install pymatgen -c conda-forge

# install packages by pip
pip install e3nn==0.3.5
pip install h5py
pip install tensorboard
pip install pathos
pip install psutil
```

with `${pytorch_config}` replaced by your own configuration. You can find how to set it in [the official website of PyTorch](https://pytorch.org/get-started/previous-versions/).


## Demo: xDeepH study on monolayer CrI<sub>3</sub>
The usage of xDeepH is similar to that of DeepH-pack (https://github.com/mzjb/DeepH-pack). 

#### Prepare the dataset
Download the processed dataset from [Zenodo](https://zenodo.org/record/7561013/files/monolayer_CrI3.zip?download=1) or [CodeOcean](https://codeocean.com/capsule/7452788/tree) and unzip it to the directory `data/monolayer_CrI3/`.

Alternatively, you can also use [OpenMX](https://www.openmx-square.org/) to perform the spin-constrained DFT calculation, and convert the output of DFT codes to the format that can be directly read by xDeepH using [DeepH-pack](https://github.com/mzjb/DeepH-pack/#prepare-the-dataset) to obtain a dataset.

#### Train your model
Based on the downloaded data, you can train an xDeepH model. Run the following command:

```bash
python -u xDeepH/xdeeph-train.py CrI3_monolayer.ini
```

The config `CrI3_monolayer.ini` includes a description of each input variables.

#### Model inference
Once you have a trained model, you can use that model to predict the Hamiltonian of some material structures and get `hamiltonians_pred.h5`. Like DeepH-pack, one should first calculate the overlap for the desired materials and convert it to our format (https://github.com/mzjb/DeepH-pack#inference-with-your-model). Inference can be done by the command:

```bash
python -u xDeepH/xdeeph-eval.py inference.ini
```

This config also includes a description of each input variables.

#### Band structure calculation
The band structure of the material can be calculated from the predicted Hamiltonian. The calculation is also based on the [DeepH-pack](https://github.com/mzjb/DeepH-pack/blob/main/deeph/inference/sparse_calc.jl). Run the following command:

```bash
julia sparse_calc.jl -i ${predicted_hamiltonian_path} -o ${output_path} --config config.json
```
where `config.json` is the config for the sparse calculation. The description of parameters in this config can be found in https://deeph-pack.deepmodeling.com/en/latest/keyword/inference.html#json-configuration-file.

