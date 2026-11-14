# CasCE

**CasCE** is a framework for information popularity prediction that models event-controlled community evolution to capture the evolving dynamics of information cascades.

## Publication

**CasCE: Modeling Event-Controlled Community Evolution for Information Popularity Prediction**

Yukun Zhou, Dajiang Liu, Fei Hao, Tianjin Huang, and Jiaxing Shang

*Proceedings of the AAAI Conference on Artificial Intelligence (AAAI), 2027.*

## How to run the code

### Environment

```shell
conda create --name casce python=3.9
conda activate casce
conda install pytorch==1.12.1 cudatoolkit=11.3 -c pytorch
pip install -r requirements.txt
```

### Run the code

Run at the root of this repository:

```shell
# preprocess
bash preprocess.sh

# train
bash run.sh
```

## Datasets

Place the raw `dataset.txt` files in:

```text
data/raw/
├── twitter/dataset.txt
├── weibo/dataset.txt
└── aps/dataset.txt
```

The datasets are available from:

- [Twitter](https://drive.google.com/file/d/1dGdIzyFiRVBsdTek2x5r7s7-fqKrJA_q/view?usp=drive_link)
- [Weibo](https://github.com/CaoQi92/DeepHawkes)
- [APS](https://journals.aps.org/datasets)

Preprocessed files are written to `data/twitter`, `data/weibo`, and `data/aps`.

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{zhou2027casce,
  title={{CasCE}: Modeling Event-Controlled Community Evolution for Information Popularity Prediction},
  author={Yukun Zhou and Dajiang Liu and Fei Hao and Tianjin Huang and Jiaxing Shang},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```
