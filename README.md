## Less is More: an Attention-free Sequence Prediction Modeling for Offline Embodied Learning.
This repository contains the official PyTorch implementation of Decision HiFormer. The paper is accepted at NeurIPS 2025.

## Instructions
### Installation and Dataset
Please refer to the [Decision Transformer](https://github.com/kzl/decision-transformer) for installation instructions.

### Running 
To train the Decision HiFormer model on the D4RL dataset, run the following command:
```bash
./gym.sh
```
### Code 

[//]: # (The Decision HiFormer code is in the `gym/models/`.)
See `gym/models/decision_poolformer_cnn.py" for the implementation of Decision HiFormer.
The code is based on the Decision ConvFormer and Decision Transformer codebase.


## Ackownledgements
Our Decision HiFormer code is based on [Decision Transformer](https://github.com/kzl/decision-transformer) and 
[Decision ConvFormer](https://github.com/beanie00/Decision-ConvFormer).




## Citation
```bibtex
@InProceedings{huang2025decisionhiformer,
  author    = {Wei Huang and Jianshu Zhang and Leiyu Wang and Heyue Li and Luoyi Fan and Yichen Zhu and Nanyang Ye and Qinying Gu},
  title     = {Less is More: an Attention-free Sequence Prediction Modeling for Offline Embodied Learning},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2025},
}
```


