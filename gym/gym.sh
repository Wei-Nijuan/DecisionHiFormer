#!/bin/bash
python -u experiment.py \
--model_type="dp" \
--num_eval_episodes=10 \
--pool_size=2 \
--encoder_type="cnn" \
--encoder_have_cnn
