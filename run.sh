# Twitter - 1 day
python train.py --data=twitter --observation_time=86400 --prediction_time=1296000

# Twitter - 2 days
python train.py --data=twitter --observation_time=172800 --prediction_time=1296000 --koopman_num_operators=2

# APS - 3 years
python train.py --data=aps --observation_time=1095 --prediction_time=7305 --future_steps=6 --koopman_num_operators=1 --lr=0.0005 --aux_loss_weight=0.01 --future_cumulative_loss_weight=0.10 --community_growth_pack_weight=0.03

# APS - 5 years
python train.py --data=aps --observation_time=1826 --prediction_time=7305 --interval_num=8 --future_steps=6 --koopman_num_operators=6 --lr=0.0005 --future_stage_loss_weight=0.20

# Weibo - 0.5 hour
python train.py --data=weibo --observation_time=1800 --prediction_time=86400 --interval_num=8 --future_steps=6 --community_state_dim=96 --koopman_num_operators=2 --lr=0.0005 --future_stage_loss_weight=0.20 --future_cumulative_loss_weight=0.0 --virtual_community_growth_positive_weight=3.0 --community_ode_solver=manual_rk4

# Weibo - 1 hour
python train.py --data=weibo --observation_time=3600 --prediction_time=86400 --interval_num=20 --future_steps=6 --koopman_num_operators=2 --lr=0.0005 --future_stage_loss_weight=0.20 --future_cumulative_loss_weight=0.0 --virtual_community_growth_positive_weight=3.0 --community_ode_solver=manual_rk4
