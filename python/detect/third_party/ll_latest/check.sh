conda activate minicpm

tensorboard --logdir_spec \
v2_nirn_bz2_half_per_channel_old_loss:/home/qw/.pip3_/ll/runs/exp_v:2_norm:irn_bz:2_halfperchannel_old_loss_20260307_173412/tb_logs,\
v2_nirn_bz2_half_per_channel_old_loss_compare:/home/qw/.pip3_/ll/runs/exp_v:2_norm:irn_bz:2_halfperchannel_old_loss_compr_20260307_203140/tb_logs,\
v2_nirn_bz2_75_old_loss:/home/qw/.pip3_/ll/runs/exp_v:2_norm:irn_bz:2_0.75_old_loss_20260307_204645/tb_logs,\
v3.1_nrin_bz2:/home/qw/.pip3_/ll/runs/exp_v:3.1_norm:irn_bz:2_20260307_231750/tb_logs,\
v2_nrin_bz2_closs:/home/qw/.pip3_/ll/runs/exp_v:2_norm:irn_bz:2_closs_20260307_232236/tb_logs,\
v3.1_nrin_bz2_noskip:/home/qw/.pip3_/ll/runs/exp_v:3.1_norm:irn_bz:2_20260307_235332/tb_logs