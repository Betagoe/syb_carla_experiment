所有实验文件的修改均位于服务器的/zyb/syb_carla_garage/team_code目录下（这里为了便于比较，进行了二级目录的整理），对于所有实验：
1 experimentx_xx_train_1st_stage 和 experimentx_xx_train_2nd_stage 是两阶段的启动脚本，仅修改了路径
2 model.py 只进行了重命名，仅仅是确保引用正确

对于fb实验：
1 ability_data.py 在原版tf++的基础上，加入一个根据能力导入数据集的功能，根据config.py的selected_ability来导入部分对应能力的数据集进行训练
2 其他文件应该没有任何修改

对于er实验：
1 ability_data.py 与fb完全相同
2 config.py 维护一个已学习能力的列表，并在每个能力学习结束后手动添加
3 train.py 导入了config.py中的已学习能力列表，并实现了一个记忆缩放的功能：固定缩放池为er_buffer_capacity_ratio = 0.2，然后将这个池的容量平均分给er_learned_abilities的能力

对于ewc实验
1 ability_data.py 与fb完全相同
2 config.py 维护一个已学习能力的列表，并在每个能力学习结束后手动添加；添加了ewc的fisher信息保存路径：/zyb/syb_carla_garage/experiment_data/ewc_para/ewc_state.pt；ewc损失经过调参后大致为总损失的10%-25%
3 train.py 导入了config.py中的已学习能力列表，并在训练前将ewc_state.pt文件加载到模型中，在训练结束后更新ewc_state.pt文件并写回原位置。
4 ewc_state.pt 中保存了一个字典，包含了每个已学习能力的fisher信息和参数快照

对于packnet实验
1 ability_data.py 与fb完全相同
2 config.py 维护一个已学习能力的列表，并在每个能力学习结束后手动添加；
3 train_1st_stage.sh加入了packnet掩码文件路径：/zyb/syb_carla_garage/experiment_data/experiment_4/packnet_mask.pt；添加了packnet的剪枝参数：packnet_prune_ratio = 0.5 和剪枝前后的训练轮数：packnet_prune_epoch = 30 和 packnet_finetune_epoch = 31
4 train.py 导入了config.py中的已学习能力列表，并在训练前将packnet_mask.pt文件加载到模型中，在训练结束后更新packnet_mask.pt文件并写回原位置；在训练剪枝时，将可训练参数的绝对值从大到小排序，剪掉绝对值最小的部分参数，并将对应位置的掩码值设为0；在剪枝后微调时，冻结掩码值为0的位置的参数，仅更新掩码值为1的位置的参数。
4 packnet_mask.pt 中保存了一个字典，包含了每个已学习能力的掩码信息