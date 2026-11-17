# V4修正组+250中期实测

绝对Actor2534；真实回放804/839步，在return阶段robot_failure，任务与tracking均失败。已走过轨迹的Root mean/p95=20.09/88.24cm，Box mean/p95=4.70/13.64cm，停止时Box误差4.86cm；双手召回97.93%。最终placement字段为None，不能把提前停止时的Box误差当成完成839步后的放置成功。详见[原始评估](bounded/actor_0002534_seed0/evaluation.json)。

同更新位置control跑完839步但放置失败，Box mean21.24cm、最终59.19cm，Root mean11.23cm。两条平均误差的分母分别为804和839，不能忽略未完成末段；本轮修正虽显示Box位置局部改善，却伴随Robot提前失败，不构成整体通过。control的+500曾恢复任务成功，因此继续预登记的+500与最终3名义/validation00评估，再作配对判断。

两支实际配置的唯一学习字段差异为stability.finite_horizon_value_bound；其他差异仅run_name和解压临时文件路径，两份完整源状态SHA均为741d1866809b4384c2ca1bea026b4075d47fce2263fd7d47a6d57593cd251ad7。归档故障没有引入学习配置变化。尚无新best。
