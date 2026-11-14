#!/usr/bin/env bash
# Historical completed command log; do not execute against existing run directories.
exit 0

# baseline512_eager: charged 377.726355827s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name baseline512_eager --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 512 --wm-trainer.batch-size 256 --policy-trainer.batch-size 512 --policy-trainer.horizon 32 --policy-trainer.critic-lr 2e-5 --schedule.max-hours 0.08

# eval_baseline512: charged 21.392805627s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/baseline512_eager/hoi_0000300.pt --output logs/hoi_autoresearch_20261114/eval_baseline512

# optimized512_eager: charged 346.061530566s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name optimized512_eager --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 512 --wm-trainer.batch-size 256 --policy-trainer.batch-size 512 --policy-trainer.horizon 32 --policy-trainer.critic-lr 2e-5 --schedule.max-hours 0.08

# eval_optimized512: charged 17.317536465s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/optimized512_eager/hoi_0000350.pt --output logs/hoi_autoresearch_20261114/eval_optimized512 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# compile_cuda_parity_v1: charged 271.936097557s, child exit 1, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=4 MUJOCO_GL=egl P7_POLICY_EVIDENCE_DIR=docs/hoi/force_contact/p7/autoresearch_20261114/compiled .venv/bin/python -m pytest -q tests/hoi/test_hoi_policy_parity.py -k 'cuda and fp32' --basetemp /tmp/smhoi_compile_dynamic_v1 -p no:cacheprovider --junitxml=docs/hoi/force_contact/p7/autoresearch_20261114/compile_cuda_parity_v1.xml

# eval_contact512: charged 19.362725828s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/optimized512_eager/hoi_0000350.pt --output logs/hoi_autoresearch_20261114/eval_contact512 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# sustained2048_eager: charged 518.295720642s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name sustained2048_eager --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 2048 --wm-trainer.batch-size 1024 --policy-trainer.batch-size 2048 --policy-trainer.horizon 32 --policy-trainer.critic-lr 2e-5 --schedule.checkpoint-interval 1000 --schedule.max-hours 1

# eval_sustained2048: charged 17.323469227s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/sustained2048_eager/hoi_0000447.pt --output logs/hoi_autoresearch_20261114/eval_sustained2048 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# value_sustained2048: charged 11.203662449s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_value_feedback.py --checkpoint logs/hoi_autoresearch_20261114/sustained2048_eager/hoi_0000447.pt --output logs/hoi_autoresearch_20261114/value_sustained2048

# gpu_lifecycle_v2: charged 21.413703507s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m pytest -q tests/hoi/test_training_stop.py tests/hoi/test_training_integration.py tests/hoi/test_training_robot_regression.py tests/hoi/test_training_performance.py -p no:cacheprovider --basetemp /tmp/smhoi_gpu_lifecycle_v2 --junitxml=docs/hoi/force_contact/p7/autoresearch_20261114/gpu_lifecycle_v2.xml

# candidate4096_h16: charged 731.997812734s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name candidate4096_h16 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 1e-4 --policy-trainer.critic-lr 2e-6 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_h16_1000: charged 20.386441826s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/candidate4096_h16/hoi_0001000.pt --output logs/hoi_autoresearch_20261114/eval_h16_1000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# wm_compile_real_v1: charged 44.782062442s, child exit 1, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=4 MUJOCO_GL=egl .venv/bin/python scripts/hoi/validate_wm_compile.py --checkpoint logs/hoi_autoresearch_20261114/candidate4096_h16/hoi_0001000.pt --output logs/hoi_autoresearch_20261114/wm_compile_real_v1

# wm_compile_real_v2: charged 15.285203546s, child exit 1, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=4 MUJOCO_GL=egl .venv/bin/python scripts/hoi/validate_wm_compile.py --checkpoint logs/hoi_autoresearch_20261114/candidate4096_h16/hoi_0001000.pt --output logs/hoi_autoresearch_20261114/wm_compile_real_v2

# candidate4096_h16_resume1: charged 972.230307885s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name candidate4096_h16_resume1 --resume logs/hoi_autoresearch_20261114/candidate4096_h16/hoi_0001009.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 1e-4 --policy-trainer.critic-lr 2e-6 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_h16_2000: charged 22.420114647s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/candidate4096_h16_resume1/hoi_0002000.pt --output logs/hoi_autoresearch_20261114/eval_h16_2000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# candidate4096_h16_resume2: charged 529.455951276s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name candidate4096_h16_resume2 --resume logs/hoi_autoresearch_20261114/candidate4096_h16_resume1/hoi_0002006.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 1e-4 --policy-trainer.critic-lr 2e-6 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_h16_2542: charged 14.264186941s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/candidate4096_h16_resume2/hoi_0002542.pt --output logs/hoi_autoresearch_20261114/eval_h16_2542 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# value_h16_2542: charged 12.213819596s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_value_feedback.py --checkpoint logs/hoi_autoresearch_20261114/candidate4096_h16_resume2/hoi_0002542.pt --output logs/hoi_autoresearch_20261114/value_h16_2542

# balanced4096_h16: charged 698.329937477s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name balanced4096_h16 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_balanced_1000: charged 27.504226329s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16/hoi_0001000.pt --output logs/hoi_autoresearch_20261114/eval_balanced_1000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# balanced4096_h16_resume1: charged 1035.325904127s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name balanced4096_h16_resume1 --resume logs/hoi_autoresearch_20261114/balanced4096_h16/hoi_0001022.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_balanced_2000: charged 27.485176997s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume1/hoi_0002000.pt --output logs/hoi_autoresearch_20261114/eval_balanced_2000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# balanced4096_h16_resume2: charged 1894.463875379s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name balanced4096_h16_resume2 --resume logs/hoi_autoresearch_20261114/balanced4096_h16_resume1/hoi_0002069.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_balanced_4000: charged 27.475785917s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume2/hoi_0004000.pt --output logs/hoi_autoresearch_20261114/eval_balanced_4000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# balanced4096_h16_resume3: charged 144.504173994s, child exit None, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name balanced4096_h16_resume3 --resume logs/hoi_autoresearch_20261114/balanced4096_h16_resume2/hoi_0004017.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# balanced4096_h16_resume4: charged 1823.469808551s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name balanced4096_h16_resume4 --resume logs/hoi_autoresearch_20261114/balanced4096_h16_resume3/hoi_0004147.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_balanced_6000: charged 20.360461620s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume4/hoi_0006000.pt --output logs/hoi_autoresearch_20261114/eval_balanced_6000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# value_balanced_6000: charged 12.227763859s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_value_feedback.py --checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume4/hoi_0006000.pt --output logs/hoi_autoresearch_20261114/value_balanced_6000

# uniform4096_h16: charged 700.356328635s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name uniform4096_h16 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --env.sampling-mode uniform --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_uniform_1000: charged 20.361169479s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/uniform4096_h16/hoi_0001000.pt --output logs/hoi_autoresearch_20261114/eval_uniform_1000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# uniform4096_h16_resume1: charged 992.537762932s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name uniform4096_h16_resume1 --resume logs/hoi_autoresearch_20261114/uniform4096_h16/hoi_0001022.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --env.sampling-mode uniform --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_uniform_2000: charged 27.472840524s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/uniform4096_h16_resume1/hoi_0002000.pt --output logs/hoi_autoresearch_20261114/eval_uniform_2000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# action_uniform_2000_v1: charged 17.312550228s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/validate_action_response.py --checkpoint logs/hoi_autoresearch_20261114/uniform4096_h16_resume1/hoi_0002000.pt --output logs/hoi_autoresearch_20261114/action_uniform_2000_v1

# action_uniform_2000_v2: charged 17.323175281s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/validate_action_response.py --checkpoint logs/hoi_autoresearch_20261114/uniform4096_h16_resume1/hoi_0002000.pt --output logs/hoi_autoresearch_20261114/action_uniform_2000_v2

# uniform_noise02_h16: charged 704.426229582s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name uniform_noise02_h16 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --env.sampling-mode uniform --env.action-noise-std 0.2 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_noise02_1000: charged 20.355415888s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/uniform_noise02_h16/hoi_0001000.pt --output logs/hoi_autoresearch_20261114/eval_noise02_1000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# fixed_response_uniform_2000: charged 8.160176019s, child exit 1, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/fixed_action_response.py evaluate --checkpoint logs/hoi_autoresearch_20261114/uniform4096_h16_resume1/hoi_0002000.pt --data logs/hoi_autoresearch_20261114/fixed_action_response_v1.pt --output logs/hoi_autoresearch_20261114/fixed_response_uniform_2000

# uniform_noise02_h16_resume1: charged 226.922660828s, child exit None, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name uniform_noise02_h16_resume1 --resume logs/hoi_autoresearch_20261114/uniform_noise02_h16/hoi_0001032.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --env.sampling-mode uniform --env.action-noise-std 0.2 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# uniform_noise02_h16_resume2: charged 878.075799814s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name uniform_noise02_h16_resume2 --resume logs/hoi_autoresearch_20261114/uniform_noise02_h16_resume1/hoi_0001217.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --env.sampling-mode uniform --env.action-noise-std 0.2 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_noise02_2000: charged 21.395688656s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/uniform_noise02_h16_resume2/hoi_0002000.pt --output logs/hoi_autoresearch_20261114/eval_noise02_2000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# original_robot_in_hoi_v1: charged 36.681058603s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_robot_actor_in_hoi.py --robot-checkpoint /home/han/pyx/SuperMimic-Reproduced/logs/hdmi_robot_only/ckpt_0012000.pt --hoi-checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume4/hoi_0006000.pt --output logs/hoi_autoresearch_20261114/original_robot_in_hoi_v1

# wm_response_reproduction_v1: charged 9.196875451s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_wm_reproduction.py --checkpoint logs/hoi_autoresearch_20261114/uniform4096_h16_resume1/hoi_0002000.pt --data logs/hoi_autoresearch_20261114/fixed_action_response_v1.pt --output logs/hoi_autoresearch_20261114/wm_response_reproduction_v1

# original_robot_in_hoi_v2: charged 45.812935559s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_robot_actor_in_hoi.py --robot-checkpoint /home/han/pyx/SuperMimic-Reproduced/logs/hdmi_robot_only/ckpt_0012000.pt --hoi-checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume4/hoi_0006000.pt --output logs/hoi_autoresearch_20261114/original_robot_in_hoi_v2

# originalrates4096_h16: charged 1352.056258419s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name originalrates4096_h16 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-4 --policy-trainer.critic-lr 2e-4 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_originalrates_1000: charged 21.390576216s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/originalrates4096_h16/hoi_0001000.pt --output logs/hoi_autoresearch_20261114/eval_originalrates_1000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# gradient_balanced_6000_v1: charged 20.393386321s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_actor_gradient_sources.py --checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume4/hoi_0006000.pt --output logs/hoi_autoresearch_20261114/gradient_balanced_6000_v1 --batch-size 256 --seed 2026

# original_robot4k_in_hoi_v1: charged 45.838646583s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_robot_actor_in_hoi.py --robot-checkpoint /home/han/pyx/SuperMimic-Reproduced/logs/hdmi_robot_only/ckpt_0004000.pt --hoi-checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume4/hoi_0006000.pt --output logs/hoi_autoresearch_20261114/original_robot4k_in_hoi_v1

# originalrates4096_h16_resume1: charged 3178.148008391s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name originalrates4096_h16_resume1 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-4 --policy-trainer.critic-lr 2e-4 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3 --resume logs/hoi_autoresearch_20261114/originalrates4096_h16/hoi_0001562.pt

# eval_originalrates_2000: charged 43.783147804s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/originalrates4096_h16_resume1/hoi_0002000.pt --output logs/hoi_autoresearch_20261114/eval_originalrates_2000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt --value-calibration

# eval_originalrates_4000: charged 42.740488835s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/originalrates4096_h16_resume1/hoi_0004000.pt --output logs/hoi_autoresearch_20261114/eval_originalrates_4000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt --value-calibration

# eval_originalrates_4500: charged 92.608922366s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/originalrates4096_h16_resume1/hoi_0004500.pt --output logs/hoi_autoresearch_20261114/eval_originalrates_4500 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt --value-calibration

# gradient_originalrates_4500_v2: charged 21.407491572s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_actor_gradient_sources.py --checkpoint logs/hoi_autoresearch_20261114/originalrates4096_h16_resume1/hoi_0004500.pt --output logs/hoi_autoresearch_20261114/gradient_originalrates_4500_v2

# gradient_balanced_6000_v2: charged 20.372911521s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_actor_gradient_sources.py --checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume4/hoi_0006000.pt --output logs/hoi_autoresearch_20261114/gradient_balanced_6000_v2

# gradient_originalrates_4500_seed2027: charged 20.392891192s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_actor_gradient_sources.py --checkpoint logs/hoi_autoresearch_20261114/originalrates4096_h16_resume1/hoi_0004500.pt --output logs/hoi_autoresearch_20261114/gradient_originalrates_4500_seed2027 --seed 2027

# action_originalrates_4500: charged 19.387821154s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/validate_action_response.py --checkpoint logs/hoi_autoresearch_20261114/originalrates4096_h16_resume1/hoi_0004500.pt --output logs/hoi_autoresearch_20261114/action_originalrates_4500

# resume_originalrates_4500: charged 17.334537588s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/validate_resume_state.py --checkpoint logs/hoi_autoresearch_20261114/originalrates4096_h16_resume1/hoi_0004500.pt --output logs/hoi_autoresearch_20261114/resume_originalrates_4500

# originalrates4096_h16_resume2: charged 1676.159139905s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name originalrates4096_h16_resume2 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-4 --policy-trainer.critic-lr 2e-4 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3 --resume logs/hoi_autoresearch_20261114/originalrates4096_h16_resume1/hoi_0004500.pt

# eval_originalrates_6000: charged 113.954443842s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/originalrates4096_h16_resume2/hoi_0006000.pt --output logs/hoi_autoresearch_20261114/eval_originalrates_6000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt --value-calibration

# gradient_originalrates_6000_terms: charged 25.484017438s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_actor_gradient_sources.py --checkpoint logs/hoi_autoresearch_20261114/originalrates4096_h16_resume2/hoi_0006000.pt --output logs/hoi_autoresearch_20261114/gradient_originalrates_6000_terms --robot-subterms

# readme_originalrates_gpu: charged 7.149396165s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m pytest -q tests/hoi/test_readme_hoi.py --basetemp /tmp/smhoi_readme_originalrates_final -p no:cacheprovider --junitxml=docs/hoi/force_contact/p7/autoresearch_20261114/readme_originalrates_gpu.xml

# originalrates4096_h16_final: charged 1092.677696084s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name originalrates4096_h16_final --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-4 --policy-trainer.critic-lr 2e-4 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3 --resume logs/hoi_autoresearch_20261114/originalrates4096_h16_resume2/hoi_0006000.pt

# eval_originalrates_final: charged 120.072894938s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/originalrates4096_h16_final/hoi_0007000.pt --output logs/hoi_autoresearch_20261114/eval_originalrates_final --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt --value-calibration

# eval_originalrates_final_repeat: charged 118.123632602s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/originalrates4096_h16_final/hoi_0007000.pt --output logs/hoi_autoresearch_20261114/eval_originalrates_final_repeat --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt --value-calibration

# resume_originalrates_final: charged 17.340574961s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/validate_resume_state.py --checkpoint logs/hoi_autoresearch_20261114/originalrates4096_h16_final/hoi_0007000.pt --output logs/hoi_autoresearch_20261114/resume_originalrates_final

# action_originalrates_final: charged 18.360831557s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/validate_action_response.py --checkpoint logs/hoi_autoresearch_20261114/originalrates4096_h16_final/hoi_0007000.pt --output logs/hoi_autoresearch_20261114/action_originalrates_final
