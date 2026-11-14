#!/usr/bin/env bash
# Historical completed command log; does not launch training.
# Runnable candidate: configs/hoi/refined_full.sh
exit 0

# baseline512_eager: charged 377.726356s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name baseline512_eager --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 512 --wm-trainer.batch-size 256 --policy-trainer.batch-size 512 --policy-trainer.horizon 32 --policy-trainer.critic-lr 2e-5 --schedule.max-hours 0.08

# eval_baseline512: charged 21.392806s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/baseline512_eager/hoi_0000300.pt --output logs/hoi_autoresearch_20261114/eval_baseline512

# optimized512_eager: charged 346.061531s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name optimized512_eager --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 512 --wm-trainer.batch-size 256 --policy-trainer.batch-size 512 --policy-trainer.horizon 32 --policy-trainer.critic-lr 2e-5 --schedule.max-hours 0.08

# eval_optimized512: charged 17.317536s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/optimized512_eager/hoi_0000350.pt --output logs/hoi_autoresearch_20261114/eval_optimized512 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# compile_cuda_parity_v1: charged 271.936098s, child exit 1, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=4 MUJOCO_GL=egl P7_POLICY_EVIDENCE_DIR=docs/hoi/force_contact/p7/autoresearch_20261114/compiled .venv/bin/python -m pytest -q tests/hoi/test_hoi_policy_parity.py -k 'cuda and fp32' --basetemp /tmp/smhoi_compile_dynamic_v1 -p no:cacheprovider --junitxml=docs/hoi/force_contact/p7/autoresearch_20261114/compile_cuda_parity_v1.xml

# eval_contact512: charged 19.362726s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/optimized512_eager/hoi_0000350.pt --output logs/hoi_autoresearch_20261114/eval_contact512 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# sustained2048_eager: charged 518.295721s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name sustained2048_eager --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 2048 --wm-trainer.batch-size 1024 --policy-trainer.batch-size 2048 --policy-trainer.horizon 32 --policy-trainer.critic-lr 2e-5 --schedule.checkpoint-interval 1000 --schedule.max-hours 1

# eval_sustained2048: charged 17.323469s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/sustained2048_eager/hoi_0000447.pt --output logs/hoi_autoresearch_20261114/eval_sustained2048 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# value_sustained2048: charged 11.203662s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_value_feedback.py --checkpoint logs/hoi_autoresearch_20261114/sustained2048_eager/hoi_0000447.pt --output logs/hoi_autoresearch_20261114/value_sustained2048

# gpu_lifecycle_v2: charged 21.413704s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m pytest -q tests/hoi/test_training_stop.py tests/hoi/test_training_integration.py tests/hoi/test_training_robot_regression.py tests/hoi/test_training_performance.py -p no:cacheprovider --basetemp /tmp/smhoi_gpu_lifecycle_v2 --junitxml=docs/hoi/force_contact/p7/autoresearch_20261114/gpu_lifecycle_v2.xml

# candidate4096_h16: charged 731.997813s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name candidate4096_h16 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 1e-4 --policy-trainer.critic-lr 2e-6 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_h16_1000: charged 20.386442s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/candidate4096_h16/hoi_0001000.pt --output logs/hoi_autoresearch_20261114/eval_h16_1000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# wm_compile_real_v1: charged 44.782062s, child exit 1, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=4 MUJOCO_GL=egl .venv/bin/python scripts/hoi/validate_wm_compile.py --checkpoint logs/hoi_autoresearch_20261114/candidate4096_h16/hoi_0001000.pt --output logs/hoi_autoresearch_20261114/wm_compile_real_v1

# wm_compile_real_v2: charged 15.285204s, child exit 1, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=4 MUJOCO_GL=egl .venv/bin/python scripts/hoi/validate_wm_compile.py --checkpoint logs/hoi_autoresearch_20261114/candidate4096_h16/hoi_0001000.pt --output logs/hoi_autoresearch_20261114/wm_compile_real_v2

# candidate4096_h16_resume1: charged 972.230308s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name candidate4096_h16_resume1 --resume logs/hoi_autoresearch_20261114/candidate4096_h16/hoi_0001009.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 1e-4 --policy-trainer.critic-lr 2e-6 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_h16_2000: charged 22.420115s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/candidate4096_h16_resume1/hoi_0002000.pt --output logs/hoi_autoresearch_20261114/eval_h16_2000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# candidate4096_h16_resume2: charged 529.455951s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name candidate4096_h16_resume2 --resume logs/hoi_autoresearch_20261114/candidate4096_h16_resume1/hoi_0002006.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 1e-4 --policy-trainer.critic-lr 2e-6 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_h16_2542: charged 14.264187s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/candidate4096_h16_resume2/hoi_0002542.pt --output logs/hoi_autoresearch_20261114/eval_h16_2542 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# value_h16_2542: charged 12.213820s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_value_feedback.py --checkpoint logs/hoi_autoresearch_20261114/candidate4096_h16_resume2/hoi_0002542.pt --output logs/hoi_autoresearch_20261114/value_h16_2542

# balanced4096_h16: charged 698.329937s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name balanced4096_h16 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_balanced_1000: charged 27.504226s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16/hoi_0001000.pt --output logs/hoi_autoresearch_20261114/eval_balanced_1000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# balanced4096_h16_resume1: charged 1035.325904s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name balanced4096_h16_resume1 --resume logs/hoi_autoresearch_20261114/balanced4096_h16/hoi_0001022.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_balanced_2000: charged 27.485177s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume1/hoi_0002000.pt --output logs/hoi_autoresearch_20261114/eval_balanced_2000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# balanced4096_h16_resume2: charged 1894.463875s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name balanced4096_h16_resume2 --resume logs/hoi_autoresearch_20261114/balanced4096_h16_resume1/hoi_0002069.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_balanced_4000: charged 27.475786s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume2/hoi_0004000.pt --output logs/hoi_autoresearch_20261114/eval_balanced_4000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# balanced4096_h16_resume3: charged 144.504174s, child exit None, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name balanced4096_h16_resume3 --resume logs/hoi_autoresearch_20261114/balanced4096_h16_resume2/hoi_0004017.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# balanced4096_h16_resume4: charged 1823.469809s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name balanced4096_h16_resume4 --resume logs/hoi_autoresearch_20261114/balanced4096_h16_resume3/hoi_0004147.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_balanced_6000: charged 20.360462s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume4/hoi_0006000.pt --output logs/hoi_autoresearch_20261114/eval_balanced_6000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# value_balanced_6000: charged 12.227764s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_value_feedback.py --checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume4/hoi_0006000.pt --output logs/hoi_autoresearch_20261114/value_balanced_6000

# uniform4096_h16: charged 700.356329s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name uniform4096_h16 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --env.sampling-mode uniform --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_uniform_1000: charged 20.361169s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/uniform4096_h16/hoi_0001000.pt --output logs/hoi_autoresearch_20261114/eval_uniform_1000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# uniform4096_h16_resume1: charged 992.537763s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name uniform4096_h16_resume1 --resume logs/hoi_autoresearch_20261114/uniform4096_h16/hoi_0001022.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --env.sampling-mode uniform --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_uniform_2000: charged 27.472841s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/uniform4096_h16_resume1/hoi_0002000.pt --output logs/hoi_autoresearch_20261114/eval_uniform_2000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# action_uniform_2000_v1: charged 17.312550s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/validate_action_response.py --checkpoint logs/hoi_autoresearch_20261114/uniform4096_h16_resume1/hoi_0002000.pt --output logs/hoi_autoresearch_20261114/action_uniform_2000_v1

# action_uniform_2000_v2: charged 17.323175s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/validate_action_response.py --checkpoint logs/hoi_autoresearch_20261114/uniform4096_h16_resume1/hoi_0002000.pt --output logs/hoi_autoresearch_20261114/action_uniform_2000_v2

# uniform_noise02_h16: charged 704.426230s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name uniform_noise02_h16 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --env.sampling-mode uniform --env.action-noise-std 0.2 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_noise02_1000: charged 20.355416s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/uniform_noise02_h16/hoi_0001000.pt --output logs/hoi_autoresearch_20261114/eval_noise02_1000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# fixed_response_uniform_2000: charged 8.160176s, child exit 1, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/fixed_action_response.py evaluate --checkpoint logs/hoi_autoresearch_20261114/uniform4096_h16_resume1/hoi_0002000.pt --data logs/hoi_autoresearch_20261114/fixed_action_response_v1.pt --output logs/hoi_autoresearch_20261114/fixed_response_uniform_2000

# uniform_noise02_h16_resume1: charged 226.922661s, child exit None, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name uniform_noise02_h16_resume1 --resume logs/hoi_autoresearch_20261114/uniform_noise02_h16/hoi_0001032.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --env.sampling-mode uniform --env.action-noise-std 0.2 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# uniform_noise02_h16_resume2: charged 878.075800s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name uniform_noise02_h16_resume2 --resume logs/hoi_autoresearch_20261114/uniform_noise02_h16_resume1/hoi_0001217.pt --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --env.sampling-mode uniform --env.action-noise-std 0.2 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-5 --policy-trainer.critic-lr 2e-5 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_noise02_2000: charged 21.395689s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/uniform_noise02_h16_resume2/hoi_0002000.pt --output logs/hoi_autoresearch_20261114/eval_noise02_2000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# original_robot_in_hoi_v1: charged 36.681059s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_robot_actor_in_hoi.py --robot-checkpoint /home/han/pyx/SuperMimic-Reproduced/logs/hdmi_robot_only/ckpt_0012000.pt --hoi-checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume4/hoi_0006000.pt --output logs/hoi_autoresearch_20261114/original_robot_in_hoi_v1

# wm_response_reproduction_v1: charged 9.196875s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_wm_reproduction.py --checkpoint logs/hoi_autoresearch_20261114/uniform4096_h16_resume1/hoi_0002000.pt --data logs/hoi_autoresearch_20261114/fixed_action_response_v1.pt --output logs/hoi_autoresearch_20261114/wm_response_reproduction_v1

# original_robot_in_hoi_v2: charged 45.812936s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_robot_actor_in_hoi.py --robot-checkpoint /home/han/pyx/SuperMimic-Reproduced/logs/hdmi_robot_only/ckpt_0012000.pt --hoi-checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume4/hoi_0006000.pt --output logs/hoi_autoresearch_20261114/original_robot_in_hoi_v2

# originalrates4096_h16: charged 1352.056258s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m supermimic.hoi.train --log-root logs/hoi_autoresearch_20261114 --run-name originalrates4096_h16 --reference outputs/hoi/asset_audit/part_b/reference_refined/reference_refined.npz --env.num-envs 4096 --wm-trainer.batch-size 2048 --policy-trainer.batch-size 4096 --policy-trainer.horizon 16 --policy-trainer.lr 2e-4 --policy-trainer.critic-lr 2e-4 --startup.wm-only-updates 200 --schedule.checkpoint-interval 1000 --schedule.max-hours 3

# eval_originalrates_1000: charged 21.390576s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/evaluate_suite.py --checkpoint logs/hoi_autoresearch_20261114/originalrates4096_h16/hoi_0001000.pt --output logs/hoi_autoresearch_20261114/eval_originalrates_1000 --fixed-data logs/hoi_autoresearch_20261114/eval_baseline512/trajectories.pt

# gradient_balanced_6000_v1: charged 20.393386s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_actor_gradient_sources.py --checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume4/hoi_0006000.pt --output logs/hoi_autoresearch_20261114/gradient_balanced_6000_v1 --batch-size 256 --seed 2026

# original_robot4k_in_hoi_v1: charged 45.838647s, child exit 0, timed_out=False
env -u PYTHONPATH OMP_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python scripts/hoi/diagnose_robot_actor_in_hoi.py --robot-checkpoint /home/han/pyx/SuperMimic-Reproduced/logs/hdmi_robot_only/ckpt_0004000.pt --hoi-checkpoint logs/hoi_autoresearch_20261114/balanced4096_h16_resume4/hoi_0006000.pt --output logs/hoi_autoresearch_20261114/original_robot4k_in_hoi_v1
