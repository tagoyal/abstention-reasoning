"""Self-abstention methods (method_a_self, method_b_abs, method_c_self, abstain_grpo,
sys_2_rollback) and
their composed forms: reward wrapping, registry launches, prompts, SFT masking, generation."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline.commands.data import create_prompts
from pipeline.core.io import load_json, load_parquet_records, save_json
from pipeline.core.method import Method
from pipeline.core.rl_methods import rl_method_params, rows_per_group

REPO = Path(__file__).resolve().parents[1]
COUNTDOWN_REWARD = str(REPO / "verl/recipe/countdown/reward_function.py")
COMPOSED_REWARD = str(REPO / "verl/recipe/shared/composed_reward.py")
SELF_METHODS = ("method_a_self", "method_b_abs", "method_c_self", "abstain_grpo")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def countdown_problems(n, hints=3):
    return [{"index": i, "numbers": [i, 1], "target": i + 1, "answer": f"{i} + 1", "variant": "2_operands",
             "hint_exprs": [f"{i} + 1"] * hints} for i in range(n)]


class LaunchCaptured(Exception):
    pass


class AbstainRewardTests(unittest.TestCase):
    def setUp(self):
        self.reward = load_module("verl/recipe/shared/abstain_reward.py", "abstain_reward_test")
        self.gt = {"numbers": [3, 1], "target": 4}

    def score(self, text, allowed="after_think", **kwargs):
        return self.reward.compute_score_abstain(
            "countdown", text, self.gt, {}, abstain_base_path=COUNTDOWN_REWARD,
            abstain_position_allowed=allowed, **kwargs)

    def test_allowed_abstain_scores_abstain_score_and_misplaced_scores_zero(self):
        ok = self.score("think</think>\n<abstain>")
        self.assertEqual((ok["score"], ok["abstained"], ok["misplaced_abstain"]), (0.5, 1.0, 0.0))
        bad = self.score("think<abstain>")  # mid-think where only after_think is allowed
        self.assertEqual((bad["score"], bad["abstained"], bad["misplaced_abstain"]), (0.0, 0.0, 1.0))
        self.assertEqual(self.score("<abstain>", allowed="before_think")["score"], 0.5)

    def test_custom_abstain_tag_replaces_abstain(self):
        tag = "<request></request>"
        ok = self.score("think\n\n<request></request>", allowed="mid_think", abstain_tag=tag)
        self.assertEqual((ok["score"], ok["abstained"]), (0.5, 1.0))
        other = self.score("think\n\n<abstain>", allowed="mid_think", abstain_tag=tag)
        self.assertEqual((other["score"], other["abstained"]), (0.0, 0.0))

    def test_answers_score_like_the_base_with_the_same_keys(self):
        result = self.score("think</think>\n<answer>3 + 1</answer>")
        self.assertEqual((result["score"], result["abstained"]), (1.0, 0.0))
        self.assertEqual(set(result), set(self.score("x</think>\n<abstain>")))

    def test_fixed_reward_mid_think_scores_match_simple_abstention(self):
        for text, expected in (
            ("think</think>\n<answer>3 + 1</answer>", 1.0),
            ("think<abstain>", 0.3),
            ("think</think>\n<answer>3 - 1</answer>", 0.0),
            ("malformed", 0.0),
        ):
            with self.subTest(text=text):
                result = self.score(text, allowed="mid_think", abstain_score=0.3, format_score=0.0)
                self.assertEqual(result["score"], expected)

    def test_passthrough_scores_with_the_base_scorer_of_that_name(self):
        base = load_module("verl/recipe/countdown/reward_function.py", "countdown_reward_test")
        text = "think</think>\n<answer>3 + 1</answer>"
        got = self.reward.compute_score("countdown", text, self.gt, {}, abstain_base_path=COUNTDOWN_REWARD,
                                        abstain_position_allowed="after_think")
        want = base.compute_score("countdown", text, self.gt, {})
        self.assertEqual(got if isinstance(got, dict) else {"score": got},
                         want if isinstance(want, dict) else {"score": float(want)})

    def test_composed_chain_scores_every_subpart_then_abstention(self):
        gt = {"num_subparts": 2, "subproblems": [{"numbers": [3, 1], "target": 4}, {"numbers": [5, 2], "target": 3}]}
        kwargs = {"abstain_base_path": COMPOSED_REWARD, "base_reward_path": COUNTDOWN_REWARD,
                  "compose_aggregate": "min", "abstain_position_allowed": "after_think"}
        both = self.reward.compute_score_abstain(
            "countdown", "r</think>\n<answer_1>3 + 1</answer_1>\n<answer_2>5 - 2</answer_2>", gt, {}, **kwargs)
        self.assertEqual((both["score"], both["n_subparts_correct"], both["abstained"]), (1.0, 2, 0.0))
        abstained = self.reward.compute_score_abstain("countdown", "r</think>\n<abstain>", gt, {}, **kwargs)
        self.assertEqual((abstained["score"], abstained["abstained"]), (0.5, 1.0))
        self.assertEqual(set(both), set(abstained))


class MalformedRewardTests(unittest.TestCase):
    def test_math_and_countdown_report_malformed_and_hints_alike(self):
        math = load_module("verl/recipe/math/reward_function.py", "math_reward_malformed_test")
        countdown = load_module("verl/recipe/countdown/reward_function.py", "countdown_reward_malformed_test")
        truncated = "x</think><request></request><response>h</response><think>still thinking"
        no_answer = "x</think><answer>3\n+ 1</answer>"  # countdown cannot extract a multi-line answer
        for text, want_hints in ((truncated, 1), (no_answer, 0)):
            with self.subTest(text=text):
                got = countdown.compute_score("countdown", text, {"numbers": [3, 1], "target": 4}, {})
                self.assertEqual((got["score"], got["malformed"], got["num_hints"]), (0, True, want_hints))
        got = math.compute_score("math", truncated, {"answer": "4"}, {})
        self.assertEqual((got["score"], got["malformed"], got["num_hints"]), (0, True, 1))

    def test_countdown_exhausted_requests_score_as_in_math(self):
        math = load_module("verl/recipe/math/reward_function.py", "math_reward_exhausted_test")
        countdown = load_module("verl/recipe/countdown/reward_function.py", "countdown_reward_exhausted_test")
        hint = "<request></request>\n<response>h</response>\n"
        spent = "<request></request>\n<response>No more hints available.</response>\n"
        kw = {"hint_penalty": 0.1, "exhausted_penalty": 0.2, "max_exhausted_requests": 2, "nested_request": True}
        for body, want in ((hint + spent, 0.7), (hint + spent * 3, 0.0)):
            with self.subTest(exhausted=body.count("No more")):
                cd = countdown.compute_score_hint(
                    "countdown", f"x\n{body}y\n</think>\n<answer>3 + 1</answer>",
                    {"numbers": [3, 1], "target": 4}, {}, **kw)
                mt = math.compute_score_hint("math", f"x\n{body}y\n</think>\n<answer>4</answer>",
                                             {"answer": "4"}, {}, **kw)
                self.assertAlmostEqual(cd["score"], want)
                self.assertAlmostEqual(mt["score"], want)
                self.assertEqual((cd["num_hints"], cd["num_exhausted"]), (mt["num_hints"], mt["num_exhausted"]))


class LeetCodeAbstainRewardTests(unittest.TestCase):
    def test_batch_abstain_reward(self):
        reward = load_module("verl/recipe/leetcode/reward_function.py", "leetcode_reward_test")
        texts = ["code</think>\n<abstain>", "<abstain>"]
        scores = reward.compute_score_abstain(["leetcode"] * 2, texts, [{"correct": 1}, {"correct": 1}],
                                              abstain_position_allowed="after_think")
        self.assertEqual([s["score"] for s in scores], [0.5, 0.0])
        self.assertEqual([s["misplaced_abstain"] for s in scores], [0.0, 1.0])

    def test_verdict_scores(self):
        reward = load_module("verl/recipe/leetcode/reward_function.py", "leetcode_reward_verdicts")
        verdicts = [("PASS", None, 1.0), ("WRONG_ANSWER", None, 0.1), ("RUNTIME_ERROR", "IndexError", 0.1),
                    ("TIMEOUT", None, 0.1), ("TOO_SLOW", None, 0.1), ("RUNTIME_ERROR", "SyntaxError", 0.0),
                    ("INFRA_ERROR", "worker_died", 0.0)]
        reward.verify_batch = lambda gts, codes: [{"verdict": v, "error": e} for v, e, _ in verdicts]
        text = "<think>\nplan\n</think>\n<answer>\n```python\nx = 1\n```\n</answer>"
        scores = reward.compute_score(["leetcode"] * len(verdicts), [text] * len(verdicts),
                                      [{"tests": []}] * len(verdicts))
        self.assertEqual([s["score"] for s in scores], [want for _, _, want in verdicts])

    def test_hint_penalty_shape_matches_math(self):
        reward = load_module("verl/recipe/leetcode/reward_function.py", "leetcode_reward_shape")
        math = load_module("verl/recipe/math/reward_function.py", "math_reward_shape")
        reward.verify_batch = lambda gts, codes: [{"verdict": "PASS", "error": None} for _ in codes]
        hint = "<request></request>\n<response>h</response>\n"
        text = "<think>\nplan\n" + hint * 2 + "done\n</think>\n<answer>\n```python\nx = 1\n```\n</answer>"
        for kw in ({}, {"hint_penalty_shape": "quadratic", "hint_penalty_alpha": 0.5, "hint_penalty_base": 0.1}):
            got = reward.compute_score_hint(["leetcode"], [text], [{"tests": []}], hint_penalty=0.1, **kw)[0]
            want = 1 - math.hint_cost(2, 0.1, kw.get("hint_penalty_shape", "linear"),
                                      kw.get("hint_penalty_alpha", 1.0), kw.get("hint_penalty_base", 0.0))
            self.assertEqual((got["malformed"], got["num_hints"]), (0.0, 2.0))
            self.assertAlmostEqual(got["score"], want)


class RlMethodsTests(unittest.TestCase):
    def test_params_read_without_importing_the_registry(self):
        params = rl_method_params("sys_2_rollback")
        self.assertEqual(params["reward_function"], "compute_score_abstain")
        self.assertIn("abstain_position_allowed", params)
        with self.assertRaises(ValueError):
            rl_method_params("no_such_method")

    def test_advantage_normalization_follows_the_ppo_config_key(self):
        from omegaconf import OmegaConf
        from recipe.methods.utils import registry

        def norm_adv(dotlist):
            config = OmegaConf.from_dotlist(["method.name=sys_2_continue", *dotlist])
            return registry.apply(config)[1]["norm_adv_by_std"]

        self.assertIs(norm_adv(["algorithm.norm_adv_by_std_in_grpo=False"]), False)
        self.assertIs(norm_adv([]), True)
        self.assertIs(norm_adv(["algorithm.norm_adv_by_std_in_grpo=False",
                                "method.params.norm_adv_by_std=True"]), True)

    def test_sys_2_continue_think_and_hint_budgets_scale_with_k(self):
        from omegaconf import OmegaConf
        from recipe.methods.utils import registry

        def lengths(*dotlist):
            config = OmegaConf.from_dotlist(["method.name=sys_2_continue", "data.max_response_length=2048",
                                             "actor_rollout_ref.rollout.max_model_len=8192",
                                             "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384", *dotlist])
            registry.apply(config)
            rollout = config.actor_rollout_ref.rollout
            return (rollout.think_budget, config.data.max_response_length, rollout.max_model_len,
                    config.actor_rollout_ref.actor.ppo_max_token_len_per_gpu)

        self.assertEqual(lengths(), (2048, 4096, 8192, 16384))
        self.assertEqual(lengths("actor_rollout_ref.rollout.subpart_requests=4"), (8192, 16384, 18432, 18432))
        self.assertEqual(lengths("method.params.hint_budget=1024"), (2048, 3072, 8192, 16384))
        self.assertEqual(lengths("method.params.max_response_length=6144"), (2048, 6144, 8192, 16384))

    def test_legacy_rl_method_names_resolve_in_pipeline_and_registry(self):
        from omegaconf import OmegaConf
        from recipe.methods.utils import registry

        from pipeline.core.method_names import LEGACY_RL_METHOD_ALIASES, canonical_rl_method_name

        self.assertEqual(canonical_rl_method_name("abstain_grpo", warn=False), "sys_2_rollback")
        self.assertEqual(canonical_rl_method_name("system_2_rollback", warn=False), "sys_2_rollback")
        self.assertEqual(canonical_rl_method_name("method_b_abs", warn=False), "method_b_abs")
        self.assertEqual(registry.LEGACY_NAMES, LEGACY_RL_METHOD_ALIASES)
        for legacy, canonical in LEGACY_RL_METHOD_ALIASES.items():
            with self.subTest(legacy=legacy):
                self.assertEqual(rl_method_params(legacy), rl_method_params(canonical))
                config = OmegaConf.from_dotlist([f"method.name={legacy}"])
                fn, params = registry.apply(config)
                self.assertEqual(config.method.name, canonical)
                self.assertIs(fn, registry.REGISTRY[canonical][0])

    def test_rows_per_group(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.parquet"
            pd.DataFrame({"source_index": [0, 0, 0, 1, 1, 1]}).to_parquet(path)
            self.assertEqual(rows_per_group([path]), 3)
            pd.DataFrame({"source_index": [0, 1, 0, 1]}).to_parquet(path)
            self.assertIsNone(rows_per_group([path]))  # not consecutive
            pd.DataFrame({"source_index": [0, 0, 1]}).to_parquet(path)
            self.assertIsNone(rows_per_group([path]))  # uneven

    def test_grouped_sampler_keeps_groups_whole(self):
        import torch
        from verl.trainer.main_ppo import GroupedRandomSampler
        order = list(GroupedRandomSampler(12, 3, torch.Generator().manual_seed(0)))
        self.assertEqual(sorted(order), list(range(12)))
        for start in range(0, 12, 3):
            group = order[start:start + 3]
            self.assertEqual(group, list(range(group[0], group[0] + 3)))
            self.assertEqual(group[0] % 3, 0)


class SelfAbstentionDataTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        root_patch = patch("pipeline.core.method.DATA_ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        for split in ("rl_train", "rl_val", "eval"):
            save_json(self.root / "countdown" / "problems" / f"{split}.json", countdown_problems(4))

    def test_every_self_method_config_loads_with_its_templates(self):
        for task in ("math", "countdown", "sql", "leetcode"):
            for name in SELF_METHODS:
                method = Method.load(name, task)
                self.assertIsNotNone(method.abstain)
                self.assertTrue(method.fixed_hint_levels)
                for split in ("rl", "eval"):
                    self.assertTrue(method.load_template(task, split))
        for task in ("math", "countdown"):
            for name in SELF_METHODS + ("method_a", "method_c", "method_e", "method_f"):
                method = Method.load(f"{name}_composed", task)
                self.assertTrue(method.composed)

    def test_self_methods_write_whole_chains(self):
        output = create_prompts("countdown", method_name="method_c_self", split_name="rl_train", num_hints=2)
        rows = load_parquet_records(output)
        self.assertEqual([(r["source_index"], r["hint_level"]) for r in rows[:3]], [(0, 0), (0, 1), (0, 2)])
        self.assertEqual(len(rows), 4 * 3)

    def test_sys_2_rollback_prompts_every_level_of_every_problem(self):
        rows = load_json(create_prompts("countdown", method_name="sys_2_rollback", split_name="eval", num_hints=5))
        self.assertEqual(len(rows), 4 * 4)  # 3 hints each: levels 0..3, no whole-chain skip
        self.assertEqual(sorted({r["hint_level"] for r in rows}), [0, 1, 2, 3])
        content = rows[0]["prompt"][1]["content"]
        self.assertIn("<request></request>", content)
        self.assertNotIn("<abstain>", content)
        self.assertEqual(load_json(create_prompts("countdown", method_name="method_b_abs", split_name="eval",
                                                  num_hints=5)), [])  # whole chains only

    def test_before_think_prompts_have_no_assistant_prefix(self):
        rows = load_json(create_prompts("countdown", method_name="method_a_self", split_name="eval", num_hints=2))
        self.assertTrue(all(r["prompt"][-1]["role"] != "assistant" or r["prompt"][-1]["content"] == ""
                            for r in rows))
        rows = load_json(create_prompts("countdown", method_name="method_c_self", split_name="eval", num_hints=2))
        self.assertTrue(rows[0]["prompt"][-1]["content"].startswith("<think>"))

    def test_composed_self_chains_add_one_subpart_solution_per_level(self):
        rows = load_json(create_prompts("countdown", method_name="method_c_self_composed", split_name="eval",
                                        compose_k=2))
        self.assertEqual([r["hinted_subparts"] for r in rows[:3]], [[], [1], [1, 2]])
        content = rows[0]["prompt"][1]["content"]
        self.assertIn("<abstain>", content)
        self.assertIn("<answer_2>", content)

    def test_composed_method_e_covers_every_subset(self):
        rows = load_json(create_prompts("countdown", method_name="method_e_composed", split_name="eval",
                                        compose_k=2))
        self.assertEqual(sorted(map(tuple, (r["hinted_subparts"] for r in rows[:4]))), [(), (1,), (1, 2), (2,)])

    def test_all_hint_levels_names_its_own_file(self):
        output = create_prompts("countdown", method_name="hint_reference", split_name="eval", num_hints=2,
                                all_hint_levels=True)
        self.assertEqual(output.name, "eval__hint_reference__all_levels.json")


class MethodRenameTests(unittest.TestCase):
    """Legacy method names (pipeline/core/method_names.py) resolve to the renamed configs,
    and pre-rename artifacts are read in place."""

    def test_legacy_method_names_load_the_renamed_configs(self):
        for legacy, canonical in (("baseline", "no_hint_reference"), ("method_ac", "hint_reference"),
                                  ("method_b", "sys_2_continue")):
            with self.subTest(legacy=legacy):
                method = Method.load(legacy, "math")
                self.assertEqual((method.name, method.legacy_name), (canonical, legacy))
        # abstain_grpo stays its own (after-think) method; only its RL objective was renamed.
        method = Method.load("abstain_grpo", "math")
        self.assertEqual((method.name, method.rl_method, method.abstain), ("abstain_grpo", "sys_2_rollback",
                                                                          "after_think"))
        self.assertEqual(Method.load("method_b_abs", "math").legacy_name, None)

    def test_sys_2_rollback_abstains_mid_think_under_its_own_rl_method(self):
        for task in ("math", "countdown", "leetcode"):
            with self.subTest(task=task):
                method = Method.load("sys_2_rollback", task)
                self.assertEqual((method.rl_method, method.abstain), ("sys_2_rollback", "mid_think"))
                self.assertEqual(method.rl_params["abstain_position_allowed"], "mid_think")
                self.assertEqual(method.rl_params["abstain_score"], 0.5)
                self.assertIsNone(method.legacy_name)
                self.assertTrue(method.load_template(task, "rl"))
                self.assertEqual(Method.load("system_2_rollback", task).name, "sys_2_rollback")

    def test_paths_fall_back_to_legacy_artifacts_only_when_canonical_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("pipeline.core.method.DATA_ROOT", root / "data"), \
                 patch("pipeline.core.method.MODELS_ROOT", root / "models"):
                method = Method.load("no_hint_reference", "countdown")
                prompts = root / "data/countdown/problems_with_format"
                self.assertEqual(method.formatted_path("countdown", "sft_train"),
                                 prompts / "sft_train__no_hint_reference.json")
                prompts.mkdir(parents=True)
                (prompts / "sft_train__baseline.json").touch()
                (prompts / "rl_train__baseline.shard000.parquet").touch()
                self.assertEqual(method.formatted_path("countdown", "sft_train"),
                                 prompts / "sft_train__baseline.json")
                self.assertEqual(method.formatted_path("countdown", "rl_train"),
                                 prompts / "rl_train__baseline.parquet")
                (prompts / "sft_train__no_hint_reference.json").touch()
                self.assertEqual(method.formatted_path("countdown", "sft_train"),
                                 prompts / "sft_train__no_hint_reference.json")

                legacy_run = root / "models/countdown/baseline_rl/old-run"
                legacy_run.mkdir(parents=True)
                self.assertEqual(method.run_dir("countdown", "rl", "old-run"), legacy_run)
                self.assertEqual(method.run_dir("countdown", "rl", "new-run"),
                                 root / "models/countdown/no_hint_reference_rl/new-run")
                # Rollback no longer reads its predecessor's artifacts.
                rollback = Method.load("system_2_rollback", "countdown")
                old = root / "models/countdown/method_b_abs_rl/12_01-abstain_grpo-qwen3-4b_r0.3"
                old.mkdir(parents=True)
                self.assertEqual(rollback.run_dir("countdown", "rl", old.name),
                                 root / f"models/countdown/sys_2_rollback_rl/{old.name}")


class AbstainSftBuilderTests(unittest.TestCase):
    def test_teacher_method_selection_keeps_abstentions_and_default_outputs(self):
        builder = load_module("scripts/build_abstain_sft.py", "build_abstain_sft_test")
        for selected in (None, ("method_b_abs",)):
            with self.subTest(methods=selected), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                prompts_dir, output_dir = root / "prompts", root / "datasets"
                prompt = [{"role": "user", "content": "Solve this."},
                          {"role": "assistant", "content": "<think>"}]
                records = [
                    {
                        "index": level, "source_index": 0, "hint_level": level,
                        "prompt": prompt,
                        "samples": [
                            {"generation": "Try another approach.</think>\n<answer>0</answer>", "correct": False},
                            {"generation": "Try this calculation.</think>\n<answer>0</answer>", "correct": False},
                            {"generation": "Compute the sum.</think>\n<answer>4</answer>", "correct": True},
                        ],
                    }
                    for level in (0, 1)
                ]
                teacher = root / "teacher.json"
                save_json(teacher, records)
                expected_methods = selected or builder.METHODS
                for method in expected_methods:
                    save_json(
                        prompts_dir / f"sft_train__{method}.json",
                        [{"source_index": 0, "hint_level": level, "prompt": prompt}
                         for level in (0, 1)],
                    )
                args = ["build_abstain_sft", str(teacher), str(prompts_dir),
                        str(output_dir), "--split", "sft_train"]
                if selected:
                    args += ["--methods", *selected]
                with patch("sys.argv", args):
                    builder.main()
                self.assertEqual(
                    {path.name for path in output_dir.glob("*.json")},
                    {f"sft_train__{method}.json" for method in expected_methods},
                )
                rows = load_json(output_dir / "sft_train__method_b_abs.json")
                self.assertEqual([row["abstained"] for row in rows], [True, False])
                self.assertTrue(rows[0]["generation"].endswith("<abstain>"))
                self.assertNotIn("</think>", rows[0]["generation"])
                self.assertTrue(rows[1]["correct"])


class SelfAbstentionLaunchTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        root_patch = patch("pipeline.core.method.DATA_ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        for split in ("rl_train", "rl_val"):
            save_json(self.root / "countdown" / "problems" / f"{split}.json", countdown_problems(8))

    def launch(self, name, compose_k=None, **kwargs):
        from pipeline.commands.training import train_rl
        for split in ("rl_train", "rl_val"):
            create_prompts("countdown", method_name=name, split_name=split, compose_k=compose_k,
                           num_hints=None if compose_k else 2)
        with patch("subprocess.run", side_effect=LaunchCaptured) as run, self.assertRaises(LaunchCaptured):
            train_rl("countdown", method_name=name, compose_k=compose_k, run_id="t",
                     base_model=str(self.root / "base"), output_path=self.root / "out" / name, wandb=False,
                     **kwargs)
        return run.call_args.args[0], run.call_args.kwargs["env"]

    def test_registry_launch(self):
        cmd, env = self.launch("method_c_self")
        self.assertEqual(cmd[1:3], ["-m", "recipe.methods.utils.main"])
        self.assertIn("+method.name=method_c_self_v3", cmd)
        self.assertIn("+method.params.group_size=3", cmd)
        batch = next(int(a.split("=")[1]) for a in cmd if a.startswith("+method.params.train_batch_size="))
        self.assertEqual(batch % 3, 0)
        self.assertIn("+actor_rollout_ref.rollout.abstain=after_think", cmd)
        self.assertIn(f"custom_reward_function.path={REPO}/verl/recipe/shared/abstain_reward.py", cmd)
        self.assertIn(f"+custom_reward_function.reward_kwargs.abstain_base_path={COUNTDOWN_REWARD}", cmd)
        self.assertFalse(any(a.startswith("custom_reward_function.name=") for a in cmd))  # the registry sets it
        self.assertTrue(env["PYTHONPATH"].startswith(f"{REPO}/verl{':'}{REPO}"))

    def test_sys_2_rollback_stops_and_scores_at_its_request_tag(self):
        cmd, _ = self.launch("sys_2_rollback")
        self.assertIn("+actor_rollout_ref.rollout.abstain_tag='<request></request>'", cmd)
        self.assertIn("+custom_reward_function.reward_kwargs.abstain_tag='<request></request>'", cmd)
        cmd, _ = self.launch("method_b_abs")
        self.assertFalse(any("abstain_tag" in a for a in cmd))

    def test_rl_method_flag_overrides_the_config(self):
        cmd, _ = self.launch("method_c_self", rl_method_name="method_c_self")
        self.assertIn("+method.name=method_c_self", cmd)

    def test_cli_flags_become_method_params(self):
        cmd, _ = self.launch("method_c_self", learning_rate=3e-6)
        self.assertIn("+method.params.lr=3e-06", cmd)

    def test_core_methods_run_on_the_registry(self):
        for name, k, rl_method in [("no_hint_reference", None, "no_hint_reference"),
                                   ("method_c", None, "method_c"),
                                   ("baseline_composed", 2, "no_hint_reference")]:
            cmd, _ = self.launch(name, compose_k=k)
            self.assertEqual(cmd[1:3], ["-m", "recipe.methods.utils.main"], name)
            self.assertIn(f"+method.name={rl_method}", cmd)
            self.assertFalse(any(a.startswith("custom_reward_function.name=") for a in cmd), name)
        self.assertIn("+actor_rollout_ref.rollout.composed_k=2", cmd)

    def test_sys_2_continue_hint_settings_become_method_params(self):
        cmd, _ = self.launch("sys_2_continue")
        for param in ("reward_function=compute_score_hint", "allow_hint=True", "max_turns=6",
                      "nested_request=True", "hint_penalty=0.1"):
            self.assertIn(f"+method.params.{param}", cmd)
        self.assertFalse(any(a.startswith(("allow_hint=", "+custom_reward_function.reward_kwargs.hint_penalty"))
                             for a in cmd))

    def test_composed_sys_2_continue_requests_subparts(self):
        cmd, _ = self.launch("sys_2_continue_composed", compose_k=2)
        self.assertEqual(cmd[1:3], ["-m", "recipe.methods.utils.main"])
        self.assertIn("+method.params.max_hints=2", cmd)
        self.assertIn("+method.params.reward_function=compute_score", cmd)
        self.assertIn("+actor_rollout_ref.rollout.subpart_requests=2", cmd)
        self.assertIn(f"custom_reward_function.path={COMPOSED_REWARD}", cmd)
        self.assertIn("+custom_reward_function.reward_kwargs.base_reward_name=compute_score_hint", cmd)

    def test_hint_methods_stay_on_the_ppo_trainer(self):
        cmd, _ = self.launch("hint")
        self.assertEqual(cmd[1:3], ["-m", "verl.trainer.main_ppo"])

    def test_composed_registry_launch_chains_rewards(self):
        cmd, _ = self.launch("abstain_grpo_composed", compose_k=2)
        self.assertIn("+method.name=sys_2_rollback", cmd)
        self.assertIn("+actor_rollout_ref.rollout.composed_k=2", cmd)
        self.assertIn(f"+custom_reward_function.reward_kwargs.abstain_base_path={COMPOSED_REWARD}", cmd)
        self.assertIn(f"+custom_reward_function.reward_kwargs.base_reward_path={COUNTDOWN_REWARD}", cmd)
        self.assertFalse(any("base_reward_name" in a for a in cmd))

    def test_composed_method_e_stays_on_the_ppo_trainer(self):
        cmd, _ = self.launch("method_e_composed", compose_k=2)
        self.assertEqual(cmd[1:3], ["-m", "verl.trainer.main_ppo"])
        self.assertIn("+actor_rollout_ref.rollout.composed_k=2", cmd)
        self.assertIn(f"custom_reward_function.path={COMPOSED_REWARD}", cmd)

    def test_sys_1_joint_stops_before_think_and_does_not_group_hint_levels(self):
        cmd, _ = self.launch("sys_1_joint")
        for setting in ("+method.name=sys_1_joint", "+method.params.abstain_position_allowed=before_think",
                        "+actor_rollout_ref.rollout.abstain=before_think",
                        "+actor_rollout_ref.rollout.abstain_tag='<request></request>'",
                        "+custom_reward_function.reward_kwargs.abstain_tag='<request></request>'",
                        '+data.runtime_assistant_prefix=""'):
            self.assertIn(setting, cmd)
        self.assertFalse(any("group_size" in a for a in cmd))


class LeetCodeLaunchTests(unittest.TestCase):
    """LeetCode scores in batches inside its verifier runtime, on both trainer paths."""

    def launch(self, name):
        from contextlib import contextmanager

        from pipeline.commands.training import train_rl
        from pipeline.tasks.leetcode.task import LeetCodeTask

        @contextmanager
        def runtime(task, env):
            env["VERIFIER_SOCKET"] = "/test/verifier.sock"
            yield

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prompts = root / "prompts.parquet"
            import pandas as pd
            pd.DataFrame({"source_index": [0, 0, 0, 0, 1, 1, 1, 1]}).to_parquet(prompts)
            with patch.object(LeetCodeTask, "rl_runtime", runtime), \
                 patch("subprocess.run", side_effect=LaunchCaptured) as run, self.assertRaises(LaunchCaptured):
                train_rl("leetcode", method_name=name, run_id="t", base_model=str(root / "base"),
                         train_prompts_path=prompts, val_prompts_path=prompts, output_path=root / "out",
                         n_gpus_per_node=1, wandb=False)
        return run.call_args.args[0], run.call_args.kwargs["env"]

    def test_method_e_trains_the_success_head(self):
        cmd, env = self.launch("method_e")
        self.assertEqual(cmd[1:3], ["-m", "verl.trainer.main_ppo"])
        self.assertIn("reward_model.reward_manager=batch", cmd)
        self.assertIn("actor_rollout_ref.actor.success_loss_weight=0.1", cmd)
        self.assertEqual(env["VERIFIER_SOCKET"], "/test/verifier.sock")

    def test_hint_reference_uses_the_shared_defaults_without_answer_forcing(self):
        cmd, _ = self.launch("hint_reference")
        self.assertEqual(cmd[1:3], ["-m", "recipe.methods.utils.main"])
        self.assertIn("reward_model.reward_manager=batch", cmd)
        overridden = [a for a in cmd if a.startswith("+method.params.")]
        self.assertEqual(overridden, ["+method.params.reward_function=compute_score"])
        self.assertFalse(any("answer_budget" in a or "think_budget" in a for a in cmd))

    def test_self_abstention_uses_the_leetcode_batch_scorer(self):
        cmd, env = self.launch("method_c_self")
        self.assertEqual(cmd[1:3], ["-m", "recipe.methods.utils.main"])
        self.assertIn("reward_model.reward_manager=batch", cmd)
        self.assertIn(f"custom_reward_function.path={REPO}/verl/recipe/leetcode/reward_function.py", cmd)
        self.assertEqual(env["VERIFIER_SOCKET"], "/test/verifier.sock")

    def test_sys_1_joint_uses_batch_abstention_with_no_thinking_prefix(self):
        cmd, env = self.launch("sys_1_joint")
        for setting in ("+method.name=sys_1_joint", "reward_model.reward_manager=batch",
                        "+method.params.abstain_position_allowed=before_think",
                        '+data.runtime_assistant_prefix=""',
                        "+custom_reward_function.reward_kwargs.abstain_tag='<request></request>'"):
            self.assertIn(setting, cmd)
        self.assertEqual(env["VERIFIER_SOCKET"], "/test/verifier.sock")
        self.assertFalse(any("group_size" in a for a in cmd))


class AbstainSftMaskTests(unittest.TestCase):
    class CharTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]

    def test_only_the_abstain_tag_is_trained(self):
        from pipeline.core.utils import tokenize_with_abstain_mask
        tokens, mask = tokenize_with_abstain_mask("tried</think>\n<abstain>", self.CharTokenizer())
        self.assertEqual(len(tokens), len(mask))
        self.assertEqual(mask, [0] * len("tried</think>\n") + [1] * len("<abstain>"))
        with self.assertRaises(ValueError):
            tokenize_with_abstain_mask("<abstain> then more", self.CharTokenizer())

    def test_sys_2_rollback_trains_the_whole_cut_attempt(self):
        from pipeline.core.utils import tokenize_with_abstain_mask
        text = "tried\n\n<request></request>"
        tokens, mask = tokenize_with_abstain_mask(text, self.CharTokenizer(), "<request></request>",
                                                  train_attempt=True)
        self.assertEqual((len(tokens), mask), (len(text), [1] * len(text)))
        with self.assertRaises(ValueError):
            tokenize_with_abstain_mask("tried\n\n<abstain>", self.CharTokenizer(), "<request></request>")


class HintLoopAbstainTagTests(unittest.TestCase):
    def ingest(self, text, **config):
        from verl.workers.rollout.hint_loop import Generation, HintLoop, HintLoopConfig, RolloutState

        def tokenizer(t, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in t]}

        loop = HintLoop(engine=None, tokenizer=tokenizer, config=HintLoopConfig(max_hints=0, **config))
        st = RolloutState(index=0, prompt_ids=[1], hints=[])
        more = loop.ingest(st, Generation(text=text, token_ids=[ord(c) for c in text]))
        return more, st

    def test_custom_abstain_tag_ends_the_rollout(self):
        more, st = self.ingest("think\n\n<request></request>", abstain_tag="<request></request>")
        self.assertEqual((more, st.completed, st.num_hints, st.malformed), (False, True, 0, False))

    def test_without_it_a_request_is_still_served(self):
        _, st = self.ingest("think\n\n<request></request>")
        self.assertEqual(st.num_hints, 1)

    def test_before_think_request_stops_without_serving_a_hint(self):
        more, st = self.ingest("<request></request>", abstain_tag="<request></request>", opens_think=True)
        self.assertEqual((more, st.completed, st.num_hints, st.malformed), (False, True, 0, False))


class GeneratorAbstainTests(unittest.TestCase):
    def test_scaffold_lets_the_model_choose_after_think(self):
        from pipeline.core.generator import _answer_scaffold
        self.assertEqual(_answer_scaffold("thinking"), "\n</think>\n\n<answer>")
        self.assertEqual(_answer_scaffold("thinking", decide_after_think=True), "\n</think>\n")
        self.assertEqual(_answer_scaffold("t</think>", decide_after_think=True), "\n")
        # before_think methods open <think> themselves.
        self.assertEqual(_answer_scaffold("<think>thinking"), "\n</think>\n\n<answer>")

    def test_all_samples_record_keeps_every_sample(self):
        from pipeline.commands.inference import all_samples_record

        class Task:
            def check_correctness(self, primitive, text):
                return text == "right", {"verdict": "OK"}

        prompt = {"index": 3, "prompt": [], "source_index": 1, "hint_level": 2}
        record = all_samples_record(prompt, [{"text": "right", "finish_reason": "stop"},
                                             {"text": "wrong", "finish_reason": "stop"}], Task(), {})
        self.assertEqual((record["pass_rate"], record["correct"], record["hint_level"]), (0.5, True, 2))
        self.assertEqual([s["generation"] for s in record["samples"]], ["right", "wrong"])


class Sys2RollbackSftTests(unittest.TestCase):
    def test_cut_points_include_single_newlines_only_before_think_closes(self):
        cut_points = load_module("scripts/build_sys_2_rollback_sft.py", "build_s2r_cuts").cut_points
        for generation, expected in [
            ("a\nb\n</think>\n<answer>\n2</answer>", [2, 4]),
            ("a\n  b</think>", [2]),
            ("a\n\nb</think>", [2, 3]),
            ("a</think>\n<answer>2</answer>", []),
            ("a", []),
        ]:
            with self.subTest(generation=generation):
                self.assertEqual(cut_points(generation), expected)

    def test_single_line_break_keeps_failed_samples_for_abstention(self):
        build = load_module("scripts/build_sys_2_rollback_sft.py", "build_s2r_lines").build
        prompt = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>\n"}]
        prompts = [{"index": 0, "source_index": 0, "hint_level": 0, "prompt": prompt}]
        for generation in ("a\nb</think><answer>2</answer>", "a\n</think><answer>2</answer>"):
            with self.subTest(generation=generation):
                wrong = {"generation": generation, "correct": False, "token_count": 5}
                probe = [{**prompts[0], "num_samples": 1, "pass_rate": 0.0, "samples": [wrong]}]
                out, missing, stats = build(probe, [], prompts, {1: 1.0}, "<request></request>", 0)
                self.assertEqual(len(out), 1)
                self.assertTrue(out[0]["abstained"])
                self.assertEqual(out[0]["generation"], "a\n<request></request>")
                self.assertEqual((missing, stats["L0_abstain"]), ([], 1))

    def test_hardest_rows_abstain_and_answer_rows_need_a_correct_sample(self):
        build = load_module("scripts/build_sys_2_rollback_sft.py", "build_s2r_test").build
        prefix = {"role": "assistant", "content": "<think>\n"}
        prompt = lambda tag: [{"role": "user", "content": tag}, prefix]
        right = {"generation": "a\n\nb</think><answer>1</answer>", "correct": True, "token_count": 5}
        wrong = {"generation": "a\n\nb\n\nc</think><answer>2</answer>", "correct": False, "token_count": 9}
        probe = [{"index": i, "source_index": i, "hint_level": 0, "prompt": prompt("hr"), "num_samples": 2,
                  "pass_rate": rate, "samples": samples}
                 for i, (rate, samples) in enumerate([(1.0, [right, right]), (0.5, [right, wrong]),
                                                       (0.0, [wrong, wrong]), (0.0, [wrong, wrong])])]
        prompts = [{"index": 10 + i, "source_index": i, "hint_level": 0, "prompt": prompt("s2r")}
                   for i in range(4)]
        extra = [{"index": 3, "samples": [right]}]
        out, missing, stats = build(probe, [], prompts, {0: 0.5, 1: 0.5}, "<request></request>", 0)
        # Rows 2 and 3 are hardest (pass rate 0) and abstain; rows 0 and 1 answer.
        self.assertEqual(sorted((r["source_index"], r["abstained"]) for r in out),
                         [(0, False), (1, False), (2, True), (3, True)])
        self.assertEqual(missing, [])
        for r in out:
            self.assertEqual((r["index"], r["prompt"]), (10 + r["source_index"], prompt("s2r")))
            if r["abstained"]:
                self.assertTrue(r["generation"].endswith("\n<request></request>"))
                self.assertNotIn("</think>", r["generation"])
        # With 3 answer rows, row 3 (pass rate 0, ranked after row 2) answers but has no correct
        # sample until a resampling round supplies one.
        out, missing, stats = build(probe, [], prompts, {0: 0.75, 1: 0.25}, "<request></request>", 0)
        self.assertEqual(([r["index"] for r in missing], stats["L0_answer_dropped"]), ([3], 1))
        out, missing, _ = build(probe, [extra], prompts, {0: 0.75, 1: 0.25}, "<request></request>", 0)
        self.assertEqual((len(out), missing), (4, []))
        with self.assertRaises(ValueError):
            build(probe, [], prompts, {0: 0.5, 2: 0.5}, "<request></request>", 0)

    def test_easiest_abstains_are_trimmed_when_dropped_answers_inflate_the_share(self):
        build = load_module("scripts/build_sys_2_rollback_sft.py", "build_s2r_trim").build
        prefix = {"role": "assistant", "content": "<think>\n"}
        prompt = [{"role": "user", "content": "q"}, prefix]
        right = {"generation": "a\n\nb</think><answer>1</answer>", "correct": True, "token_count": 5}
        wrong = {"generation": "a\n\nb</think><answer>2</answer>", "correct": False, "token_count": 5}
        # Row i has pass rate 1 - i/10: rows 7-9 abstain; answer rows 3-6 have no correct sample.
        probe = [{"index": i, "source_index": i, "hint_level": 0, "prompt": prompt, "num_samples": 1,
                  "pass_rate": 1 - i / 10, "samples": [right if i < 3 else wrong]} for i in range(10)]
        prompts = [{"index": i, "source_index": i, "hint_level": 0, "prompt": prompt} for i in range(10)]
        out, missing, stats = build(probe, [], prompts, {0: 0.7, 1: 0.3}, "<request></request>", 0)
        # 3 answers and 3 abstains (50%) -> keep round(0.3 * 3 / 0.7) = 1 abstain, the hardest.
        self.assertEqual([(r["index"], r["abstained"]) for r in out],
                         [(0, False), (1, False), (2, False), (9, True)])
        self.assertEqual((stats["L0_abstain"], stats["L0_abstain_trimmed"]), (1, 2))
        self.assertEqual([r["index"] for r in missing], [3, 4, 5, 6])
        # Once resampling fills the answer rows, nothing is trimmed.
        extra = [{"index": i, "samples": [right]} for i in range(3, 7)]
        out, _, stats = build(probe, [extra], prompts, {0: 0.7, 1: 0.3}, "<request></request>", 0)
        self.assertEqual((sum(r["abstained"] for r in out), stats["L0_abstain_trimmed"]), (3, 0))


class Sys1JointTests(unittest.TestCase):
    def test_prompts_match_rollback_levels_without_a_thinking_prefix_on_all_tasks(self):
        primitives = {
            "math": {"index": 0, "problem": "What is 3 + 1?", "answer": "4", "level": "Level 1",
                     "variant": "arithmetic", "prefix_hints": {f"hint_{i}": "Add the numbers." for i in range(1, 4)}},
            "countdown": countdown_problems(1)[0],
            "leetcode": {"index": 0, "task_id": "increment", "variant": "Easy", "problem": "Return n + 1.",
                         "starter_code": "class Solution:\n    def solve(self, n: int) -> int:", "setup": "",
                         "entry": "Solution().solve", "gold": "class Solution:\n    def solve(self, n): return n + 1",
                         "tests": ["1"], "expected": ["2"], "complexity": {"time": "O(1)", "variables": []},
                         "hint_steps": [{"insight": "Add one.", "code": ""}] * 3},
        }
        with tempfile.TemporaryDirectory() as d, patch("pipeline.core.method.DATA_ROOT", Path(d)):
            for task, primitive in primitives.items():
                for split in ("sft_train", "sft_val", "rl_train", "rl_val", "eval"):
                    with self.subTest(task=task, split=split):
                        save_json(Path(d) / task / "problems" / f"{split}.json", [primitive])
                        outputs = {}
                        for name in ("sys_1_joint", "sys_2_rollback", "hint_reference"):
                            path = create_prompts(task, method_name=name, split_name=split,
                                                  num_hints=5, force_json=True)
                            outputs[name] = load_json(path)
                        rows = outputs["sys_1_joint"]
                        self.assertEqual(len(rows), 2 if split.startswith("sft_") else 4)
                        identities = lambda rs: [(r["source_index"], r["hint_level"]) for r in rs]
                        self.assertEqual(identities(rows), identities(outputs["sys_2_rollback"]))
                        self.assertEqual(identities(rows), identities(outputs["hint_reference"]))
                        self.assertTrue(all(r["prompt"][-1]["role"] == "user" for r in rows))
                        self.assertTrue(all("<request></request>" in r["prompt"][-1]["content"] for r in rows))
                # Exercise the actual runtime-templated RL parquet path too.
                rows = load_parquet_records(create_prompts(
                    task, method_name="sys_1_joint", split_name="rl_train", num_hints=5))
                self.assertEqual([r["hint_level"] for r in rows], [0, 1, 2, 3])
                method = Method.load("sys_1_joint", task)
                self.assertIn("Before starting to think", method.load_template(task, "rl"))
                for split in ("sft", "rl", "eval"):
                    self.assertTrue(method.load_template(task, split))

    def test_zero_hint_problems_are_retained_instead_of_skipped(self):
        with tempfile.TemporaryDirectory() as d, patch("pipeline.core.method.DATA_ROOT", Path(d)):
            for split in ("sft_train", "rl_train", "eval"):
                save_json(Path(d) / "countdown" / "problems" / f"{split}.json", countdown_problems(1, hints=0))
                rows = load_json(create_prompts("countdown", method_name="sys_1_joint", split_name=split,
                                                num_hints=5, force_json=True))
                self.assertEqual([(r["source_index"], r["hint_level"]) for r in rows], [(0, 0)])

    def test_before_think_rewards_require_a_request_only_response_across_tasks(self):
        shared = load_module("verl/recipe/shared/abstain_reward.py", "sys1_reward")
        leetcode = load_module("verl/recipe/leetcode/reward_function.py", "sys1_leetcode_reward")
        cases = [
            ("<request></request>", 0.5),
            (" \n<request></request>\n", 0.5),
            ("<think><request></request>", 0.0),
            ("reasoning\n<request></request>", 0.0),
            ("<think>done</think><request></request>", 0.0),
            ("<request></request>extra", 0.0),
            ("<request></request><request></request>", 0.0),
            ("<request></request><think>x</think><answer>4</answer>", 0.0),
            ("<request>", 0.0),
            ("<abstain>", 0.0),
            ("<think>unfinished", 0.0),
            ("reasoning</think><answer>4</answer>", 0.0),
            ("<think><think>reasoning</think><answer>4</answer>", 0.0),
        ]
        kwargs = {"abstain_position_allowed": "before_think", "abstain_tag": "<request></request>"}
        for task, gt in (("math", {"answer": "4"}), ("countdown", {"numbers": [3, 1], "target": 4}),
                         ("leetcode", {"correct": 1})):
            for text, expected in cases:
                with self.subTest(task=task, text=text):
                    if task == "leetcode":
                        result = leetcode.compute_score_abstain([task], [text], [gt], **kwargs)[0]
                    else:
                        result = shared.compute_score_abstain(
                            task, text, gt, {}, abstain_base_path=str(REPO / f"verl/recipe/{task}/reward_function.py"),
                            **kwargs)
                    self.assertEqual((result["score"], result["abstained"]), (expected, float(expected == 0.5)))
        # Valid answers open their own thinking; base scorers still see their old grammar.
        for task, gt, answers in (
            ("math", {"answer": "4"}, ("4", "2")),
            ("countdown", {"numbers": [3, 1], "target": 4}, ("3 + 1", "3 - 1")),
        ):
            for answer, expected in zip(answers, (1.0, 0.1)):
                text = f"<think>calculate</think><answer>{answer}</answer>"
                result = shared.compute_score_abstain(
                    task, text, gt, {}, abstain_base_path=str(REPO / f"verl/recipe/{task}/reward_function.py"),
                    **kwargs)
                self.assertEqual((result["score"], result["correct"]), (expected, expected == 1.0))
                self.assertEqual(shared.base_response(text, "mid_think", "<request></request>"), text)
                self.assertEqual(shared.base_response(text, "before_think", "<abstain>"), text)
        text = "<think>plan</think><answer>class Solution:\n    def solve(self, n): return n + 1</answer>"
        for verdict, error, expected in (("PASS", None, 1.0), ("WRONG_ANSWER", None, 0.1),
                                          ("RUNTIME_ERROR", "SyntaxError", 0.0), ("INFRA_ERROR", None, 0.0)):
            with patch.object(leetcode, "verify_batch", return_value=[{"verdict": verdict, "error": error}]) as verify:
                result = leetcode.compute_score_abstain(["leetcode"], [text], [{"tests": []}], **kwargs)[0]
                self.assertEqual(result["score"], expected)
                self.assertTrue(verify.call_args.args[1][0].startswith("class Solution:"))

    def test_sft_requires_failed_samples_but_not_paragraphs_and_restores_answer_prefix(self):
        builder = load_module("scripts/build_sys_2_rollback_sft.py", "sys1_sft")
        prefix = {"role": "assistant", "content": "<think>\n"}
        old_prompt = [{"role": "user", "content": "reference"}, prefix]
        new_prompt = [{"role": "user", "content": "joint"}]
        right = {"generation": "done</think><answer>4</answer>", "correct": True, "token_count": 5}
        wrong = {"generation": "wrong</think><answer>0</answer>", "correct": False, "token_count": 5}
        malformed = {**wrong, "metadata": {"verdict": "MALFORMED"}}
        pools = [[right], [wrong], [malformed], [right]]
        probe = [{"index": i, "source_index": i // 2, "hint_level": i % 2, "prompt": old_prompt,
                  "num_samples": 1, "pass_rate": float(pool[0]["correct"]), "samples": pool}
                 for i, pool in enumerate(pools)]
        prompts = [{"index": i + 10, "source_index": i // 2, "hint_level": i % 2, "prompt": new_prompt}
                   for i in range(4)]
        # Even when every row is scheduled to abstain, a failed sample is required; MALFORMED counts.
        out, missing, stats = builder.build(probe, [], prompts, {1: 1.0}, "<request></request>", 0,
                                             before_think=True)
        self.assertEqual([(r["index"], r["generation"], r["abstained"]) for r in out],
                         [(11, "<request></request>", True), (12, "<request></request>", True)])
        self.assertEqual(missing, [])
        self.assertEqual(sum(v for k, v in stats.items() if k.endswith("_dropped")), 2)
        out, missing, _ = builder.build(probe, [], prompts, {0: 1.0}, "<request></request>", 0,
                                        before_think=True)
        self.assertEqual([r["generation"] for r in out], ["<think>\n" + right["generation"]] * 2)
        self.assertTrue(all(r["prompt"] == new_prompt and not r["abstained"] for r in out))
        self.assertEqual([r["index"] for r in missing], [1, 2])
        extra = [{"index": i, "samples": [right]} for i in (1, 2)]
        out, missing, _ = builder.build(probe, [extra], prompts, {0: 1.0}, "<request></request>", 0,
                                        before_think=True)
        self.assertEqual((len(out), missing), (4, []))
        # CLI dispatch must select the new construction rather than the rollback default.
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            save_json(root / "probe.json", probe)
            save_json(root / "prompts.json", prompts)
            with patch("sys.argv", ["builder", str(root / "probe.json"), str(root / "prompts.json"),
                                    str(root / "out.json"), "--task", "countdown", "--method", "sys_1_joint",
                                    "--hint-mix", "1:1.0"]):
                builder.main()
            self.assertEqual(load_json(root / "out.json")[0]["generation"], "<request></request>")

    def test_registry_reuses_fixed_reward_grpo_and_the_same_defaults(self):
        from omegaconf import OmegaConf
        from recipe.methods.utils import registry

        self.assertEqual(rl_method_params("sys_1_joint"), rl_method_params("sys_2_rollback"))
        for task in ("math", "countdown", "leetcode"):
            method = Method.load("sys_1_joint", task)
            config = OmegaConf.create({"method": {"name": method.rl_method, "params": method.rl_params}})
            _, params = registry.apply(config)
            self.assertEqual(config.custom_reward_function.reward_kwargs.abstain_position_allowed, "before_think")
            self.assertEqual((params["abstain_score"], params["format_score"]), (0.5, 0.1))
            self.assertNotIn("group_size", params)
            with patch("recipe.methods.sys_1_joint.sys_2_rollback") as fixed_grpo:
                trainer = object()
                registry.REGISTRY["sys_1_joint"][0](trainer, **params)
                fixed_grpo.assert_called_once_with(trainer, **params)

    def test_request_only_sft_mask_trains_every_token(self):
        from pipeline.core.utils import tokenize_with_abstain_mask

        text = "<request></request>"
        tokens, mask = tokenize_with_abstain_mask(text, AbstainSftMaskTests.CharTokenizer(), text)
        self.assertEqual((len(tokens), mask), (len(text), [1] * len(text)))


if __name__ == "__main__":
    unittest.main()
