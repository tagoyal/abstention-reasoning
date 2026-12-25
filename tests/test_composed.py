import itertools
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline.commands.data import create_prompts, expert_solution_answer, stitch_composed_sft
from pipeline.core.composed import ComposedTask
from pipeline.core.io import load_json, load_parquet_records, load_prompts, save_json
from pipeline.core.method import Method
from pipeline.tasks import get_task

REPO = Path(__file__).resolve().parents[1]


def load_composed_reward():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "composed_reward", REPO / "verl/recipe/shared/composed_reward.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def countdown_problems(n):
    return [
        {"index": i, "numbers": [i, 1], "target": i + 1, "answer": f"{i} + 1", "variant": "2_operands"}
        for i in range(n)
    ]


def leetcode_problems(n):
    return [
        {"index": i, "task_id": f"p{i}", "variant": "Easy", "mode": "module",
         "problem": f"Return {i} plus x. Example: {{'x': 1}}",
         "starter_code": f"class Solution:\n    def f{i}(self, x: int) -> int:",
         "complexity": {"time": "O(1)", "variables": []},
         "setup": "", "entry": f"Solution().f{i}", "tests": ["1"], "expected": [str(i + 1)],
         "gold": f"class Solution:\n    def f{i}(self, x):\n        return x + {i}",
         "hint_steps": [{"insight": ["Add."], "code": None, "pseudocode": None},
                        {"insight": None, "code": f"class Solution:\n    def f{i}(self, x):\n        return x + {i}",
                         "pseudocode": None}]}
        for i in range(n)
    ]


class ComposedPromptsTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.data_root = Path(temp_dir.name)
        root_patch = patch("pipeline.core.method.DATA_ROOT", self.data_root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def make(self, split, n, k):
        partition = self.data_root / "countdown" / "problems" / f"{split}.json"
        save_json(partition, countdown_problems(n))
        before = partition.read_text()
        output = create_prompts("countdown", method_name="no_hint_reference_composed", split_name=split, compose_k=k)
        self.assertEqual(partition.read_text(), before)
        return output

    def test_groups_are_disjoint_and_named_by_k(self):
        output = self.make("eval", 10, 3)
        self.assertEqual(output.name, "eval__no_hint_reference_composed__k3.json")
        records = load_json(output)
        self.assertEqual(len(records), 3)
        used = [i for r in records for i in r["source_indices"]]
        self.assertEqual(len(used), len(set(used)))
        content = records[0]["prompt"][1]["content"]
        self.assertIn("Subpart 3:", content)
        self.assertIn("<answer_3> ... </answer_3>", content)

    def test_parquet_renders_like_json(self):
        output = self.make("rl_val", 4, 2)
        method = Method.load("no_hint_reference_composed", "countdown")
        rendered = load_prompts(output, template=method.load_template("countdown", "rl"))
        self.assertEqual(list(load_parquet_records(output)[0]["primitive"])[-1], "subproblems")
        self.assertNotIn("{subproblems}", rendered[0]["prompt"][0]["content"])
        self.assertIn("Subpart 2:", rendered[0]["prompt"][0]["content"])

    def test_hint_method_stores_each_subparts_full_solution(self):
        partition = self.data_root / "countdown" / "problems" / "rl_val.json"
        problems = countdown_problems(4)
        for p in problems:
            p["hint_exprs"] = [f"({p['index']} + 0)", f"{p['index']} + 1"]
        save_json(partition, problems)
        output = create_prompts("countdown", method_name="sys_2_continue_composed", split_name="rl_val", compose_k=2)
        gt = load_parquet_records(output)[0]["ground_truth"]
        # Countdown's last hint is already the full expression.
        self.assertEqual(list(gt["hint_exprs"]), [f"{i} + 1" for i in gt["source_indices"]])

    def countdown_source(self, problems, solved, reasoning="Try"):
        task = get_task("countdown")
        return [
            {"index": p["index"], "ground_truth": task.get_ground_truth(p), "correct": True, "token_count": 10,
             "generation": f" {reasoning} {p['index']} + 1.\n</think>\n\n<answer> {p['index']} + 1 </answer>"}
            for p in problems if p["index"] in solved
        ]

    def test_stitch_pairs_only_solved_problems(self):
        task = get_task("countdown")
        problems = countdown_problems(9)
        save_json(self.data_root / "countdown" / "problems" / "sft_train.json", problems)
        solved = {0, 2, 3, 5, 7}
        source = self.countdown_source(problems, solved)
        source.extend([
            {"index": 1, "ground_truth": task.get_ground_truth(problems[1]),
             "correct": True, "generation": "Try addition.</think></think><answer>1 + 1</answer>"},
            {"index": 4, "ground_truth": task.get_ground_truth(problems[4]),
             "correct": False, "generation": "Try addition.</think><answer>4 + 1</answer>"},
            {"index": 6, "ground_truth": task.get_ground_truth(problems[6]),
             "correct": True, "generation": "Wrong.</think><answer>0</answer>"},
        ])
        src = self.data_root / "src.json"
        save_json(src, source)

        output = stitch_composed_sft("countdown", "no_hint_reference_composed", 2, "sft_train", src, seed=99)
        self.assertEqual(output.name, "sft_train__no_hint_reference_composed__k2__stitched.json")
        records = load_json(output)
        # Five solved problems make two disjoint pairs; unsolved problems are never used.
        self.assertEqual(len(records), 2)
        used = [i for r in records for i in r["source_indices"]]
        self.assertEqual(len(used), len(set(used)))
        self.assertLessEqual(set(used), solved)
        self.assertEqual([r["index"] for r in records], [0, 1])
        again = load_json(stitch_composed_sft("countdown", "no_hint_reference_composed", 2, "sft_train",
                                              src, seed=99))
        self.assertEqual(again, records)
        for r in records:
            self.assertTrue(r["correct"])
            self.assertEqual(r["stitch_round"], 0)
            self.assertEqual(r["metadata"]["subpart_correct"], [True, True])
            self.assertEqual(r["generation"].count("</think>"), 1)
            a, b = r["source_indices"]
            self.assertIn(f"Subpart 1: Try {a} + 1.\n\nSubpart 2: Try {b} + 1.", r["generation"])
            user = r["prompt"][1]["content"]
            self.assertIn(f"{a + 1}", user)
            self.assertIn("Subpart 2:", user)
            self.assertEqual(r["prompt"][-1]["role"], "assistant")
            self.assertEqual(r["token_count"], 20)
            self.assertEqual(r["ground_truth"]["source_indices"], [a, b])

    def test_stitch_rounds_add_new_groups_only(self):
        problems = countdown_problems(6)
        save_json(self.data_root / "countdown" / "problems" / "sft_train.json", problems)
        src = self.data_root / "src.json"
        save_json(src, self.countdown_source(problems, {0, 1, 2, 3}))
        records = load_json(stitch_composed_sft(
            "countdown", "no_hint_reference_composed", 2, "sft_train", src, rounds=5,
            output_path=self.data_root / "out.json"))
        groups = [frozenset(r["source_indices"]) for r in records]
        self.assertEqual(len(groups), len(set(groups)))
        self.assertGreater(len(groups), 2)
        self.assertLessEqual(len(groups), 6)
        self.assertEqual(sorted({r["stitch_round"] for r in records})[0], 0)
        self.assertEqual(sum(r["stitch_round"] == 0 for r in records), 2)
        self.assertEqual(len({r["index"] for r in records}), len(records))
        with self.assertRaisesRegex(ValueError, "rounds must be >= 1"):
            stitch_composed_sft("countdown", "no_hint_reference_composed", 2, "sft_train", src, rounds=0)

    def test_stitch_rejects_subpart_request_methods(self):
        save_json(self.data_root / "countdown" / "problems" / "sft_train.json", countdown_problems(2))
        with self.assertRaises(ValueError):
            stitch_composed_sft("countdown", "sys_2_continue_composed", 2, "sft_train", self.data_root / "x.json")

    def test_ac_expands_fixed_groups_into_every_hint_subset_on_all_splits(self):
        for split in ("sft_train", "sft_val", "rl_train", "rl_val", "eval"):
            for k in (1, 2, 3):
                with self.subTest(split=split, k=k):
                    problems = countdown_problems(7)
                    for p in problems:
                        p["hint_exprs"] = ["partial", p["answer"]]
                    partition = self.data_root / "countdown" / "problems" / f"{split}.json"
                    save_json(partition, problems)
                    before = partition.read_text()
                    baseline_path = create_prompts(
                        "countdown", "no_hint_reference_composed", split_name=split, compose_k=k)
                    baseline = (load_parquet_records(baseline_path) if split.startswith("rl")
                                else load_json(baseline_path))
                    output = create_prompts(
                        "countdown", "hint_reference_composed", split_name=split, compose_k=k)
                    records = load_parquet_records(output) if split.startswith("rl") else load_json(output)
                    self.assertEqual(partition.read_text(), before)
                    self.assertEqual(len(records), (7 // k) * 2**k)
                    self.assertEqual(len({r["index"] for r in records}), len(records))
                    expected_subsets = [
                        list(subset) for n in range(k + 1)
                        for subset in itertools.combinations(range(1, k + 1), n)
                    ]
                    for group_index, base in enumerate(baseline):
                        rows = [r for r in records if r["source_index"] == group_index]
                        self.assertEqual([r["hinted_subparts"] for r in rows], expected_subsets)
                        for row in rows:
                            self.assertEqual(row["source_indices"], base["source_indices"])
                            self.assertEqual(row["ground_truth"], base["ground_truth"])
                            self.assertEqual(row["hint_level"], len(row["hinted_subparts"]))
                            if not row["hinted_subparts"]:
                                self.assertEqual(row["hint_sequence"], "No subpart solutions provided")
                            for i in range(1, k + 1):
                                label = f"Solution to Subpart {i}:\n"
                                self.assertEqual(label in row["hint_sequence"], i in row["hinted_subparts"])
                                if i in row["hinted_subparts"]:
                                    self.assertIn(label + problems[row["source_indices"][i - 1]]["answer"],
                                                  row["hint_sequence"])
                            self.assertNotIn("partial", row["hint_sequence"].replace("No subpart", ""))
                            if split.startswith("rl"):
                                self.assertEqual(row["extra_info"]["index"], row["index"])
                                self.assertNotIn("interaction_kwargs", row["extra_info"])

    def test_ac_math_solutions_accumulate_and_parquet_matches_json(self):
        problems = [
            {"index": i, "problem": f"Find x in the set {{1, 2}} for problem {i}.",
             "answer": "2", "level": "Level 1", "variant": "Algebra",
             "prefix_hints": {"hint_1": f"First step {i}.", "hint_2": f"Final step {i}."}}
            for i in (23, 42)
        ]
        for split in ("sft_train", "rl_train"):
            save_json(self.data_root / "math" / "problems" / f"{split}.json", problems)
            output = create_prompts("math", "hint_reference_composed", split_name=split, compose_k=2)
            method = Method.load("hint_reference_composed", "math")
            method.set_compose_k(2)
            records = load_prompts(output, template=method.load_template("math", split.split("_")[0]),
                                   system_message=get_task("math").system_message)
            for row in records:
                user = next(msg["content"] for msg in row["prompt"] if msg["role"] == "user")
                self.assertIn("{1, 2}", user)
                self.assertNotIn("{hint_sequence}", user)
                for i in row["hinted_subparts"]:
                    source = row["source_indices"][i - 1]
                    self.assertIn(f"Solution to Subpart {i}:\nFirst step {source}.\nFinal step {source}.", user)
            if split == "sft_train":
                json_records = records
            else:
                self.assertEqual([r["prompt"] for r in records], [r["prompt"] for r in json_records])
                self.assertEqual(list(load_parquet_records(output)[0]["primitive"])[-1], "subproblems")

    def test_ac_math_stitch_matches_source_with_different_hints_and_indices(self):
        task = get_task("math")
        problems = [
            {"index": i, "problem": f"Compute {i} + 1.", "answer": str(i + 1),
             "level": "Level 1", "variant": "Algebra",
             "prefix_hints": {"hint_1": f"New solution for {i}.", "hint_2": f"Final step for {i}."}}
            for i in (23, 42)
        ]
        save_json(self.data_root / "math" / "problems" / "sft_train.json", problems)
        source = []
        for i, problem in enumerate(problems):
            old_problem = {**problem, "prefix_hints": {"hint_1": "Old hints.", "hint_2": "More hints."}}
            source.append({
                "index": i, "ground_truth": task.get_ground_truth(old_problem),
                "generation": f"Add one to {problem['index']}.</think><answer>{problem['answer']}</answer>",
                "correct": True,
            })
        source.insert(0, {
            **source[0], "index": 23,
            "ground_truth": {**source[0]["ground_truth"], "problem": "Different problem."},
            "generation": "Unrelated reasoning.</think><answer>24</answer>",
        })
        src = self.data_root / "baseline.json"
        save_json(src, source)
        output = stitch_composed_sft("math", "hint_reference_composed", 2, "sft_train", src)
        records = load_json(output)
        self.assertEqual(len(records), 4)
        self.assertEqual([r["hinted_subparts"] for r in records], [[], [1], [2], [1, 2]])
        for record in records:
            user = next(m["content"] for m in record["prompt"] if m["role"] == "user")
            self.assertNotIn("Unrelated reasoning", record["generation"])
            self.assertTrue(record["correct"])
            for i, index in enumerate(record["source_indices"], 1):
                if i in record["hinted_subparts"]:
                    solution = f"New solution for {index}.\nFinal step for {index}."
                    self.assertIn(f"Solution to Subpart {i}:\n{solution}", user)
                    self.assertIn(f"For subpart {i}, an expert has provided the solution which I will use as is.",
                                  record["generation"])
                    self.assertNotIn(solution, record["generation"])
                    self.assertNotIn(f"Add one to {index}.", record["generation"])
                    # No \boxed{} in this solution: the trace's own answer is kept.
                    self.assertIn(f"<answer_{i}> {index + 1} </answer_{i}>", record["generation"])
                else:
                    self.assertIn(f"Subpart {i}: Add one to {index}.", record["generation"])
            self.assertNotIn("Old hints", record["generation"])

    def test_hinted_math_answer_is_the_expert_box_unless_the_grader_rejects_it(self):
        task = get_task("math")
        boxes = {23: "24", 42: "\\text{bad}"}
        problems = [
            {"index": i, "problem": f"Compute {i} + 1.", "answer": str(i + 1), "level": "Level 1",
             "variant": "Algebra", "prefix_hints": {"hint_1": f"So it is $\\boxed{{{boxes[i]}}}$."}}
            for i in (23, 42)
        ]
        save_json(self.data_root / "math" / "problems" / "sft_train.json", problems)
        src = self.data_root / "baseline.json"
        save_json(src, [{"index": i, "ground_truth": task.get_ground_truth(p), "correct": True,
                         "generation": f"Add one.</think><answer>{p['answer']}.0</answer>"}
                        for i, p in enumerate(problems)])
        records = load_json(stitch_composed_sft("math", "hint_reference_composed", 2, "sft_train", src))
        self.assertEqual(len(records), 4)
        both = records[-1]
        self.assertEqual(both["hinted_subparts"], [1, 2])
        answers = dict(zip(both["source_indices"], re.findall(r"<answer_\d> (.*?) </answer_\d>", both["generation"])))
        self.assertEqual(answers, {23: "24", 42: "43.0"})

    def test_ac_stitch_uses_the_no_hint_groups_with_every_hint_subset(self):
        problems = countdown_problems(8)
        for p in problems:
            p["hint_exprs"] = [p["answer"]]
        save_json(self.data_root / "countdown" / "problems" / "sft_train.json", problems)
        src = self.data_root / "baseline.json"
        save_json(src, self.countdown_source(problems, {0, 1, 3, 4, 6, 7}, reasoning="Unaided reasoning for"))
        base = load_json(stitch_composed_sft("countdown", "no_hint_reference_composed", 2, "sft_train", src,
                                             seed=5, output_path=self.data_root / "base.json"))
        records = load_json(stitch_composed_sft("countdown", "hint_reference_composed", 2, "sft_train", src,
                                                seed=5, output_path=self.data_root / "ac.json"))
        self.assertEqual(len(base), 3)
        self.assertEqual(len(records), 3 * 4)
        task = get_task("countdown")
        for group_index, group in enumerate(base):
            rows = [r for r in records if r["source_index"] == group_index]
            self.assertEqual([r["hinted_subparts"] for r in rows], [[], [1], [2], [1, 2]])
            for row in rows:
                self.assertEqual(row["source_indices"], group["source_indices"])
                self.assertEqual(row["ground_truth"], group["ground_truth"])
                self.assertEqual(row["hint_level"], len(row["hinted_subparts"]))
                self.assertTrue(row["correct"])
                self.assertEqual(row["token_count"], 20)
                for i, index in enumerate(row["source_indices"], 1):
                    if i in row["hinted_subparts"]:
                        self.assertIn(f"For subpart {i}, an expert has provided the solution which I will use as is.",
                                      row["generation"])
                        self.assertNotIn(f"Unaided reasoning for {index} + 1.", row["generation"])
                    else:
                        self.assertIn(f"Subpart {i}: Unaided reasoning for {index} + 1.", row["generation"])
                    self.assertIn(f"<answer_{i}> {index} + 1 </answer_{i}>", row["generation"])
        self.assertEqual(len(ComposedTask(task).filter_for_sft(records)), len(records))

    def test_leetcode_subparts_use_the_task_prompt_fields_and_gold_code_hints(self):
        problems = leetcode_problems(4)
        for split in ("eval", "rl_val"):
            save_json(self.data_root / "leetcode" / "problems" / f"{split}.json", problems)
        method = Method.load("hint_reference_composed", "leetcode")
        json_records = load_json(create_prompts("leetcode", "hint_reference_composed", split_name="eval", compose_k=2))
        parquet = create_prompts("leetcode", "hint_reference_composed", split_name="rl_val", compose_k=2)
        rendered = load_prompts(parquet, template=method.load_template("leetcode", "rl"))
        self.assertEqual(len(json_records), 2 * 4)
        for content in (json_records[3]["prompt"][1]["content"], rendered[3]["prompt"][0]["content"]):
            for i in json_records[3]["source_indices"]:
                self.assertIn(f"Return {i} plus x. Example: {{'x': 1}}", content)
                self.assertIn(f"def f{i}(self, x: int) -> int:", content)
                self.assertIn(f"Solution to Subpart", content)
                self.assertIn(f"```python\nclass Solution:\n    def f{i}(self, x):\n        return x + {i}\n```", content)
            self.assertIn("complete Python file", content)
            self.assertIn("in O(1) time complexity", content)
            self.assertNotRegex(content, r"\{(problem|interface|runtime|answer_kind|hint_sequence|subproblems)\}")
        gt = json_records[0]["ground_truth"]
        self.assertEqual([sub["entry"] for sub in gt["subproblems"]],
                         [f"Solution().f{i}" for i in gt["source_indices"]])
        no_hint = load_json(create_prompts("leetcode", "no_hint_reference_composed", split_name="eval", compose_k=2))
        self.assertEqual([r["source_indices"] for r in no_hint], [r["source_indices"] for r in json_records[::4]])
        self.assertIn("in O(1) time complexity", no_hint[0]["prompt"][1]["content"])

    def test_leetcode_stitch_grades_in_batch_calls(self):
        task = get_task("leetcode")
        problems = leetcode_problems(5)
        save_json(self.data_root / "leetcode" / "problems" / "sft_train.json", problems)
        source = [{"index": p["index"], "ground_truth": task.get_ground_truth(p), "correct": True,
                   "generation": f" Add {p['index']}.\n</think>\n\n<answer>\n{p['gold']}  # own\n</answer>"}
                  for p in problems]
        src = self.data_root / "src.json"
        save_json(src, source)
        calls = []

        def fake_batch(primitives, generations):
            calls.append(len(generations))
            return [(f"x + {p['entry'][-1]}" in g, {}) for p, g in zip(primitives, generations)]

        with patch.object(type(task), "check_correctness_batch", lambda self, ps, gs: fake_batch(ps, gs)):
            output = stitch_composed_sft("leetcode", "hint_reference_composed", 2, "sft_train", src)
        records = load_json(output)
        self.assertEqual(len(records), 2 * 4)
        # One call re-grades the traces, one grades every subpart of every stitched record.
        self.assertEqual(calls, [5, 2 * 4 * 2])
        hinted = next(r for r in records if r["hinted_subparts"] == [1])
        self.assertIn("For subpart 1, an expert has provided the solution which I will use as is.",
                      hinted["generation"])
        gold = next(p["gold"] for p in problems if p["index"] == hinted["source_indices"][0])
        self.assertIn(f"<answer_1> {gold} </answer_1>", hinted["generation"])
        self.assertIn("# own </answer_2>", hinted["generation"])
        self.assertNotIn("```", hinted["generation"])

    def test_expert_solution_answer_per_task(self):
        self.assertEqual(expert_solution_answer("math", "So $x=\\frac{1}{2}$ and $\\boxed{\\frac{1}{2}}$."),
                         "\\frac{1}{2}")
        self.assertIsNone(expert_solution_answer("math", "No box here."))
        self.assertEqual(expert_solution_answer("leetcode", "```python\nclass Solution:\n    pass\n```"),
                         "class Solution:\n    pass")
        self.assertEqual(expert_solution_answer("countdown", " (1 + 2) * 3 "), "(1 + 2) * 3")

    def test_requires_k_and_rejects_unsupported_task(self):
        with self.assertRaises(ValueError):
            create_prompts("countdown", method_name="no_hint_reference_composed", split_name="eval")
        with self.assertRaises(FileNotFoundError):
            create_prompts("sql", method_name="no_hint_reference_composed", split_name="eval", compose_k=2)


class ComposedGradingTests(unittest.TestCase):
    def test_batch_evaluation_uses_composed_grading(self):
        from pipeline.commands.inference import evaluate

        task = get_task("countdown")
        primitive = {"subproblems": [task.get_ground_truth(p) for p in countdown_problems(2)]}
        good = "<answer_1>0 + 1</answer_1><answer_2>1 + 1</answer_2>"
        bad = "<answer_1>0 + 1</answer_1><answer_2>1 * 1</answer_2>"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompts = root / "prompts.json"
            save_json(prompts, [{
                "index": 0, "ground_truth": primitive,
                "prompt": [{"role": "user", "content": "Solve both problems."}],
            }])
            for n in (1, 2):
                samples = [{"text": text} for text in (good, bad)[:n]]
                with patch("pipeline.commands.inference.Generator") as generator:
                    generator.return_value.generate_batched.return_value = [samples]
                    output = evaluate(
                        "countdown", "test-model", method_name="no_hint_reference_composed", compose_k=2,
                        prompts_path=prompts, output_path=root / f"eval{n}.json", num_samples=n,
                    )
                detail = load_json(output)["details"][0]
                if n == 1:
                    self.assertTrue(detail["correct"])
                    self.assertEqual(detail["subpart_correct"], [True, True])
                else:
                    self.assertEqual([s["correct"] for s in detail["samples"]], [True, False])
                    self.assertEqual(detail["samples"][1]["subpart_correct"], [True, False])

    def test_all_subparts_must_be_correct(self):
        task = get_task("countdown")
        subs = [task.get_ground_truth(p) for p in countdown_problems(2)]
        composed = ComposedTask(task)
        primitive = {"index": 0, "subproblems": subs}

        ok, meta = composed.check_correctness(primitive, "<answer_2> 1 + 1 </answer_2><answer_1> 0 + 1 </answer_1>")
        self.assertTrue(ok)
        ok, meta = composed.check_correctness(primitive, "<answer_1> 0 + 1 </answer_1><answer_2> 1 * 1 </answer_2>")
        self.assertFalse(ok)
        self.assertEqual(meta["subpart_correct"], [True, False])
        ok, meta = composed.check_correctness(primitive, "<answer> 0 + 1 </answer>")
        self.assertEqual(meta["error"], "no_answer_tag")

    def test_ac_training_routes_to_composed_reward_and_rl_partitions(self):
        from pipeline.commands.training import train_rl

        class LaunchCaptured(Exception):
            pass

        for task, reward_name in (("countdown", "compute_score"), ("leetcode", "compute_score_batch")):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                with patch("pipeline.core.method.DATA_ROOT", root):
                    method = Method.load("hint_reference_composed", task)
                    method.set_compose_k(2)
                    for split in ("rl_train", "rl_val"):
                        path = method.formatted_path(task, split)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.touch()
                    with patch("subprocess.run", side_effect=LaunchCaptured) as launch, \
                         self.assertRaises(LaunchCaptured):
                        train_rl(task, method_name="hint_reference_composed", compose_k=2,
                                 run_id="test", base_model=str(root / "base"),
                                 output_path=root / "output", wandb=False)
                    command = launch.call_args.args[0]
                    self.assertIn(f"custom_reward_function.path={REPO}/verl/recipe/shared/composed_reward.py", command)
                    self.assertIn("+method.name=hint_reference", command)
                    self.assertIn(f"+method.params.reward_function={reward_name}", command)
                    self.assertEqual("reward_model.reward_manager=batch" in command, task == "leetcode")
                    self.assertIn(f"+custom_reward_function.reward_kwargs.base_reward_path={REPO}/verl/recipe/{task}/reward_function.py", command)
                    self.assertIn("+custom_reward_function.reward_kwargs.base_reward_name=compute_score", command)
                    self.assertIn("+custom_reward_function.reward_kwargs.compose_aggregate=mean", command)
                    self.assertTrue(any("rl_train__hint_reference_composed__k2.parquet" in arg for arg in command))
                    self.assertTrue(any("rl_val__hint_reference_composed__k2.parquet" in arg for arg in command))
                    self.assertFalse(any("subpart_requests=" in arg for arg in command))
                    self.assertFalse(any("hint_penalty=" in arg for arg in command))

class ComposedRewardTests(unittest.TestCase):
    def setUp(self):
        self.reward = load_composed_reward()
        self.gt = {"num_subparts": 2, "subproblems": [
            {"numbers": [3, 1], "target": 4}, {"numbers": [5, 2], "target": 3}]}
        self.kwargs = {"base_reward_path": str(REPO / "verl/recipe/countdown/reward_function.py")}

    def score(self, answers, **kwargs):
        sol = "reasoning</think>\n\n" + answers
        return self.reward.compute_score("countdown", sol, self.gt, {}, **self.kwargs, **kwargs)

    def test_scores_each_subpart_with_base_scorer(self):
        both = self.score("<answer_1>3 + 1</answer_1>\n<answer_2>5 - 2</answer_2>")
        self.assertEqual((both["score"], both["correct"], both["n_subparts_correct"]), (1.0, True, 2))
        one = self.score("<answer_1>3 + 1</answer_1>\n<answer_2>5 + 2</answer_2>", compose_aggregate="min")
        self.assertEqual((one["score"], one["correct"], one["n_subparts_correct"]), (0.1, False, 1))
        mean = self.score("<answer_1>3 + 1</answer_1>\n<answer_2>5 + 2</answer_2>")
        self.assertAlmostEqual(mean["score"], 0.55)
        self.assertFalse(mean["correct"])
        self.assertEqual(sorted(both), sorted(one))

    def test_batch_scorer_scores_every_subpart_in_one_base_call(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "base.py"
            base.write_text(
                "CALLS = []\n"
                "def compute_score(data_sources, solution_strs, ground_truths, extra_infos=None, uids=None,\n"
                "                  format_score=0.1, **kwargs):\n"
                "    CALLS.append((list(solution_strs), list(uids)))\n"
                "    out = []\n"
                "    for s, gt in zip(solution_strs, ground_truths):\n"
                "        bad = '<answer>' not in s\n"
                "        ok = not bad and f\"<answer>{gt['want']}</answer>\" in s\n"
                "        out.append({'score': 1.0 if ok else (0.0 if bad else format_score),\n"
                "                    'correct': float(ok), 'malformed': float(bad), 'too_slow': 0.0})\n"
                "    return out\n")
            gt = {"num_subparts": 2, "subproblems": [{"want": "a"}, {"want": "b"}]}
            rollouts = ["t</think><answer_1>a</answer_1><answer_2>b</answer_2>",
                        "t</think><answer_1>a</answer_1><answer_2>c</answer_2>",
                        "t</think><answer_2>b</answer_2>"]
            results = self.reward.compute_score_batch(
                data_sources=["leetcode"] * 3, solution_strs=rollouts, ground_truths=[gt] * 3,
                extra_infos=[{}] * 3, uids=["u0", "u1", "u2"], base_reward_path=str(base))
            calls = self.reward._load_base(str(base), "compute_score").__globals__["CALLS"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], ["u0", "u0", "u1", "u1", "u2"])
        self.assertEqual([(r["score"], r["correct"], r["n_subparts_correct"]) for r in results],
                         [(1.0, True, 2), (0.55, False, 1), (0, False, 0)])
        self.assertTrue(results[2]["malformed"])
        self.assertEqual({tuple(sorted(r)) for r in results}.__len__(), 1)

    def test_rejects_malformed_answer_blocks(self):
        for answers in ("<answer_2>5 - 2</answer_2><answer_1>3 + 1</answer_1>",
                        "<answer_1>3 + 1</answer_1>",
                        "<answer_1>3 + 1</answer_1> junk <answer_2>5 - 2</answer_2>",
                        "<answer>3 + 1</answer>"):
            result = self.score(answers)
            self.assertEqual((result["score"], result["malformed"]), (0, True), answers)

    def test_hint_penalty_uses_total_hints_after_min(self):
        kwargs = {"base_reward_name": "compute_score_hint", "nested_request": True, "compose_aggregate": "min"}
        req = lambda i: f"<request>{i}</request>\n<response>sol</response>\n"

        def score(requests, answers="<answer_1>3 + 1</answer_1>\n<answer_2>5 - 2</answer_2>"):
            sol = "think " + "".join(requests) + "done</think>\n\n" + answers
            return self.reward.compute_score("countdown", sol, self.gt, {}, **self.kwargs, **kwargs)

        self.assertAlmostEqual(score([])["score"], 1.0)
        self.assertAlmostEqual(score([req(2)])["score"], 0.9)
        both = score([req(1), req(2)])
        self.assertAlmostEqual(both["score"], 0.8)
        self.assertEqual(both["num_hints"], 2)
        wrong = score([req(1)], "<answer_1>3 + 1</answer_1>\n<answer_2>5 + 2</answer_2>")
        self.assertEqual((wrong["score"], wrong["correct"]), (0.1, False))
        bad_id = score([req(3)])
        self.assertEqual((bad_id["score"], bad_id["malformed"]), (0, True))


if __name__ == "__main__":
    unittest.main()


GOOD_HINTED = ("Let me think.\n<request>2</request>\n<response>sol</response>\nDone.</think>\n"
               "<answer_1> 0 + 1 </answer_1>\n<answer_2> 1 + 1 </answer_2>")


class SubpartRequestTests(unittest.TestCase):
    def test_forced_cut_skips_leading_blank_boundary(self):
        from pipeline.core.generator import _keep_first_sentences
        text, cut = _keep_first_sentences(" \n\nSubpart 1 asks for x. Then y. Then z.", 1)
        self.assertTrue(cut)
        self.assertEqual(text.strip(), "Subpart 1 asks for x.")

    def test_strict_malformed_reasons(self):
        from pipeline.core.composed import composed_hint_malformed as check
        self.assertIsNone(check(GOOD_HINTED, 2))
        repeat = GOOD_HINTED.replace("Done.", "<request>2</request>\n<response>x</response>\nDone.")
        cases = {
            "request_id": [GOOD_HINTED.replace("<request>2", "<request>q2"),
                           GOOD_HINTED.replace("<request>2", "<request>3"),
                           GOOD_HINTED.replace("<request>2", "<request>")],
            "repeated_request": [repeat],
            "exhausted": [GOOD_HINTED.replace("sol", "No more hints available.")],
            "answer_block": [GOOD_HINTED.replace("<answer_2> 1 + 1 </answer_2>", "")],
            "grammar": [GOOD_HINTED.replace("Done.</think>", "Done.</think><think>more</think>")],
        }
        for reason, gens in cases.items():
            for gen in gens:
                self.assertEqual(check(gen, 2), reason, gen)

    def test_sft_filter_keeps_only_correct_and_clean(self):
        composed = ComposedTask(get_task("countdown"), subpart_requests=True)
        gt = {"num_subparts": 2}
        bad = GOOD_HINTED.replace("<request>2", "<request>")
        kept = composed.filter_for_sft([
            {"generation": GOOD_HINTED, "correct": True, "ground_truth": gt},
            {"generation": GOOD_HINTED, "correct": False, "ground_truth": gt},
            {"generation": bad, "correct": True, "ground_truth": gt},
        ], nested_request=True)
        self.assertEqual(len(kept), 1)

    def test_hint_pool_serves_by_id_once(self):
        from pipeline.core.generator import _HintPool
        pool = _HintPool(["s1", "s2"], subparts=2)
        self.assertEqual(pool.serve("x<request>2</request>"), "s2")
        self.assertIsNone(pool.serve("<request>2</request>"))   # repeat
        self.assertIsNone(pool.serve("<request>3</request>"))   # unknown id
        self.assertIsNone(pool.serve("<request></request>"))    # no id
        self.assertTrue(pool.has_more())
        self.assertEqual(pool.force(), ("<request>1</request>", "s1"))
        self.assertFalse(pool.has_more())

    def test_force_order_hardest_first(self):
        import random
        from pipeline.commands.inference import subpart_force_order
        from pipeline.core.generator import _HintPool
        self.assertEqual(subpart_force_order([0.9, 0.1, 0.5], 3, random.Random(0)), [2, 3, 1])
        pool = _HintPool(["a", "b", "c"], subparts=3, force_order=[3, 1, 2])
        self.assertEqual(pool.force()[0], "<request>3</request>")

    def test_forced_generation_names_subpart(self):
        """The async generator cuts the CoT, forces <request>i</request> for the
        scheduled subpart, serves its solution and stops at </answer_K>."""
        import asyncio
        from types import SimpleNamespace
        from pipeline.core.composed import composed_hint_malformed
        from pipeline.core.generator import AsyncGenerator, GenerationConfig

        class FakeTokenizer:
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                return "".join(m["content"] for m in msgs)

            def encode(self, text, add_special_tokens=False):
                return text.split()

        class FakeEngine:
            async def generate(self, prompt, params, request_id):
                if "<response>" not in prompt:
                    text = "First idea. Second idea. Third idea.</think>"
                else:
                    text = " Now done.</think>\n<answer_1> 0 + 1 </answer_1>\n<answer_2> 1 + 1 </answer_2>"
                yield SimpleNamespace(finished=True, outputs=[SimpleNamespace(
                    text=text, token_ids=text.split(), finish_reason="stop")])

        gen = AsyncGenerator(GenerationConfig(model_name="fake", nested_request=True,
                                              hint_transition=False, subpart_requests=2))
        gen._engine, gen._tokenizer = FakeEngine(), FakeTokenizer()
        prompt = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "<think>\n"}]
        out = asyncio.run(gen.generate_with_hints_async(
            [prompt], [{"hint_exprs": ["sol one", "sol two"]}], force_hints=[1], force_order=[[2]]))
        text = out[0][0]["text"]
        self.assertIn("<request>2</request>\n<response>sol two</response>", text)
        self.assertIn("Now let me work on Subpart 2.", text)
        self.assertTrue(text.endswith("</answer_2>"))
        self.assertEqual(out[0][0]["finish_reason"], "stop")
        self.assertIsNone(composed_hint_malformed(text, 2))

    def test_request_cut_follows_reasoning_on_that_subpart(self):
        from pipeline.core.generator import _subpart_request_cut
        tail = ("I'll do Subpart 1, then Subpart 2. For Subpart 1, compute x. It is 3. "
                "For Subpart 2, find y. Use z. Then w. More")
        cut, sid = _subpart_request_cut(tail, [2], 1)
        self.assertEqual((tail[:cut].split("For Subpart 2")[-1], sid), (", find y. Use z.", 2))
        cut, sid = _subpart_request_cut(tail, [1], 1)
        self.assertTrue(tail[:cut].endswith("compute x. It is 3."))
        self.assertIsNone(_subpart_request_cut(tail, [1], 2))  # would run into Subpart 2
        self.assertIsNone(_subpart_request_cut("For Subpart 2, find y", [2], 1))  # unfinished

    def test_model_request_points_at_discussed_subpart(self):
        from pipeline.core.generator import _HintPool, _align_subpart_request
        pool = _HintPool(["s1", "s2"], subparts=2)
        text = "<response>x</response>\nFor Subpart 1, hmm.\n<request>2</request>"
        self.assertTrue(_align_subpart_request(text, pool).endswith("<request>1</request>"))
        pool.given.add(1)
        self.assertEqual(_align_subpart_request(text, pool), text)

    def test_forced_request_waits_for_scheduled_subpart(self):
        import asyncio
        import re
        from types import SimpleNamespace
        from pipeline.core.generator import AsyncGenerator, GenerationConfig

        class FakeTokenizer:
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                return "".join(m["content"] for m in msgs)

            def encode(self, text, add_special_tokens=False):
                return text.split()

        class FakeEngine:
            async def generate(self, prompt, params, request_id):
                if "<response>" not in prompt:
                    text = ("For Subpart 1, compute x. It is 3. So x is 3. Done with it. "
                            "For Subpart 2, find y. Try a. Try b. Try c. Try d.</think>")
                else:
                    text = " Now done.</think>\n<answer_1> 0 + 1 </answer_1>\n<answer_2> 1 + 1 </answer_2>"
                yield SimpleNamespace(finished=True, outputs=[SimpleNamespace(
                    text=text, token_ids=text.split(), finish_reason="stop")])

        gen = AsyncGenerator(GenerationConfig(model_name="fake", nested_request=True,
                                              hint_transition=False, subpart_requests=2))
        gen._engine, gen._tokenizer = FakeEngine(), FakeTokenizer()
        prompt = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "<think>\n"}]
        text = asyncio.run(gen.generate_with_hints_async(
            [prompt], [{"hint_exprs": ["sol one", "sol two"]}], force_hints=[1],
            force_order=[[2]]))[0][0]["text"]
        before = text.split("<request>2</request>")[0]
        self.assertIn("So x is 3.", before)
        self.assertEqual(re.findall(r"Subpart (\d)", before)[-1], "2")
        self.assertIn("find y. Try a.", before)
        self.assertNotIn("<request>1</request>", text)
