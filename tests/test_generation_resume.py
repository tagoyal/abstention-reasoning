import asyncio
import copy
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pipeline import commands
from pipeline.__main__ import main
from pipeline.commands import inference
from pipeline.core.generation_checkpoint import GenerationCheckpoint, _atomic_save
from pipeline.core.generator import AsyncGenerator, GenerationConfig
from pipeline.core.io import load_json, save_json
from pipeline.tasks import get_task


class InlinePool:
    def __init__(self, **kwargs):
        pass

    def map(self, fn, values):
        return map(fn, values)


class SimpleTask:
    system_message = None

    def check_correctness(self, primitive, text):
        return "WRONG" not in text, {"predicted_answer": "1"}

    def check_correctness_batch(self, primitives, texts):
        return [self.check_correctness(p, t) for p, t in zip(primitives, texts)]

    def compute_metrics(self, details):
        return {"accuracy": sum(d["correct"] for d in details) / max(len(details), 1)}

    def format_metrics(self, metrics, model):
        return str(metrics)


class Backend:
    def __init__(self, config, state):
        self.config, self.state = config, state

    def close(self):
        self.state["closed"] += 1

    def _rows(
        self, prompts, gts=None, force_hints=0, force_order=None, num_samples=None
    ):
        if self.state.get("fail_after") == len(self.state["calls"]):
            raise RuntimeError("interrupted")
        seed = self.config.seed
        self.state["calls"].append(
            [
                (p[0]["content"], seed, self.config.request_offset + i)
                for i, p in enumerate(prompts)
            ]
        )
        rows = []
        for i, prompt in enumerate(prompts):
            key = int(prompt[0]["content"].removeprefix("p"))
            hints = force_hints[i] if isinstance(force_hints, list) else force_hints
            order = force_order[i] if force_order is not None else [1, 2]
            row = []
            for sample in range(num_samples or self.config.num_samples):
                position = self.config.request_offset + i
                wrong = (position % 2 if gts is not None else sample % 2) != 0
                if key in self.state.get("drop", []):
                    wrong = True
                if self.state.get("retry"):
                    wrong = key % 2 == 1 and (seed is None or seed < 1000)
                requests = "".join(
                    f"<request>{sid}</request>\n<response>hint</response>\n"
                    for sid in order[:hints]
                )
                text = f"Seed {seed}, slot {position}, sample {sample}. {requests}Done.</think>"
                if gts is not None and "subproblems" in gts[i]:
                    text += (
                        "<answer_1>1+1</answer_1>"
                        f"<answer_2>{'2*1' if wrong else '2+1'}</answer_2>"
                    )
                else:
                    text += f"<answer>{'WRONG' if wrong else '1'}</answer>"
                row.append(
                    {
                        "text": text,
                        "finish_reason": "length"
                        if wrong and self.state.get("retry")
                        else "stop",
                        "token_count": 10,
                        **(
                            {
                                "num_hints": hints,
                                "turns": hints + 1,
                                "total_token_count": 12,
                            }
                            if gts is not None
                            else {}
                        ),
                    }
                )
            rows.append(row)
        return rows

    def generate(self, prompts):
        return self._rows(prompts)

    def generate_with_hints(self, prompts, gts, **kwargs):
        return self._rows(prompts, gts, num_samples=1, **kwargs)

    def generate_batched(self, prompts, callback=None):
        return self._batched(prompts, None, callback)

    def generate_with_hints_batched(self, prompts, gts, callback=None):
        return self._batched(prompts, gts, callback)

    def _batched(self, prompts, gts, callback):
        rows = []
        for start in range(0, len(prompts), self.config.batch_size):
            chunk = prompts[start : start + self.config.batch_size]
            results = (
                self._rows(chunk)
                if gts is None
                else self._rows(
                    chunk, gts[start : start + self.config.batch_size], num_samples=1
                )
            )
            rows.extend(results)
            if callback:
                callback(start // self.config.batch_size, results)
        return rows

    async def generate_async(self, prompts, num_samples=1):
        return self._rows(prompts, num_samples=num_samples)

    async def generate_with_hints_async(self, prompts, gts, **kwargs):
        return self._rows(prompts, gts, num_samples=1, **kwargs)


class GenerationResumeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.prompts = self.root / "prompts.json"
        self.rows = [
            {
                "index": i,
                "source_index": 100 + i,
                "hint_level": i % 3,
                "ground_truth": {"hint_exprs": ["hint"], "answer": "1"},
                "prompt": [{"role": "user", "content": f"p{i}"}],
            }
            for i in range(5)
        ]
        save_json(self.prompts, self.rows)
        pool = patch("concurrent.futures.ThreadPoolExecutor", InlinePool)
        pool.start()
        self.addCleanup(pool.stop)

    def state(self, **kwargs):
        return {"calls": [], "closed": 0, **kwargs}

    def run_command(self, command, output, state, task=None, **options):
        with (
            patch.object(
                inference,
                "Generator",
                side_effect=lambda config: Backend(config, state),
            ),
            patch.object(
                inference,
                "AsyncGenerator",
                side_effect=lambda config: Backend(config, state),
            ),
            patch.object(inference, "get_task", return_value=task or SimpleTask()),
            redirect_stdout(io.StringIO()),
        ):
            path = getattr(commands, command)(
                task_name=options.pop("task_name", "countdown"),
                model_name="fake",
                prompts_path=self.prompts,
                output_path=output,
                batch_size=options.pop("batch_size", 2),
                checkpoint_every=options.pop("checkpoint_every", 2),
                **options,
            )
        result = load_json(path)
        if isinstance(result, dict):
            result.pop("timestamp", None)
        return result

    def test_interrupted_runs_match_uninterrupted_across_backends_and_tasks(self):
        names = iter(("math", "sql", "countdown", "leetcode") * 2)
        for command in ("generate", "evaluate"):
            for use_async in (False, True):
                for multi_turn in (False, True):
                    with self.subTest(
                        command=command, async_=use_async, multi_turn=multi_turn
                    ):
                        options = {
                            "task_name": next(names),
                            "use_async": use_async,
                            "multi_turn": multi_turn,
                            "num_samples": 2,
                        }
                        tag = f"{command}-{use_async}-{multi_turn}"
                        baseline = self.run_command(
                            command,
                            self.root / f"{tag}-baseline.json",
                            self.state(),
                            **options,
                        )
                        output = self.root / f"{tag}-resumed.json"
                        interrupted = self.state(fail_after=1)
                        with self.assertRaisesRegex(RuntimeError, "interrupted"):
                            self.run_command(command, output, interrupted, **options)
                        completed = {
                            item for call in interrupted["calls"] for item in call
                        }
                        resumed = self.state()
                        self.assertEqual(
                            self.run_command(command, output, resumed, **options),
                            baseline,
                        )
                        newly_generated = {
                            item for call in resumed["calls"] for item in call
                        }
                        self.assertFalse(completed & newly_generated)
                        cached = self.state(fail_after=0)
                        self.assertEqual(
                            self.run_command(command, output, cached, **options),
                            baseline,
                        )
                        self.assertFalse(cached["calls"])
                        details = (
                            baseline["details"] if command == "evaluate" else baseline
                        )
                        self.assertEqual([r["index"] for r in details], list(range(5)))
                        self.assertEqual(
                            [r["source_index"] for r in details], list(range(100, 105))
                        )
                        if use_async:
                            self.assertGreater(interrupted["closed"], 0)

    def test_truncation_retries_resume_the_original_round_and_seed(self):
        for use_async in (False, True):
            with self.subTest(async_=use_async):
                options = {
                    "use_async": use_async,
                    "retry_truncated": True,
                    "max_retries": 1,
                    "num_samples": 1,
                }
                baseline = self.run_command(
                    "generate",
                    self.root / f"retry-{use_async}-base.json",
                    self.state(retry=True),
                    **options,
                )
                output = self.root / f"retry-{use_async}.json"
                # Three initial batches, followed by the retry call.
                interrupted = self.state(retry=True, fail_after=3)
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    self.run_command("generate", output, interrupted, **options)
                resumed = self.state(retry=True)
                self.assertEqual(
                    self.run_command("generate", output, resumed, **options), baseline
                )
                self.assertTrue(
                    all(
                        seed == 1042 for call in resumed["calls"] for _, seed, _ in call
                    )
                )
                self.assertTrue(all(r["finish_reason"] == "stop" for r in baseline))

    def test_dropped_incorrect_samples_are_not_generated_again_on_resume(self):
        output = self.root / "drop.json"
        options = {
            "use_async": True,
            "num_samples": 2,
            "sample_strategy": "random_correct",
        }
        state = self.state(drop=[0, 1], fail_after=1)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_command("generate", output, state, **options)
        resumed = self.state(drop=[0, 1])
        records = self.run_command("generate", output, resumed, **options)
        self.assertEqual([r["index"] for r in records], [2, 3, 4])
        self.assertFalse(
            {"p0", "p1"} & {p for call in resumed["calls"] for p, _, _ in call}
        )

    def test_ranked_hint_schedule_uses_original_pending_set_after_restart(self):
        probe = self.root / "probe.json"
        profile = [{"index": i, "pass_rate": i / 4, "num_samples": 4} for i in range(5)]
        save_json(probe, profile)
        options = {
            "hint_schedule_from": probe,
            "hint_target_fraction": 0.6,
            "max_hints": 1,
        }
        baseline = self.run_command(
            "generate",
            self.root / "rank-base.json",
            self.state(),
            **options,
        )
        output = self.root / "rank.json"
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_command("generate", output, self.state(fail_after=1), **options)
        resumed = self.run_command("generate", output, self.state(), **options)
        self.assertEqual(resumed, baseline)
        self.assertEqual([r["num_hints"] for r in resumed], [1, 1, 1, 0, 0])
        profile[0]["pass_rate"] = 1
        save_json(probe, profile)
        with self.assertRaisesRegex(ValueError, "configuration"):
            self.run_command("generate", output, self.state(fail_after=0), **options)

    def test_explicit_incorrect_retry_imports_sharded_output_and_keeps_correct_rows(
        self,
    ):
        output = self.root / "legacy.json"
        original = self.run_command(
            "generate",
            output,
            self.state(retry=True),
            use_async=True,
        )
        save_json(output, original, max_shard_bytes=1)
        self.assertFalse(output.exists())
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_command(
                "generate",
                output,
                self.state(retry=True, fail_after=0),
                use_async=True,
                retry_incorrect=True,
            )
        state = self.state(retry=True)
        result = self.run_command(
            "generate",
            output,
            state,
            use_async=True,
            retry_incorrect=True,
        )
        self.assertEqual(
            [p for call in state["calls"] for p, _, _ in call], ["p1", "p3"]
        )
        for i in (0, 2, 4):
            self.assertEqual(result[i], original[i])

    def test_oversampling_resumes_each_round_without_checkpoint_conflicts(self):
        options = {"use_async": True, "target_correct_rate": 1.0, "max_oversample": 2}
        baseline = self.run_command(
            "generate_until_target",
            self.root / "oversample-base.json",
            self.state(retry=True),
            **options,
        )
        output = self.root / "oversample.json"
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_command(
                "generate_until_target",
                output,
                self.state(retry=True, fail_after=3),
                **options,
            )
        resumed = self.state(retry=True)
        self.assertEqual(
            self.run_command("generate_until_target", output, resumed, **options),
            baseline,
        )
        self.assertTrue(
            all(seed == 1042 for call in resumed["calls"] for _, seed, _ in call)
        )
        self.assertTrue(all(r["correct"] for r in baseline))

    def test_legacy_opt_out_and_invalid_checkpoint_interval(self):
        output = self.root / "no-checkpoints.json"
        state = self.state()
        self.run_command("evaluate", output, state, use_async=True, checkpoint_every=0)
        self.assertEqual(len(state["calls"]), 1)
        self.assertFalse((self.root / ".no-checkpoints.json.partial").exists())
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            self.run_command(
                "evaluate",
                self.root / "negative.json",
                self.state(fail_after=0),
                checkpoint_every=-1,
            )

    def test_composed_forcing_and_subpart_metadata_survive_resume(self):
        subs = [
            {"numbers": [i, 1], "target": i + 1, "answer": f"{i}+1"} for i in (1, 2)
        ]
        for row in self.rows:
            row.pop("source_index")
            row["source_indices"] = [row["index"] * 2, row["index"] * 2 + 1]
            row["ground_truth"] = {"subproblems": subs, "hint_exprs": ["1+1", "2+1"]}
        save_json(self.prompts, self.rows)
        options = {
            "task": get_task("countdown"),
            "method_name": "sys_2_continue_composed",
            "compose_k": 2,
            "use_async": True,
            "num_samples": 2,
            "force_hints_distribution": {1: 1.0},
            "sample_strategy": "random_correct",
        }
        baseline = self.run_command(
            "generate",
            self.root / "composed-base.json",
            self.state(),
            **options,
        )
        output = self.root / "composed.json"
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_command("generate", output, self.state(fail_after=1), **options)
        resumed = self.run_command("generate", output, self.state(), **options)
        self.assertEqual(resumed, baseline)
        self.assertEqual(len(resumed), 5)
        for row in resumed:
            self.assertEqual(row["subpart_pass_rates"], [1, 0.5])
            self.assertEqual(row["metadata"]["subpart_correct"], [True, True])
            self.assertEqual(row["pass_rate"], 0.5)
            self.assertEqual(row["num_hints"], 1)

    def test_changed_settings_prompts_and_corrupt_chunks_fail_before_generation(self):
        output = self.root / "mismatch.json"
        self.run_command("evaluate", output, self.state(), use_async=True)
        state = self.state(fail_after=0)
        with self.assertRaisesRegex(ValueError, "configuration"):
            self.run_command(
                "evaluate", output, state, use_async=True, temperature=0.25
            )
        changed = copy.deepcopy(self.rows)
        changed[0]["ground_truth"]["answer"] = "2"
        save_json(self.prompts, changed)
        with self.assertRaisesRegex(ValueError, "configuration"):
            self.run_command("evaluate", output, state, use_async=True)
        save_json(self.prompts, self.rows + [self.rows[0]])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.run_command("evaluate", output, state, use_async=True)
        save_json(self.prompts, self.rows)
        chunk = next(
            (self.root / ".mismatch.json.partial").rglob("00000000-00000002.json")
        )
        saved = load_json(chunk)
        saved["results"].pop()
        save_json(chunk, saved)
        with self.assertRaisesRegex(ValueError, "corrupted"):
            self.run_command("evaluate", output, state, use_async=True)
        self.assertFalse(state["calls"])

    def test_missing_chunk_is_regenerated_without_duplicate_records(self):
        output = self.root / "missing.json"
        baseline = self.run_command("evaluate", output, self.state(), use_async=True)
        chunk = next(
            (self.root / ".missing.json.partial").rglob("00000002-00000004.json")
        )
        chunk.unlink()
        state = self.state()
        self.assertEqual(
            self.run_command("evaluate", output, state, use_async=True), baseline
        )
        self.assertEqual(
            [p for call in state["calls"] for p, _, _ in call], ["p2", "p3"]
        )

    def test_incomplete_backend_results_are_not_published_or_cached(self):
        output = self.root / "incomplete.json"
        with (
            patch.object(
                Backend, "_rows", return_value=[[{"text": "only one prompt"}]]
            ),
            self.assertRaisesRegex(ValueError, "Incomplete"),
        ):
            self.run_command("evaluate", output, self.state(), use_async=True)
        self.assertFalse(output.exists())
        self.assertFalse(
            list(
                (self.root / ".incomplete.json.partial").rglob("00000000-00000002.json")
            )
        )

    def test_legacy_output_rejects_duplicate_and_unknown_prompt_ids(self):
        for indices in ([0, 0], [999]):
            with self.subTest(indices=indices):
                output = self.root / f"invalid-{len(indices)}.json"
                save_json(output, [{"index": i, "correct": True} for i in indices])
                with self.assertRaisesRegex(ValueError, "duplicate or unknown"):
                    self.run_command("generate", output, self.state(fail_after=0))

    def test_atomic_save_retains_previous_file_when_write_is_interrupted(self):
        path = self.root / "checkpoint.json"
        _atomic_save(path, {"complete": True})

        def partial_write(temporary, value):
            temporary.write_text("{")
            raise RuntimeError("interrupted")

        with (
            patch(
                "pipeline.core.generation_checkpoint.save_json",
                side_effect=partial_write,
            ),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            _atomic_save(path, {"complete": False})
        self.assertEqual(load_json(path), {"complete": True})
        self.assertFalse(list(self.root.glob("*.tmp")))

    def test_cli_exposes_checkpoint_size_for_both_commands(self):
        for command in ("generate", "evaluate"):
            with self.subTest(command=command):
                argv = [
                    "pipeline",
                    command,
                    "--task",
                    "countdown",
                    "--model",
                    "fake",
                    "--prompts",
                    str(self.prompts),
                    "--output",
                    str(self.root / "output.json"),
                    "--checkpoint-every",
                    "3",
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(commands, command) as called,
                ):
                    main()
                self.assertEqual(called.call_args.kwargs["checkpoint_every"], 3)

    def test_actual_async_generator_keeps_seeds_and_forcing_path_across_chunks(self):
        prompts = [r["prompt"] for r in self.rows[:4]]
        gts = [r["ground_truth"] for r in self.rows[:4]]
        for hinted in (False, True):
            with self.subTest(hinted=hinted):

                async def run(every, hinted=hinted):
                    config = GenerationConfig(model_name="fake", seed=19)
                    generator = AsyncGenerator(config)
                    seen = []

                    async def generate(formatted, params, request_id):
                        seen.append(params.seed)
                        completion = SimpleNamespace(
                            text="Done.</think><answer>1</answer>",
                            finish_reason="stop",
                            token_ids=[1],
                        )
                        yield SimpleNamespace(outputs=[completion], finished=True)

                    generator._get_engine = AsyncMock(
                        return_value=SimpleNamespace(generate=generate)
                    )
                    generator._get_tokenizer = AsyncMock(
                        return_value=SimpleNamespace(encode=list)
                    )
                    generator._format_prompt = lambda messages, tokenizer: messages
                    generator._sampling_params = lambda **kwargs: SimpleNamespace(
                        **kwargs
                    )
                    checkpoint = GenerationCheckpoint(
                        self.root / f"actual-{hinted}-{every}.json",
                        "evaluate",
                        self.rows[:4],
                        config,
                        {},
                        every,
                    )
                    wrapped = checkpoint.wrap(generator, config)
                    if hinted:
                        results = await wrapped.generate_with_hints_async(
                            prompts,
                            gts,
                            force_hints=[0, 0, 1, 0],
                        )
                    else:
                        results = await wrapped.generate_async(prompts)
                    self.assertEqual(config.seed, 19)
                    self.assertEqual(config.request_offset, 0)
                    self.assertFalse(config.force_text_based_hints)
                    return results, sorted(seen)

                with redirect_stdout(io.StringIO()):
                    unchunked = asyncio.run(run(0))
                    chunked = asyncio.run(run(2))
                self.assertEqual(chunked, unchunked)
                if not hinted:
                    self.assertEqual(chunked[1], [19, 20, 21, 22])
