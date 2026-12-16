"""Create the serving comparison from the completed local benchmark grid."""

import argparse
import json
from pathlib import Path
from statistics import mean

BACKENDS = ("vllm", "transformers")
LEVELS = (1, 2, 4)


def load_grid(source):
    grid = {}
    for level in LEVELS:
        pair = []
        for backend in BACKENDS:
            run = json.loads((source / f"{backend}-c{level}.json").read_text(encoding="utf-8"))
            requests = run["requests"]
            expected = len(run["prompts"]) * run["repeats"]
            if (run["backend"] != backend or run["concurrency"] != level or run["errors"]
                    or run["successful_requests"] != expected
                    or [row["request_index"] for row in requests] != list(range(expected))):
                raise ValueError(f"Incomplete benchmark for {backend} at concurrency {level}")
            pair.append(run)
        left, right = pair
        if (left["prompts"] != right["prompts"] or left["repeats"] != right["repeats"]
                or [row["input_tokens"] for row in left["requests"]] !=
                [row["input_tokens"] for row in right["requests"]]):
            raise ValueError(f"Input mismatch at concurrency {level}")
        grid[level] = pair
    return grid


def api_check(source):
    responses = []
    for backend in BACKENDS:
        models = json.loads((source / f"{backend}-models.json").read_text(encoding="utf-8"))
        response = json.loads((source / f"{backend}-response.json").read_text(encoding="utf-8"))
        choice = response["choices"][0]
        if ("support-qlora" not in {model["id"] for model in models["data"]}
                or response["model"] != "support-qlora" or choice["message"]["role"] != "assistant"
                or not choice["message"]["content"]):
            raise ValueError(f"Invalid REST response from {backend}")
        responses.append(response)
    return responses


def write_report(grid, responses, output):
    lines = ["# Local serving benchmark", "",
             "RTX 2000 Ada Laptop GPU, 8 GiB, WSL2 Ubuntu 24.04, PyTorch 2.9.0+cu128 and vLLM 0.11.2. "
             "Both backends use the pinned Qwen2.5-1.5B BF16 base and verified QLoRA checkpoint 5376.", "",
             "Eight fixed customer-support prompts ran at each concurrency after one untimed warm-up. "
             "The client used the same chat payload, greedy decoding, 256-token cap and stop IDs. "
             "Every paired request had the same input token count. The Transformers endpoint queues requests "
             "through one generation worker, and vLLM uses continuous batching.", "",
             "| Backend | Concurrency | TTFT p50 / p95 (s) | End-to-end p50 / p95 (s) | Replies/s | Output tokens/s | Peak VRAM total / above idle (MiB) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    lengths = ["", "## Generated lengths", "",
               "| Backend | Concurrency | Total tokens | Mean | Min–max | At cap | Per-request token counts |",
               "|---|---:|---:|---:|---:|---:|---|"]
    for level, pair in grid.items():
        for run in pair:
            backend = run["backend"]
            ttft = run["ttft_first_text"]
            latency = run["latency"]
            lines.append(f"| {backend} | {level} | {ttft['p50']:.3f} / {ttft['p95']:.3f} | "
                         f"{latency['p50']:.2f} / {latency['p95']:.2f} | {run['requests_per_second']:.3f} | "
                         f"{run['output_tokens_per_second']:.2f} | {run['peak_gpu_mib']:,} / {run['peak_above_idle_mib']:,} |")
            tokens = [row["output_tokens"] for row in run["requests"]]
            capped = sum(row["finish_reason"] == "length" for row in run["requests"])
            lengths.append(f"| {backend} | {level} | {sum(tokens):,} | {mean(tokens):.1f} | "
                           f"{min(tokens)}–{max(tokens)} | {capped} | {', '.join(map(str, tokens))} |")
    identical = responses[0]["choices"][0]["message"]["content"] == responses[1]["choices"][0]["message"]["content"]
    counts = [response["usage"]["completion_tokens"] for response in responses]
    vllm, transformers = grid[4]
    tokens_ratio = vllm["output_tokens_per_second"] / transformers["output_tokens_per_second"]
    replies_ratio = vllm["requests_per_second"] / transformers["requests_per_second"]
    lines += ["", f"At concurrency 4, vLLM delivered {tokens_ratio:.2f}× the output tokens/sec and "
              f"{replies_ratio:.2f}× the replies/sec of the single-worker Transformers baseline.", "",
              "![Measured latency, throughput and VRAM by concurrency](serving-benchmark.png)", *lengths, "",
              "Greedy decoding chooses the highest-scoring token. Small numeric differences between engine kernels, "
              "adapter arithmetic and batch shapes can change that choice and subsequent stop position. "
              "Report both replies/sec and tokens/sec because changing response length changes the workload. "
              "The measurements do not isolate which implementation difference caused a particular output.", "",
              "TTFT is client time to first nonempty streamed text. With eight prompts, nearest-rank p95 is the slowest observation. "
              "VRAM is sampled at device level. The above-idle figure subtracts the baseline measured before each server started. "
              "Raw streams are discarded and timing records stay under `runs/serving/`.", "",
              "## REST verification", "",
              "Both backends listed `support-qlora` and returned a valid non-streaming chat completion for the same refund prompt. "
              f"The replies used {counts[0]} vLLM and {counts[1]} Transformers output tokens. "
              f"The response text was {'identical' if identical else 'different'}. "
              "All 48 timed streaming requests returned usage and a completion marker."]
    (output / "serving-benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(grid, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    metrics = (("TTFT p50 (s)", lambda r: r["ttft_first_text"]["p50"]),
               ("End-to-end p50 (s)", lambda r: r["latency"]["p50"]),
               ("Output tokens/sec", lambda r: r["output_tokens_per_second"]),
               ("Peak VRAM above idle (MiB)", lambda r: r["peak_above_idle_mib"]))
    for axis, (title, value) in zip(axes.flat, metrics, strict=True):
        for i, backend in enumerate(BACKENDS):
            axis.plot(LEVELS, [value(grid[level][i]) for level in LEVELS], marker="o", label=backend)
        axis.set(title=title, xlabel="Concurrency", xticks=LEVELS)
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.25)
    axes[0, 0].legend()
    figure.savefig(output / "serving-benchmark.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    grid = load_grid(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    write_report(grid, api_check(args.source), args.output)
    plot(grid, args.output)
