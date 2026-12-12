"""
ViDoRe v1 + v2 retrieval evaluation inside training ("lite": fixed subsets, ~10 min on 2 GPUs).

The benchmarks are only READ, through mteb's own loaders and from the local datasets cache; the only thing ever
written is the list of kept query / page ids (build_manifest). Benchmark data never enters training.

Lite subsets (fixed once, seed 0, stored as ids in training/configs/vidore_lite_ids.json):
  - queries: all, except ArxivQA / DocVQA / InfoVQA (one page per query: 200 queries drawn);
  - pages: the relevant pages of every kept query, plus random distractor pages up to the task's budget;
  - v2: one corpus per task shared by its 4 query languages, so it is encoded once (mteb encodes it 4 times).
    ESG and ESG-HL use the same page ids for different pages: they are two corpora.
Lite scores are higher than the official ones (fewer distractors): compare them with each other (step 0 =
starting checkpoint). Official numbers stay the full mteb evaluation.

Scoring is the one of the mteb evaluation of the released models: RGB pages, processor process_images /
process_texts, forward under bf16 autocast, MaxSim of the training loss on the zero-padded embeddings, nDCG@5 with
pytrec_eval, task score = mean over its language subsets, benchmark score = mean over tasks.

Where the benchmarks are read from (environment variables, all optional):
  VIDORE_DATASETS_CACHE     datasets cache holding ViDoRe v1 + v2 (default: ~/.cache/huggingface/datasets)
  VIDORE_V3_DATASETS_CACHE  datasets cache holding ViDoRe v3 (default: VIDORE_DATASETS_CACHE)
  VIDORE_LOCAL_DIR          folder of raw dataset repos (hf download vidore/<name> --repo-type dataset
                            --local-dir <dir>/<name>): a task found there is read from it (no network needed)
"""
import json
import os
import random
import time
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from transformers import TrainerCallback

from colpali_engine.loss.cached_contrastive_ministral import _compute_scores

BENCHMARKS = ["ViDoRe(v1)", "ViDoRe(v2)"]
BENCH_KEYS = {"ViDoRe(v1)": "vidore_v1", "ViDoRe(v2)": "vidore_v2", "ViDoRe(v3)": "vidore_v3"}
# datasets cache holding ViDoRe v1 + v2
VIDORE_DATASETS_CACHE = os.environ.get("VIDORE_DATASETS_CACHE") or os.path.expanduser("~/.cache/huggingface/datasets")
# ViDoRe v3 (~40 GB) can live on another disk
VIDORE_V3_DATASETS_CACHE = os.environ.get("VIDORE_V3_DATASETS_CACHE") or VIDORE_DATASETS_CACHE
# Optional folder of RAW dataset repos (hf download vidore/<name> --repo-type dataset --local-dir <dir>/<name>):
# a task whose repo is found there is read from that folder instead of the hub id (no network, no hub cache needed)
VIDORE_LOCAL_DIR = os.environ.get("VIDORE_LOCAL_DIR")
# task: (queries kept, None = all; pages kept, None = all)
LITE_PLAN = {
    "VidoreArxivQARetrieval": (200, 300),
    "VidoreDocVQARetrieval": (200, 300),
    "VidoreInfoVQARetrieval": (200, 300),
    "VidoreTabfquadRetrieval": (None, None),
    "VidoreTatdqaRetrieval": (None, None),
    "VidoreShiftProjectRetrieval": (None, 300),
    "VidoreSyntheticDocQAAIRetrieval": (None, 300),
    "VidoreSyntheticDocQAEnergyRetrieval": (None, 300),
    "VidoreSyntheticDocQAGovernmentReportsRetrieval": (None, 300),
    "VidoreSyntheticDocQAHealthcareIndustryRetrieval": (None, 300),
    "Vidore2EconomicsReportsRetrieval": (None, None),
    "Vidore2BioMedicalLecturesRetrieval": (None, 600),
    "Vidore2ESGReportsRetrieval": (None, 500),
    "Vidore2ESGReportsHLRetrieval": (None, 300),
}


def _rank_world():
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


@contextmanager
def _vidore_cache(path=VIDORE_DATASETS_CACHE):
    """mteb loads ViDoRe with load_dataset(): read it from `path` whatever HF_DATASETS_CACHE says (the training data
    may use another cache)."""
    import datasets
    previous = datasets.config.HF_DATASETS_CACHE
    datasets.config.HF_DATASETS_CACHE = path
    try:
        yield
    finally:
        datasets.config.HF_DATASETS_CACHE = previous


def _use_local_repo(task, local_dir=None):
    """Point the task to <local_dir>/<repo name> when that raw repo exists there (VIDORE_LOCAL_DIR). Returns the
    folder used, None if the task keeps its hub id."""
    local_dir = local_dir or VIDORE_LOCAL_DIR
    if not local_dir:
        return None
    folder = os.path.join(local_dir, str(task.metadata.dataset["path"]).split("/")[-1])
    if not os.path.isdir(folder):
        return None
    task.metadata.dataset["path"] = folder
    return folder


def _load_tasks(with_v3=False):
    """[(benchmark, task name, {subset: {"corpus", "queries", "relevant_docs"}})] for ViDoRe v1 and v2 (+ the public
    ViDoRe v3 tasks with with_v3), test split."""
    import mteb
    out = []
    for bench in BENCHMARKS + (["ViDoRe(v3)"] if with_v3 else []):
        with _vidore_cache(VIDORE_V3_DATASETS_CACHE if bench == "ViDoRe(v3)" else VIDORE_DATASETS_CACHE):
            for task in mteb.get_benchmark(bench).tasks:
                if str(task.metadata.dataset.get("path", "")).startswith("mteb-private"):
                    continue   # private ViDoRe v3 tasks (Telecom, Nuclear): not downloadable
                _use_local_repo(task)
                task.load_data()
                task.convert_v1_dataset_format_to_v2()
                out.append((bench, task.metadata.name, {sub: splits["test"] for sub, splits in task.dataset.items()}))
    assert sorted(name for b, name, _ in out if b != "ViDoRe(v3)") == sorted(LITE_PLAN), [name for _, name, _ in out]
    return out


def build_manifest(seed=0):
    """Draws the lite subsets: {task: {"benchmark", "corpus": [page ids], "queries": {subset: [query ids]}}}."""
    manifest = {"seed": seed, "plan": LITE_PLAN, "tasks": {}}
    for bench, name, subsets in _load_tasks():
        n_queries, n_pages = LITE_PLAN[name]
        rng = random.Random(f"{seed}-{name}")
        corpus_ids = list(next(iter(subsets.values()))["corpus"]["id"])
        assert all(list(s["corpus"]["id"]) == corpus_ids for s in subsets.values()), f"{name}: corpus differs by subset"
        queries, positives = {}, set()
        for sub, data in subsets.items():
            ids = sorted(data["queries"]["id"])
            if n_queries is not None:
                ids = sorted(rng.sample(ids, n_queries))
            queries[sub] = ids
            for q in ids:
                positives |= {d for d, rel in data["relevant_docs"][q].items() if rel > 0}
        pages = sorted(positives)
        if n_pages is not None and n_pages > len(pages):
            pages = sorted(pages + rng.sample(sorted(set(corpus_ids) - positives), n_pages - len(pages)))
        elif n_pages is None:
            pages = sorted(corpus_ids)
        manifest["tasks"][name] = {"benchmark": bench, "corpus": pages, "queries": queries}
    return manifest


def load_eval_sets(manifest_path=None, with_v3=False):
    """Eval sets, one per task: {"task", "benchmark", "corpus" (id, image), "subsets": {subset: (queries (id, text),
    qrels)}}. manifest_path=None: the full benchmarks (still one corpus encoding per task). with_v3 (full only): the
    public ViDoRe v3 tasks too (one corpus per task, shared by its languages)."""
    assert not (with_v3 and manifest_path), "ViDoRe v3 has no lite subsets"
    manifest = json.load(open(manifest_path))["tasks"] if manifest_path else None
    sets = []
    for bench, name, subsets in _load_tasks(with_v3):
        corpus = next(iter(subsets.values()))["corpus"]
        if manifest:
            keep = set(manifest[name]["corpus"])
            corpus = corpus.select([i for i, d in enumerate(corpus["id"]) if d in keep])
            assert len(corpus) == len(keep), name
        corpus = corpus.select_columns(["id", "image"])
        per_subset = {}
        for sub, data in subsets.items():
            queries = data["queries"]
            if manifest:
                keep_q = set(manifest[name]["queries"][sub])
                queries = queries.select([i for i, q in enumerate(queries["id"]) if q in keep_q])
                assert len(queries) == len(keep_q), (name, sub)
            qids = set(queries["id"])
            qrels = {q: dict(rels) for q, rels in data["relevant_docs"].items() if q in qids}
            per_subset[sub] = (queries.select_columns(["id", "text"]), qrels)
        sets.append({"task": name, "benchmark": bench, "corpus": corpus, "subsets": per_subset})
    return sets


class ViDoReEvaluator:
    """nDCG@5 of a model on the eval sets; under torch.distributed each rank takes whole tasks (balanced by
    pages) and the scores are gathered on every rank."""

    def __init__(self, processor, sets, batch_size=8, score_chunk_size=4, num_workers=4, query_suffix=""):
        self.processor = processor
        self.query_suffix = query_suffix          # e.g. 10 x "</s>": the query augmentation tokens of the training
        self.sets = sets
        self.batch_size = batch_size
        self.score_chunk_size = score_chunk_size
        self.num_workers = num_workers

    def _my_sets(self):
        rank, world = _rank_world()
        loads, owner = [0.0] * world, {}
        for s in sorted(self.sets, key=lambda s: -len(s["corpus"])):   # largest first, to the least loaded rank
            r = loads.index(min(loads))
            owner[s["task"]] = r
            loads[r] += len(s["corpus"]) + sum(len(q) for q, _ in s["subsets"].values()) / 20
        return [s for s in self.sets if owner[s["task"]] == rank]

    @torch.no_grad()
    def _encode(self, model, dataset, column, device):
        if column == "image":
            collate = lambda rows: self.processor.process_images([r[column] for r in rows])
        else:
            collate = lambda rows: self.processor.process_texts([r[column] + self.query_suffix for r in rows])
        loader = DataLoader(dataset, batch_size=self.batch_size, num_workers=self.num_workers, collate_fn=collate)
        embs = []
        for inputs in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**{k: v.to(device) for k, v in inputs.items()})
            embs.extend(out)          # padding rows are zero vectors
        return torch.nn.utils.rnn.pad_sequence(embs, batch_first=True, padding_value=0)

    def _ndcg5(self, q_emb, d_emb, query_ids, doc_ids, qrels):
        import pytrec_eval
        scores, _ = _compute_scores(q_emb, d_emb, normalize=False, chunk_size=self.score_chunk_size,
                                    query_mask=q_emb.float().norm(dim=-1) > 0, doc_mask=d_emb.float().norm(dim=-1) > 0)
        top = scores.topk(min(100, scores.shape[1]), dim=1)
        run = {q: {doc_ids[j]: float(v) for v, j in zip(vals.tolist(), idx.tolist())}
               for q, vals, idx in zip(query_ids, top.values, top.indices)}
        per_query = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.5"}).evaluate(run)
        return sum(r["ndcg_cut_5"] for r in per_query.values()) / len(per_query)

    def evaluate(self, model, device):
        """{"vidore_v1", "vidore_v2", "<task>" ...} in nDCG@5 x 100, "time_s"."""
        t0 = time.time()
        was_training = model.training
        model.eval()                  # no DoRA dropout
        local = {}
        for s in self._my_sets():
            d_emb = self._encode(model, s["corpus"], "image", device)
            doc_ids = list(s["corpus"]["id"])
            for sub, (queries, qrels) in s["subsets"].items():
                q_emb = self._encode(model, queries, "text", device)
                local[(s["task"], sub)] = self._ndcg5(q_emb, d_emb, list(queries["id"]), doc_ids, qrels)
                del q_emb
            del d_emb
        model.train(was_training)
        torch.cuda.empty_cache()

        gathered = [local]
        if dist.is_initialized():
            gathered = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, local)
        per_subset = {k: v for part in gathered for k, v in part.items()}
        self.last_per_subset = per_subset          # {(task, subset): nDCG@5 in [0, 1]} (per-language scores)
        results = {}
        for s in self.sets:
            vals = [per_subset[(s["task"], sub)] for sub in s["subsets"]]
            results[s["task"]] = 100 * sum(vals) / len(vals)
        for bench, key in BENCH_KEYS.items():
            tasks = [s["task"] for s in self.sets if s["benchmark"] == bench]
            if tasks:
                results[key] = sum(results[t] for t in tasks) / len(tasks)
        results["time_s"] = round(time.time() - t0, 1)
        return results


class ViDoReEvalCallback(TrainerCallback):
    """Evaluates at step 0 (new runs) and every `eval_steps` steps. Rank 0 appends each result to
    <output_dir>/eval_vidore.jsonl and to the trainer log history, and keeps two best adapters (trained weights
    only, no optimizer, + processor): the best ViDoRe v1 so far in <output_dir>/best_vidore_v1/, the best ViDoRe v2
    in <output_dir>/best_vidore_v2/ (possibly two different steps)."""

    CRITERIA = ("vidore_v1", "vidore_v2")

    def __init__(self, evaluator, eval_steps, output_dir, processor, label="lite", eval_at_start=True):
        self.evaluator = evaluator
        self.eval_at_start = eval_at_start   # False: no step-0 evaluation (scores of the starting checkpoint known)
        self.eval_steps = eval_steps
        self.label = label
        self.processor = processor
        self.output_dir = output_dir
        self.jsonl = os.path.join(output_dir, "eval_vidore.jsonl")
        self.best = {k: -1.0 for k in self.CRITERIA}
        if os.path.isfile(self.jsonl):            # resumed run: keep the best of the previous evaluations
            with open(self.jsonl) as f:
                for record in (json.loads(line) for line in f if line.strip()):
                    for k in self.CRITERIA:
                        self.best[k] = max(self.best[k], record[k])

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if state.global_step == 0 and self.eval_at_start:
            self._run(args, state, model)
        elif state.is_world_process_zero:
            print(f"[eval ViDoRe {self.label}] resumed at step {state.global_step}, no step-0 evaluation; best so far: "
                  f"v1 {self.best['vidore_v1']:.2f}, v2 {self.best['vidore_v2']:.2f}", flush=True)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.eval_steps == 0:
            self._run(args, state, model)

    def _run(self, args, state, model):
        results = self.evaluator.evaluate(model, args.device)
        if not state.is_world_process_zero:
            return
        record = {"step": state.global_step, "set": self.label, **{k: round(v, 3) for k, v in results.items()}}
        with open(self.jsonl, "a") as f:
            f.write(json.dumps(record) + "\n")
        state.log_history.append({f"eval_{k}": v for k, v in record.items() if k not in ("step", "set")}
                                 | {"step": state.global_step})
        improved = [k for k in self.CRITERIA if results[k] > self.best[k]]
        print(f"[eval ViDoRe {self.label}] step {state.global_step}: v1 {results['vidore_v1']:.2f}"
              f"{' (best)' if 'vidore_v1' in improved else ''} | v2 {results['vidore_v2']:.2f}"
              f"{' (best)' if 'vidore_v2' in improved else ''}"
              f"{' | v3 %.2f' % results['vidore_v3'] if 'vidore_v3' in results else ''} | {results['time_s'] / 60:.1f} min",
              flush=True)
        for k, v in results.items():
            if k.startswith("Vidore"):
                print(f"    {k:50s} {v:6.2f}", flush=True)
        for k in improved:
            self.best[k] = results[k]
            best_dir = os.path.join(self.output_dir, f"best_{k}")
            tmp = best_dir + ".tmp"
            model.save_pretrained(tmp)
            self.processor.save_pretrained(tmp)
            with open(os.path.join(tmp, "eval_vidore.json"), "w") as f:
                json.dump(record, f, indent=1)
            if os.path.isdir(best_dir):
                import shutil
                shutil.rmtree(best_dir)
            os.replace(tmp, best_dir)
