"""Read the qualified JustGoal workloads shared by both arms of the local study."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath


QUALIFICATION_ROOT = Path(__file__).resolve().parent.parent / "justgoal-shape-qualification"
DATASET = "mlsys26-contest"
REVISION = "5e832ce88dd1013032b22a0e942979d7d2769cc3"
MOE_MAX_TOKENS = 901
QUALIFICATION_SHA256 = "4f8009d3e4d5e697ebec701052d023e77fc789b1bdde73b2266c6799f27b2523"


@dataclass(frozen=True)
class _Task:
    data_directory: str
    definition_name: str
    shapes: int
    workloads: int
    reference_mode: str
    qualification_group: str
    qualification_status: str
    definition_sha256: str
    workloads_sha256: str
    inventory_sha256: str


_TASKS = {
    "dsa_decode_fwd": _Task(
        "dsa", "dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64", 5, 23, "original",
        "original_reference_runnable", "pass",
        "15e1dedb0299ef8ad65e3c6212f979874dc5115ab3b0fc3d53cd7e733129cf6c",
        "bafbecdc3405e53d5a404a7daca2dd2b5162d56028ee354c7cb24f2526790046",
        "d2bc3c3d6f99b9d1fc21452d2ac1cc3710916e184c2c7e796153e5d4550588e1",
    ),
    "gdn_fwd": _Task(
        "gdn", "gdn_prefill_qk4_v8_d128_k_last", 77, 100, "original",
        "original_reference_runnable", "pass",
        "2975eeade1e9bda0fdb87c76ca9493b27570fc62cfdea45e2ec769223cd81c05",
        "279eea77da0aa1cd47ad953e790e0a0f062ed5c7578c4a55eccee105b6d1151e",
        "728ee0bd3b801024598dd2f42192120bf6cad83e43fca051446270d939eb002f",
    ),
    "moe_fp8_fwd": _Task(
        "moe", "moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048", 17, 17,
        "per_expert_fp32", "requires_reference_adaptation", "pass_adapted_reference",
        "8fbde4d05aedda36f0832e9bdaa2dcae244e2c68311cebc01f9425558d65f2ce",
        "4d983800c693afa74bd4e565da0d9658526166e462cfe8e646f9d2d219e61bd1",
        "a898bc5f924efb3f1e48721ced78c7935a495f5188f1dd82a02188282d728725",
    ),
}
TASK_IDS = tuple(_TASKS)


def _shape_id(task_id, axes):
    if task_id == "dsa_decode_fwd":
        return f"t{axes['num_tokens']}_p{axes['num_pages']}"
    if task_id == "gdn_fwd":
        return f"t{axes['total_seq_len']}_n{axes['num_seqs']}"
    return f"t{axes['seq_len']}"


@dataclass(frozen=True)
class Selection:
    task_id: str
    definition: dict
    rows: tuple[dict, ...]
    groups: dict[str, dict]
    assets: dict[str, Path]
    source_paths: tuple[Path, ...]
    reference_mode: str
    provenance: dict

    @property
    def shape_ids(self):
        return tuple(self.groups)

    @property
    def by_uuid(self):
        return {row["uuid"]: row for row in self.rows}

    def public_task(self):
        """Expose the interface and workload identity to either agent arm."""
        contract = deepcopy({key: value for key, value in self.definition.items() if key != "reference"})
        contract.update(
            id=self.task_id,
            shape_ids=list(self.shape_ids),
            shape_set={shape: dict(group["axes"]) for shape, group in self.groups.items()},
            workload_count=len(self.rows),
            workload_uuids={shape: list(group["workload_uuids"]) for shape, group in self.groups.items()},
        )
        return contract


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pinned_text(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Frozen JustGoal file changed: {path}")
    return data.decode("utf-8")


def load_selection(task_id, *, qualification_root=QUALIFICATION_ROOT, verify_assets=False):
    """Load the frozen selection in source order and optionally hash every captured tensor file."""
    specification = _TASKS.get(task_id)
    if specification is None:
        raise ValueError(f"Unknown JustGoal A/B task: {task_id!r}")
    root = Path(qualification_root).resolve()
    folder = root / "data" / specification.data_directory
    files = {
        root / "shape-sets.json": QUALIFICATION_SHA256,
        folder / "definition.json": specification.definition_sha256,
        folder / "workloads.jsonl": specification.workloads_sha256,
        folder / "inventory.json": specification.inventory_sha256,
    }
    qualification = json.loads(_pinned_text(root / "shape-sets.json", QUALIFICATION_SHA256))["tasks"]
    eligibility = qualification[specification.data_directory]
    definition = json.loads(_pinned_text(folder / "definition.json", specification.definition_sha256))
    inventory = json.loads(_pinned_text(folder / "inventory.json", specification.inventory_sha256))
    source_rows = [json.loads(line) for line in
                   _pinned_text(folder / "workloads.jsonl", specification.workloads_sha256).splitlines() if line]
    if (definition["name"] != specification.definition_name or eligibility["definition"] != definition["name"]
            or PurePosixPath(inventory["definition_path"]).name != definition["name"]
            or any(source["dataset"] != DATASET or source["revision"] != REVISION for source in (inventory, eligibility))
            or inventory["workload_rows"] != len(source_rows)):
        raise ValueError(f"Unexpected JustGoal task identity for {task_id}")

    eligible = {}
    for group in eligibility[specification.qualification_group]:
        for record in group["workloads"]:
            uuid = record["uuid"]
            if record["status"] != specification.qualification_status or uuid in eligible:
                raise ValueError(f"Unexpected qualification state for {task_id}/{uuid}")
            eligible[uuid] = (group["axes"], record["result_file"])

    variable_axes = {axis for axis, details in definition["axes"].items() if details["type"] == "var"}
    rows, groups, assets, asset_provenance, excluded = [], {}, {}, {}, []
    seen_uuids = set()
    for source_row in source_rows:
        row = source_row["workload"]
        uuid, axes = row["uuid"], row["axes"]
        if uuid in seen_uuids or source_row["definition"] != definition["name"] or set(axes) != variable_axes:
            raise ValueError(f"Malformed or duplicate JustGoal workload for {task_id}/{uuid}")
        seen_uuids.add(uuid)
        if task_id == "moe_fp8_fwd" and axes["seq_len"] > MOE_MAX_TOKENS:
            excluded.append({"uuid": uuid, "axes": axes})
            continue
        result_relative = f"results/{specification.data_directory}/{uuid}.json"
        if eligible.get(uuid) != (axes, result_relative):
            raise ValueError(f"JustGoal workload is missing matching eligibility: {task_id}/{uuid}")
        result_path = root / result_relative
        result_bytes = result_path.read_bytes()
        result = json.loads(result_bytes)
        if (result["uuid"] != uuid or result["axes"] != axes or result["dataset"] != DATASET
                or result["revision"] != REVISION or result["status"] != specification.qualification_status):
            raise ValueError(f"Qualification record changed for {task_id}/{uuid}")
        timing_us = result["timing"]["median_us"]
        if not isinstance(timing_us, (int, float)) or not math.isfinite(timing_us) or timing_us <= 0:
            raise ValueError(f"Qualification record has invalid timing for {task_id}/{uuid}")
        files[result_path] = hashlib.sha256(result_bytes).hexdigest()

        if set(row["inputs"]) != set(definition["inputs"]):
            raise ValueError(f"Unexpected JustGoal inputs for {task_id}/{uuid}")
        for input_record in row["inputs"].values():
            kind = input_record["type"]
            if kind in {"random", "scalar"}:
                continue
            if kind != "safetensors":
                raise ValueError(f"Unsupported JustGoal input type {kind} for {task_id}/{uuid}")
            key = input_record["path"].removeprefix("./")
            if key in assets:
                continue
            asset = inventory["assets"][key]
            local_path = root / "assets" / asset["sha256"] / PurePosixPath(key).name
            if local_path.stat().st_size != asset["size"] or (verify_assets and _sha256(local_path) != asset["sha256"]):
                raise ValueError(f"Captured JustGoal tensor file changed: {local_path}")
            assets[key] = local_path
            asset_provenance[key] = {
                "file": local_path.relative_to(root).as_posix(), "size": asset["size"], "sha256": asset["sha256"],
            }

        shape = _shape_id(task_id, axes)
        group = groups.setdefault(shape, {"axes": axes, "workload_uuids": []})
        if group["axes"] != axes:
            raise ValueError(f"Ambiguous shape ID {shape} for {task_id}")
        group["workload_uuids"].append(uuid)
        rows.append(row)

    if (len(groups) != specification.shapes or len(rows) != specification.workloads
            or seen_uuids != set(eligible)):
        raise ValueError(f"Unexpected JustGoal selection size or qualified workload set for {task_id}")
    provenance = {
        "dataset": DATASET,
        "revision": REVISION,
        "definition": definition["name"],
        "reference_mode": specification.reference_mode,
        "shape_ids": list(groups),
        "workload_uuids": [row["uuid"] for row in rows],
        "excluded_workloads": excluded,
        "metadata_sha256": {path.relative_to(root).as_posix(): digest for path, digest in files.items()},
        "captured_tensors": asset_provenance,
    }
    return Selection(task_id, definition, tuple(rows), groups, assets, tuple(files),
                     specification.reference_mode, provenance)
