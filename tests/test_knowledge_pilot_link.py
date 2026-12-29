from __future__ import annotations

import hashlib
import json
import os
import shutil
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from evals import knowledge_experiment as experiment
from evals.knowledge_analysis import analyze

LINK_FIELDS = {
    "schema",
    "formal_experiment_id",
    "formal_manifest_sha256",
    "pilot_experiment_id",
    "pilot_manifest_sha256",
    "pilot_input_sha256",
    "independence_rule_version",
    "independence_passed",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def structured_input(stage, tag):
    units = []
    for layer in ("R", "M", "RM", "N"):
        for i in range(4 if stage == "pilot" else (16 if layer == "N" else 32)):
            key = f"{tag}-{stage}-{layer}-{i}"
            history = []
            if layer in ("M", "RM"):
                history.append(dict(id="fact", description="convention", content=f"rule {key}"))
            targets = []
            for t in range(2 if history else 1):
                name = f"{key}-{t}"
                targets.append(
                    dict(
                        id=f"t{t}",
                        prompt=f"fix {name}",
                        files={"source.py": f"# {name}"},
                        corpus=["source.py"],
                        reference={"source.py": f"fixed = '{name}'"},
                        mutant={"source.py": f"broken = '{name}'"},
                        checks=[
                            {"type": "tests_intact"},
                            {"type": "tests_pass"},
                            {"type": "python", "code": f"assert check('{name}')"},
                        ],
                    )
                )
            units.append(dict(id=key, stratum=layer, history=history, targets=targets))
    return dict(schema="eval-004-v1", stage=stage, units=units)


def write_input(root, name, payload):
    path = Path(root) / name
    path.write_text(json.dumps(payload), encoding="utf8")
    return path


def linked_case(tmp_path):
    root = Path(tmp_path)
    pilot_one_input = write_input(root, "pilot-one.json", structured_input("pilot", "pilot-one"))
    pilot_two_input = write_input(root, "pilot-two.json", structured_input("pilot", "pilot-two"))
    formal_input = write_input(root, "formal.json", structured_input("formal", "formal"))
    one_root = root / "pilot-one"
    two_root = root / "pilot-two"
    formal_root = root / "formal"
    pilot_one = experiment.freeze(pilot_one_input, one_root)
    pilot_two = experiment.freeze(pilot_two_input, two_root)
    pilot_one_dir = one_root / pilot_one["experiment_id"]
    pilot_two_dir = two_root / pilot_two["experiment_id"]
    formal = experiment.freeze(formal_input, formal_root, pilot_dir=pilot_one_dir)
    formal_dir = formal_root / formal["experiment_id"]
    return {
        "root": root,
        "pilot_one_input": pilot_one_input,
        "formal_input": formal_input,
        "pilot_one": pilot_one,
        "pilot_two": pilot_two,
        "formal": formal,
        "pilot_one_dir": pilot_one_dir,
        "pilot_two_dir": pilot_two_dir,
        "formal_root": formal_root,
        "formal_dir": formal_dir,
    }


def test_formal_freeze_writes_independent_verified_link(tmp_path):
    case = linked_case(tmp_path)
    formal_dir = case["formal_dir"]
    pilot_dir = case["pilot_one_dir"]
    link_path = formal_dir / "pilot-link.json"
    assert link_path.is_file()
    assert not (case["pilot_two_dir"] / "pilot-link.json").exists()
    assert not (pilot_dir / "pilot-link.json").exists()
    raw_link = link_path.read_bytes()
    link = json.loads(raw_link)
    assert set(link) == LINK_FIELDS
    assert link["schema"] == "eval-004-pilot-link-v1"
    assert link["formal_experiment_id"] == case["formal"]["experiment_id"] == formal_dir.name
    assert link["formal_manifest_sha256"] == sha(formal_dir / "manifest.json")
    assert link["pilot_experiment_id"] == case["pilot_one"]["experiment_id"] == pilot_dir.name
    assert link["pilot_manifest_sha256"] == sha(pilot_dir / "manifest.json")
    assert link["pilot_input_sha256"] == sha(pilot_dir / "inputs.yaml")
    assert type(link["independence_rule_version"]) is int
    assert link["independence_rule_version"] == 1
    assert type(link["independence_passed"]) is bool
    assert link["independence_passed"] is True
    assert str(tmp_path).encode() not in raw_link
    assert b"pilot-one.json" not in raw_link
    assert sorted(path.name for path in formal_dir.iterdir()) == [
        "inputs.yaml",
        "manifest.json",
        "pilot-link.json",
    ]
    manifest = json.loads((formal_dir / "manifest.json").read_text(encoding="utf8"))
    assert set(manifest) == {
        "schema",
        "stage",
        "seed",
        "experiment_id",
        "input_sha256",
        "settings",
        "source_hashes",
        "schedule",
    }
    assert b"pilot-link" not in (formal_dir / "manifest.json").read_bytes()
    assert b"formal_manifest_sha256" not in (formal_dir / "manifest.json").read_bytes()
    assert experiment.verify_pilot_link(formal_dir, pilot_dir) == link
    verified, inputs = experiment.read_frozen_inputs(formal_dir, pilot_dir=pilot_dir)
    assert verified == manifest and len(inputs["units"]) == 112
    assert ke_sha_independent(formal_dir, pilot_dir) == link


def ke_sha_independent(formal_dir, pilot_dir):
    """Recompute every link digest here without calling implementation helpers."""
    formal_bytes = (Path(formal_dir) / "manifest.json").read_bytes()
    formal = json.loads(formal_bytes)
    pilot_bytes = (Path(pilot_dir) / "manifest.json").read_bytes()
    pilot = json.loads(pilot_bytes)
    return {
        "schema": "eval-004-pilot-link-v1",
        "formal_experiment_id": formal["experiment_id"],
        "formal_manifest_sha256": hashlib.sha256(formal_bytes).hexdigest(),
        "pilot_experiment_id": pilot["experiment_id"],
        "pilot_manifest_sha256": hashlib.sha256(pilot_bytes).hexdigest(),
        "pilot_input_sha256": hashlib.sha256(
            (Path(pilot_dir) / "inputs.yaml").read_bytes()
        ).hexdigest(),
        "independence_rule_version": 1,
        "independence_passed": True,
    }


def test_cli_formal_freeze_keeps_explicit_pilot_option(tmp_path, capsys):
    pilot_input = write_input(tmp_path, "pilot.json", structured_input("pilot", "pilot-cli"))
    formal_input = write_input(tmp_path, "formal.json", structured_input("formal", "formal-cli"))
    pilot = experiment.freeze(pilot_input, tmp_path / "pilot")
    pilot_dir = tmp_path / "pilot" / pilot["experiment_id"]
    output_root = tmp_path / "formal"
    code = experiment.main(
        [
            "--stage",
            "freeze",
            "--input-manifest",
            str(formal_input),
            "--pilot-dir",
            str(pilot_dir),
            "--output-dir",
            str(output_root),
        ]
    )
    assert code == 0
    experiment_id = capsys.readouterr().out.strip()
    formal_dir = output_root / experiment_id
    link = experiment.verify_pilot_link(formal_dir, pilot_dir)
    assert link["pilot_experiment_id"] == pilot["experiment_id"]
    assert link["formal_experiment_id"] == experiment_id


def mutate_link(link, case, linked):
    link = deepcopy(link)
    if case == "schema":
        link["schema"] = "eval-004-pilot-link-v0"
    elif case == "formal-id":
        link["formal_experiment_id"] = "eval-004-000000000000"
    elif case == "formal-manifest-sha":
        link["formal_manifest_sha256"] = "0" * 64
    elif case == "formal-manifest-format":
        link["formal_manifest_sha256"] = link["formal_manifest_sha256"].upper()
    elif case == "pilot-id":
        link["pilot_experiment_id"] = "eval-004-000000000000"
    elif case == "pilot-manifest-sha":
        link["pilot_manifest_sha256"] = "0" * 64
    elif case == "pilot-input-sha":
        link["pilot_input_sha256"] = "0" * 64
    elif case == "rule-version":
        link["independence_rule_version"] = 2
    elif case == "rule-version-bool":
        link["independence_rule_version"] = True
    elif case == "passed-false":
        link["independence_passed"] = False
    elif case == "passed-string":
        link["independence_passed"] = "true"
    elif case == "extra-field":
        link["path"] = str(linked["pilot_one_dir"])
    elif case == "missing-field":
        link.pop("pilot_input_sha256")
    else:
        raise AssertionError(case)
    return link


@pytest.mark.parametrize(
    "case",
    [
        "schema",
        "formal-id",
        "formal-manifest-sha",
        "formal-manifest-format",
        "pilot-id",
        "pilot-manifest-sha",
        "pilot-input-sha",
        "rule-version",
        "rule-version-bool",
        "passed-false",
        "passed-string",
        "extra-field",
        "missing-field",
    ],
)
def test_link_rejects_tampered_fields(tmp_path, case):
    linked = linked_case(tmp_path)
    path = linked["formal_dir"] / "pilot-link.json"
    link = mutate_link(json.loads(path.read_text(encoding="utf8")), case, linked)
    path.write_text(json.dumps(link), encoding="utf8")
    with pytest.raises(ValueError, match="link|pilot|schema|rule|independence"):
        experiment.verify_pilot_link(linked["formal_dir"], linked["pilot_one_dir"])
    with pytest.raises(ValueError, match="link|pilot|schema|rule|independence"):
        experiment.read_frozen_inputs(linked["formal_dir"], pilot_dir=linked["pilot_one_dir"])


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("formal-manifest", "manifest"),
        ("pilot-manifest", "pilot"),
        ("formal-inputs", "input"),
        ("pilot-inputs", "input"),
    ],
)
def test_link_rejects_changed_persisted_bytes(tmp_path, target, message):
    linked = linked_case(tmp_path)
    path = {
        "formal-manifest": linked["formal_dir"] / "manifest.json",
        "pilot-manifest": linked["pilot_one_dir"] / "manifest.json",
        "formal-inputs": linked["formal_dir"] / "inputs.yaml",
        "pilot-inputs": linked["pilot_one_dir"] / "inputs.yaml",
    }[target]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=message):
        experiment.verify_pilot_link(linked["formal_dir"], linked["pilot_one_dir"])


def test_replaced_pilot_and_wrong_stage_are_rejected(tmp_path):
    linked = linked_case(tmp_path)
    with pytest.raises(ValueError, match="pilot|link"):
        experiment.verify_pilot_link(linked["formal_dir"], linked["pilot_two_dir"])
    with pytest.raises(ValueError, match="pilot|link"):
        experiment.verify_pilot_link(linked["formal_dir"], linked["formal_dir"])
    with pytest.raises(ValueError, match="pilot|link|formal"):
        experiment.verify_pilot_link(linked["pilot_one_dir"], linked["pilot_one_dir"])


def test_self_reported_pass_cannot_bypass_independence_recheck(tmp_path):
    pilot_input = write_input(tmp_path, "pilot.json", structured_input("pilot", "shared-pilot"))
    pilot_root = tmp_path / "pilot"
    pilot = experiment.freeze(pilot_input, pilot_root)
    pilot_dir = pilot_root / pilot["experiment_id"]
    pilot_data = yaml.safe_load((pilot_dir / "inputs.yaml").read_bytes())
    formal_data = structured_input("formal", "fake-formal")
    formal_data["units"][0]["targets"][0] = deepcopy(pilot_data["units"][0]["targets"][0])
    raw_inputs = json.dumps(formal_data).encode("utf8")
    experiment_id = "eval-004-000000000001"
    formal_dir = tmp_path / "fake" / experiment_id
    formal_dir.mkdir(parents=True)
    manifest = {
        "schema": experiment.SCHEMA,
        "stage": "formal",
        "seed": experiment.SEED,
        "experiment_id": experiment_id,
        "input_sha256": hashlib.sha256(raw_inputs).hexdigest(),
        "settings": experiment.CONFIG.copy(),
        "source_hashes": experiment._source_hashes(),
        "schedule": experiment._validate_inputs(formal_data),
    }
    (formal_dir / "inputs.yaml").write_bytes(raw_inputs)
    (formal_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    link = ke_sha_independent(formal_dir, pilot_dir)
    assert link["independence_passed"] is True
    (formal_dir / "pilot-link.json").write_text(json.dumps(link), encoding="utf8")
    with pytest.raises(ValueError, match="independent|duplicate"):
        experiment.verify_pilot_link(formal_dir, pilot_dir)


def test_interrupted_link_publish_preserves_site_and_refuses_overwrite(tmp_path, monkeypatch):
    root = tmp_path
    pilot_input = write_input(root, "pilot.json", structured_input("pilot", "pilot-interrupt"))
    formal_input = write_input(root, "formal.json", structured_input("formal", "formal-interrupt"))
    pilot = experiment.freeze(pilot_input, root / "pilot")
    pilot_dir = root / "pilot" / pilot["experiment_id"]
    formal_root = root / "formal"
    real_replace = os.replace
    observed = {}

    def interrupted(source, destination):
        if Path(destination).name == "pilot-link.json":
            observed["source"] = Path(source)
            observed["destination"] = Path(destination)
            raise OSError("simulated interruption before atomic publish")
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", interrupted)
    with pytest.raises(OSError, match="simulated interruption"):
        experiment.freeze(formal_input, formal_root, pilot_dir=pilot_dir)
    assert len(list(formal_root.iterdir())) == 1
    formal_dir = next(formal_root.iterdir())
    assert observed["source"].parent == formal_dir
    assert observed["source"].name.startswith(".pilot-link-")
    assert observed["destination"] == formal_dir / "pilot-link.json"
    names = sorted(path.name for path in formal_dir.iterdir())
    assert "inputs.yaml" in names and "manifest.json" in names
    assert "pilot-link.json" not in names
    assert any(name.startswith(".pilot-link-") and name.endswith(".tmp") for name in names)
    snapshots = {path.name: sha(path) for path in formal_dir.iterdir()}
    with pytest.raises(FileExistsError):
        experiment.freeze(formal_input, formal_root, pilot_dir=pilot_dir)
    assert snapshots == {path.name: sha(path) for path in formal_dir.iterdir()}
    assert not (formal_dir / "pilot-link.json").exists()
    with pytest.raises(ValueError, match="missing.*link|pilot link"):
        experiment.verify_pilot_link(formal_dir, pilot_dir)


def test_failed_post_publish_recheck_keeps_scene_and_no_success(tmp_path, monkeypatch):
    root = tmp_path
    pilot_input = write_input(root, "pilot.json", structured_input("pilot", "pilot-recheck"))
    formal_input = write_input(root, "formal.json", structured_input("formal", "formal-recheck"))
    pilot = experiment.freeze(pilot_input, root / "pilot")
    pilot_dir = root / "pilot" / pilot["experiment_id"]
    formal_root = root / "formal"
    original = experiment.verify_pilot_link

    def fail_after_publish(formal_directory, pilot_directory):
        if (Path(formal_directory) / "pilot-link.json").exists():
            raise ValueError("simulated post-publish verification failure")
        return original(formal_directory, pilot_directory)

    monkeypatch.setattr(experiment, "verify_pilot_link", fail_after_publish)
    with pytest.raises(ValueError, match="post-publish verification failure"):
        experiment.freeze(formal_input, formal_root, pilot_dir=pilot_dir)
    formal_dir = next(formal_root.iterdir())
    names = sorted(path.name for path in formal_dir.iterdir())
    assert names == ["inputs.yaml", "manifest.json", "pilot-link.json"]
    snapshots = {name: sha(formal_dir / name) for name in names}
    with pytest.raises(FileExistsError):
        experiment.freeze(formal_input, formal_root, pilot_dir=pilot_dir)
    assert snapshots == {name: sha(formal_dir / name) for name in names}


def test_legacy_v1_formal_remains_descriptive_but_is_unverified(tmp_path):
    linked = linked_case(tmp_path)
    formal_dir = linked["formal_dir"]
    link_path = formal_dir / "pilot-link.json"
    original_manifest = (formal_dir / "manifest.json").read_bytes()
    link_path.unlink()
    manifest = experiment.load_frozen(formal_dir)
    assert manifest["schedule"] == linked["formal"]["schedule"]
    assert (formal_dir / "manifest.json").read_bytes() == original_manifest
    assert not link_path.exists()
    report = analyze(manifest["schedule"], [])
    assert report["planned"] == 704 and report["attempts"] == 0
    assert report["eligible_groups"] == []
    assert report["pilot_link"] == "unverified"
    with pytest.raises(ValueError, match="missing.*link|pilot link"):
        analyze(
            manifest["schedule"],
            [],
            frozen_dir=formal_dir,
            pilot_dir=linked["pilot_one_dir"],
        )
    with pytest.raises(ValueError, match="missing.*link|pilot link"):
        experiment.verify_pilot_link(formal_dir, linked["pilot_one_dir"])
    with pytest.raises(ValueError, match="missing.*link|pilot link"):
        experiment.read_frozen_inputs(formal_dir, pilot_dir=linked["pilot_one_dir"])


def test_linked_directory_alias_is_rejected(tmp_path):
    linked = linked_case(tmp_path)
    alias = tmp_path / "formal-alias"
    try:
        if os.name == "nt":
            import subprocess

            completed = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(alias), str(linked["formal_dir"])],
                capture_output=True,
                check=False,
            )
            if completed.returncode != 0:
                alias.symlink_to(linked["formal_dir"], target_is_directory=True)
        else:
            alias.symlink_to(linked["formal_dir"], target_is_directory=True)
    except OSError:
        pytest.skip("directory link creation unavailable")
    with pytest.raises(ValueError, match="link"):
        experiment.verify_pilot_link(alias, linked["pilot_one_dir"])
    pilot_alias = tmp_path / "pilot-alias"
    try:
        if os.name == "nt":
            import subprocess

            completed = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(pilot_alias), str(linked["pilot_one_dir"])],
                capture_output=True,
                check=False,
            )
            if completed.returncode != 0:
                pilot_alias.symlink_to(linked["pilot_one_dir"], target_is_directory=True)
        else:
            pilot_alias.symlink_to(linked["pilot_one_dir"], target_is_directory=True)
    except OSError:
        pytest.skip("directory link creation unavailable")
    with pytest.raises(ValueError, match="link"):
        experiment.verify_pilot_link(linked["formal_dir"], pilot_alias)


def test_hardlinked_or_missing_link_document_is_rejected(tmp_path):
    linked = linked_case(tmp_path)
    formal_dir = linked["formal_dir"]
    link_path = formal_dir / "pilot-link.json"
    outside = tmp_path / "outside-link.json"
    shutil.copyfile(link_path, outside)
    link_path.unlink()
    os.link(outside, link_path)
    with pytest.raises(ValueError, match="link|regular"):
        experiment.verify_pilot_link(formal_dir, linked["pilot_one_dir"])
    link_path.unlink()
    with pytest.raises(ValueError, match="missing.*link|pilot link"):
        experiment.verify_pilot_link(formal_dir, linked["pilot_one_dir"])


def rewrite_manifest_id(directory, new_id):
    directory = Path(directory)
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf8"))
    manifest["experiment_id"] = new_id
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    target = directory.parent / new_id
    assert not target.exists()
    directory.rename(target)
    return target, manifest


def rewrite_link_from_raw_bytes(formal_dir, pilot_dir):
    formal_dir, pilot_dir = Path(formal_dir), Path(pilot_dir)
    formal = json.loads((formal_dir / "manifest.json").read_text(encoding="utf8"))
    pilot = json.loads((pilot_dir / "manifest.json").read_text(encoding="utf8"))
    path = formal_dir / "pilot-link.json"
    link = json.loads(path.read_text(encoding="utf8"))
    link.update(
        formal_experiment_id=formal["experiment_id"],
        formal_manifest_sha256=sha(formal_dir / "manifest.json"),
        pilot_experiment_id=pilot["experiment_id"],
        pilot_manifest_sha256=sha(pilot_dir / "manifest.json"),
        pilot_input_sha256=sha(pilot_dir / "inputs.yaml"),
    )
    path.write_text(json.dumps(link, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return link


def rewritten_identity_case(tmp_path, *, formal_id=None, pilot_id=None):
    linked = linked_case(tmp_path)
    pilot_dir = linked["pilot_one_dir"]
    formal_dir = linked["formal_dir"]
    if pilot_id is not None:
        pilot_dir, linked["pilot_one"] = rewrite_manifest_id(pilot_dir, pilot_id)
    if formal_id is not None:
        formal_dir, linked["formal"] = rewrite_manifest_id(formal_dir, formal_id)
    linked["pilot_one_dir"] = pilot_dir
    linked["formal_dir"] = formal_dir
    linked["link"] = rewrite_link_from_raw_bytes(formal_dir, pilot_dir)
    return linked


def assert_identity_fixture_self_consistent(linked):
    link = linked["link"]
    assert set(link) == LINK_FIELDS
    assert link["formal_manifest_sha256"] == sha(linked["formal_dir"] / "manifest.json")
    assert link["pilot_manifest_sha256"] == sha(linked["pilot_one_dir"] / "manifest.json")
    assert link["pilot_input_sha256"] == sha(linked["pilot_one_dir"] / "inputs.yaml")
    assert link["independence_rule_version"] == 1 and link["independence_passed"] is True
    pilot_inputs = yaml.safe_load((linked["pilot_one_dir"] / "inputs.yaml").read_bytes())
    formal_inputs = yaml.safe_load((linked["formal_dir"] / "inputs.yaml").read_bytes())
    experiment._check_independence([*pilot_inputs["units"], *formal_inputs["units"]])


def test_same_experiment_id_in_different_roots_is_rejected(tmp_path):
    shared = "eval-004-123456789abc"
    linked = rewritten_identity_case(tmp_path, formal_id=shared, pilot_id=shared)
    assert linked["formal_dir"].parent != linked["pilot_one_dir"].parent
    assert linked["formal_dir"].name == linked["pilot_one_dir"].name == shared
    assert_identity_fixture_self_consistent(linked)
    with pytest.raises(ValueError, match="same|differ|identity"):
        experiment.verify_pilot_link(linked["formal_dir"], linked["pilot_one_dir"])
    with pytest.raises(ValueError, match="same|differ|identity"):
        analyze(
            linked["formal"]["schedule"],
            [],
            frozen_dir=linked["formal_dir"],
            pilot_dir=linked["pilot_one_dir"],
        )


@pytest.mark.parametrize("which", ["formal", "pilot"])
def test_noncanonical_experiment_id_is_rejected(tmp_path, which):
    bad = "eval-004-ABCDEF123456"
    linked = rewritten_identity_case(
        tmp_path,
        formal_id=bad if which == "formal" else None,
        pilot_id=bad if which == "pilot" else None,
    )
    assert (linked["formal_dir"] if which == "formal" else linked["pilot_one_dir"]).name == bad
    assert_identity_fixture_self_consistent(linked)
    with pytest.raises(ValueError, match="canonical|experiment ID"):
        experiment.verify_pilot_link(linked["formal_dir"], linked["pilot_one_dir"])
    with pytest.raises(ValueError, match="canonical|experiment ID"):
        experiment.read_frozen_inputs(linked["formal_dir"], pilot_dir=linked["pilot_one_dir"])
    with pytest.raises(ValueError, match="canonical|experiment ID"):
        analyze(
            linked["formal"]["schedule"],
            [],
            frozen_dir=linked["formal_dir"],
            pilot_dir=linked["pilot_one_dir"],
        )


def test_formal_freeze_rejects_same_id_as_pilot_before_publish(tmp_path, monkeypatch):
    pilot_input = write_input(tmp_path, "pilot.json", structured_input("pilot", "pilot-same-id"))
    formal_input = write_input(
        tmp_path, "formal.json", structured_input("formal", "formal-same-id")
    )
    pilot = experiment.freeze(pilot_input, tmp_path / "pilot")
    pilot_dir = tmp_path / "pilot" / pilot["experiment_id"]
    suffix = pilot["experiment_id"].removeprefix("eval-004-")
    monkeypatch.setattr(experiment, "uuid4", lambda: SimpleNamespace(hex=suffix + "0" * 20))
    output = tmp_path / "formal"
    with pytest.raises(ValueError, match="same|differ|identity"):
        experiment.freeze(formal_input, output, pilot_dir=pilot_dir)
    assert not output.exists()


def test_formal_freeze_rejects_noncanonical_pilot_before_publish(tmp_path):
    pilot_input = write_input(tmp_path, "pilot.json", structured_input("pilot", "pilot-bad-id"))
    formal_input = write_input(tmp_path, "formal.json", structured_input("formal", "formal-bad-id"))
    pilot = experiment.freeze(pilot_input, tmp_path / "pilot")
    bad_dir, _ = rewrite_manifest_id(
        tmp_path / "pilot" / pilot["experiment_id"], "eval-004-ABCDEF123456"
    )
    output = tmp_path / "formal"
    with pytest.raises(ValueError, match="canonical|experiment ID"):
        experiment.freeze(formal_input, output, pilot_dir=bad_dir)
    assert not output.exists()


def test_formal_freeze_rejects_noncanonical_generated_id_before_creating_root(
    tmp_path, monkeypatch
):
    pilot_input = write_input(tmp_path, "pilot.json", structured_input("pilot", "pilot-gen-id"))
    formal_input = write_input(tmp_path, "formal.json", structured_input("formal", "formal-gen-id"))
    pilot = experiment.freeze(pilot_input, tmp_path / "pilot")
    pilot_dir = tmp_path / "pilot" / pilot["experiment_id"]
    monkeypatch.setattr(experiment, "uuid4", lambda: SimpleNamespace(hex="g" * 32))
    output = tmp_path / "formal"
    with pytest.raises(ValueError, match="canonical|experiment ID"):
        experiment.freeze(formal_input, output, pilot_dir=pilot_dir)
    assert not output.exists()
