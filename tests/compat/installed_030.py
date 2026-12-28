"""Verify the frozen installation on a disposable local session, without a debugger.

Run with the development test interpreter. Only the installed Python interpreter
and its packaged modules handle the work. The test speaks the desktop protocol
on its own inherited pipes and an ephemeral authenticated loopback socket.
"""
import argparse
import http.client
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT / "desktop"))
from runtime_probe import environment
from stage import BUILD
from verify_setup import verified_application


@contextmanager
def service(app, env, lang):
    runtime = app / "resources/runtime"
    proc = subprocess.Popen(
        [runtime / "python.exe", "-I", "-B", "-X", "utf8", "-m", "forge.server", "--desktop"],
        cwd=app / "resources/studio", env=env, shell=False, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        boot = json.loads(proc.stdout.readline(1025))
        port = boot["port"]
        assert 1024 <= port <= 65535
        assert re.fullmatch(r"[a-zA-Z0-9_-]{54}", boot["token"])
        origin = f"http://127.0.0.1:{port}"

        def request(route, body=None, headers=None, status=200):
            client = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            try:
                client.request("GET" if body is None else "POST", route,
                               None if body is None else json.dumps(body).encode(), headers or {})
                response = client.getresponse()
                assert response.status == status, (route, response.status)
                return json.loads(response.read())
            finally:
                client.close()

        until = time.monotonic() + 40
        while True:
            try:
                check = request("/health")
                break
            except ConnectionRefusedError:
                if proc.poll() is not None or time.monotonic() >= until:
                    raise RuntimeError("The test instance did not start") from None
                time.sleep(.1)
        assert check == dict(app="forge-studio", version="0.3.0", nonce=boot["nonce"])
        headers = {"Origin": origin, "Content-Type": "application/json", "X-Forge-Language": lang}
        request("/api/state", {}, headers, 401)
        headers["X-Forge-Token"] = boot["token"]
        request("/api/state", {}, headers | {"Origin": "null"}, 403)
        request("/api/state", {}, headers | {"Host": "invalid.local"}, 403)
        yield lambda name, p=None: request("/api/" + name, p or {}, headers)
    finally:
        proc.stdin.close()
        proc.stdout.close()
        assert proc.wait(45) == 0


def wait_job(api, job_id):
    start = time.monotonic()
    while time.monotonic() < start + 75:
        job = api("job", dict(id=job_id))
        assert job["device"] == "cpu"
        if job["status"] == "completed":
            print(job["kind"], round(time.monotonic() - start, 2), "s", flush=True)
            return job["result"]
        assert job["status"] in ("queued", "running"), (job["kind"], job["status"])
        time.sleep(.25)
    raise RuntimeError("Synthetic job exceeded the test timeout")


def run(work, installed, lang):
    app, profile = verified_application(work, installed=installed)
    assert profile == "release"
    trial = Path(tempfile.mkdtemp(prefix="frozen-", dir=BUILD))
    env = environment(app / "resources/runtime", trial)
    env.update(CUDA_VISIBLE_DEVICES="-1", TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    print("Private test profile", trial.name, lang, flush=True)
    with service(app, env, lang) as api:
        state = api("state")
        assert Path(state["root"]) == trial / "FORGE_HOME" and not state["jobs"]
        example = api("demo_info", {"language": lang})
        assert Path(example["path"]).is_relative_to(app) and example["count"] == 192
        assert len(api("vision_example", {"task": "classification"})["images"]) == 2
        assert len(api("imaging_demo")["images"]) == 3
        api("pipeline_new", dict(name="Postal test", paths=[example["path"]],
                                train=dict(device="cpu", threads=2, steps=12, batch_size=2, eval_interval=4,
                                           save_interval=4, eval_batches=1),
                                seconds=30, benchmark=False, report=True, vocab_size=384, preset="tiny",
                                prep=dict(near_dedup=False, val_pct=10)))
        until = time.monotonic() + 90
        while time.monotonic() < until:
            runs = api("state")["jobs"]
            assert all(j["status"] in ("queued", "running", "completed") for j in runs)
            if any(j["kind"] == "train" and j["status"] == "completed" for j in runs):
                break
            time.sleep(.25)
        else:
            raise TimeoutError("Language pipeline did not complete")
        text = next(j for j in runs if j["kind"] == "train")
        assert text["device"] == "cpu" and text["result"]["step"] == 12
        print("Language tokens", text["result"]["tokens"], flush=True)

        def job(kind, **params):
            task = api("submit", dict(kind=kind, params=params, name="Test " + kind))
            return wait_job(api, task["id"])

        photos = job("vision_import", demo=True, task="classification", language=lang)
        assert photos["count"] == 48
        assert job("vision_train", dataset=photos["item_id"], train=dict(
            device="cpu", threads=2, size=64, batch_size=8, epochs=1))["step"] > 0
        data = job("imaging_import", source="demo", language=lang)
        assert data["count"] == 54
        cfg = dict(dataset=data["item_id"], architecture="forge-unet-v1", device="cpu", objective="diffusion",
                   width=16, height=16, hidden=16, depth=1, levels=2, heads=2, text_width=16, text_heads=2,
                   text_depth=1, context=24, vae_width=4, vae_levels=1, latent_channels=4, bridge_width=16,
                   steps=4, threads=2, batch_size=2, preview_every=2, save_every=2, sample_steps=3,
                   validation_percent=20, validation_examples=2, checkpointing=True)
        job("imaging_train", text_encoder="none", snapshot_step=2, **cfg)
        snap = next(i for i in api("state")["items"] if i["meta"].get("snapshot") and i["kind"] == "imaging_model")
        assert snap["meta"]["steps"] == 2
        linked = job("imaging_train", mode="condition", base=snap["id"], text_encoder="transformer",
                     bridge="tokens", backbone_mode="frozen", freeze_text=True, lr_bridge=.003,
                     freeze_vae=True, **cfg)
        item = next(i for i in api("state")["items"] if i["id"] == linked["item_id"])
        report = item["meta"]["training"]
        assert report["frozen_before"] and report["frozen_before"] == report["frozen_after"]
        sample = dict(prompt="горы" if lang == "ru" else "mountains", steps=4, seed=18,
                      width=32, height=32, algorithm="ancestral", device="cpu")
        out = job("imaging_generate", model=item["id"], **sample)
        saved = job("imaging_export", item=item["id"])
        assert Path(saved["path"]).is_relative_to(trial)
        reloaded = job("imaging_import", source="model", path=saved["path"])
        assert all(j["status"] == "completed" for j in api("state")["jobs"])
    with service(app, env, lang) as api:
        again = job("imaging_generate", model=reloaded["item_id"], **sample)
        assert out["digest"] == again["digest"] and re.fullmatch("[a-f0-9]{64}", again["digest"])
        print("Same pixels after restart", again["digest"])
        state = api("state")
        assert all(j["status"] == "completed" for j in state["jobs"])
        print("Passed", len(state["jobs"]), "CPU jobs", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work")
    cli.add_argument("--installed", action="store_true")
    cli.add_argument("--lang", choices=("ru", "en"), default="ru")
    options = cli.parse_args()
    if not __debug__ or not re.fullmatch("build-[0-9a-z_]{8}", options.work):
        raise SystemExit("Expected a verified local release build name with assertions enabled")
    run(BUILD / options.work, options.installed, options.lang)
