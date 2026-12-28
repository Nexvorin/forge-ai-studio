"""Small offline regression runs for gallery editing and custom-generator adapter merges."""
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageChops

from forge import imaging
from forge.images import load_image
from forge.imaging import bundle, designer, dynamics, settings
from forge.imaging.dataset import demo_picture
from forge.imaging.network import Projection, set_strength
from test_imaging import lab, query, task
from test_imaging_designer import options, pictures


def test_edit_priorities_crop_and_scaling_after_save(lab):
    base = task(lab, "import", source="demo")
    source = lambda: query(lab, "dataset", id=base["id"])
    initial = source()
    change = dict(index=0, crop=[.125,.125,.875,.625], resize=[96,96], tags=["закат в горах","солнце"],
                  caption="фиолетовые горы")
    cropped = query(lab, "edit_preview", id=base["id"], change=change)
    assert (cropped["width"],cropped["height"]) == (96,48)
    square = query(lab, "edit_preview", id=base["id"], change=change | {"keep_ratio":False})
    assert (square["width"],square["height"]) == (96,96)
    version = task(lab, "import", source="edit", dataset=base["id"], changes=[change],
                   groups=[dict(group="", tags=["пейзаж"])])
    rows = query(lab, "dataset", id=version["id"])
    assert rows["groups"] == {"96×48":1, "192×144":53}
    alone = query(lab, "dataset", id=version["id"], group="96×48")
    assert alone["total"] == 1 and alone["rows"][0]["tags"] == ["закат в горах","солнце"]
    assert all(r["tags"] == ["пейзаж"] for r in rows["rows"][1:])
    expected = demo_picture(0,False)[0].crop((24,18,168,90)).resize((96,48),Image.Resampling.LANCZOS)
    saved = load_image(Path(version["path"]) / "0000.png")
    assert saved.size == expected.size and ImageChops.difference(expected,saved).getbbox() is None
    modified = task(lab, "import", source="edit", dataset=version["id"],
                    changes=[dict(index=1,tags=[]), dict(index=2,tags=["личный тег"])],
                    groups=[dict(group="96×48", tags=["горный вид"], replace_tags=True),
                            dict(group="192×144", tags=["горы","горы"],resize=[100,100])])
    edited = query(lab, "dataset", id=modified["id"])
    assert edited["groups"] == {"96×48":1,"100×75":53}
    assert [r["tags"] for r in edited["rows"][:4]] == [["горный вид"],[],["личный тег"],["пейзаж","горы"]]
    cleared = task(lab, "import", source="edit", dataset=modified["id"], changes=[],
                   groups=[dict(group="100×75",replace_tags=True,tags=[])])
    result = query(lab, "dataset", id=cleared["id"])
    assert result["rows"][0]["tags"] == ["горный вид"] and not any(r["tags"] for r in result["rows"][1:])
    assert source() == initial
    for extra in (dict(tags=["long"*13]), dict(tags=[str(i) for i in range(25)]),
                  dict(crop=[.5,.1,.4,.7]), dict(resize=[4097,512])):
        with pytest.raises(ValueError):
            imaging.prepare(lab,"imaging_import",dict(source="edit",dataset=base["id"],changes=[change|extra]))


@pytest.mark.parametrize(("arch","objective"), ((designer.UNET,"flow"),(designer.DIT,"diffusion")))
def test_custom_lora_and_merged_copy_match_within_roundoff(lab, tmp_path, arch, objective):
    inputs = pictures(lab,tmp_path / "pairs",captions=True)
    spec = options(inputs, arch, steps=3, vae=True, objective=objective, bridge="tokens", cross_heads=2,
                   patch=2, lr=.002, caption_dropout=0)
    base = task(lab,"train",**spec)
    adapter = task(lab,"train",**(spec | dict(mode="lora",base=base["id"],rank=2,steps=2)))
    info = adapter["meta"]
    report = info["training"]
    assert report["frozen_before"] and report["frozen_before"] == report["frozen_after"]
    assert report["components"]["adapter"]["trainable"] == info["parameters"]
    exported = task(lab,"export",item=adapter["id"])
    recovered = task(lab,"import",source="model",path=exported["path"],base=base["id"])
    assert recovered["meta"]["sha256"] == info["sha256"]
    scale = .65
    net, _ = bundle.from_library(lab,base["id"],adapter=recovered["id"],strength=scale)
    original, clean = bundle.from_library(lab,base["id"])
    merged = task(lab,"export",item=recovered["id"],merge=True,adapter_scale=scale)
    restored = task(lab,"import",source="model",path=merged["path"])
    copy, saved = bundle.from_library(lab,restored["id"])
    assert saved["rank"] == 0 and saved["sha256"] != clean["sha256"]
    assert not restored["meta"]["adapter"] and saved["base_hash"] is None
    affected = []
    before = original.state_dict()
    after = copy.state_dict()
    for name,param in net.state_dict().items():
        if name in before:
            assert torch.equal(before[name],param)
    for name, layer in net.named_modules():
        if isinstance(layer,Projection):
            key = name+".weight"
            expected = before[key] + scale * (layer.up @ layer.down)
            torch.testing.assert_close(after[key], expected, atol=0, rtol=0)
            if not torch.equal(after[key], before[key]):
                affected.append(key)
    assert any(k.startswith("bridge.") for k in affected) and any(k.startswith("body.") for k in affected)
    assert bundle.manifest(Path(base["path"]))["sha256"] == clean["sha256"]
    sample = settings.SAMPLE_DEFAULTS | dict(seed=113,prompt="red circle",steps=4,
                                            algorithm="euler" if objective=="flow" else "ddim")
    with torch.no_grad():
        def render(model):
            return dynamics.draw(model.eval(), clean["config"], sample, None,None,None)
        live = render(net)
        flattened = render(copy)
        set_strength(net,0)
        reference = render(original)
        assert torch.equal(render(net), reference) and not torch.equal(reference, live)
        torch.testing.assert_close(flattened, live, atol=5e-5, rtol=1e-4)
    request = dict(prompt="red circle",seed=113,steps=4,width=16,height=16,algorithm=sample["algorithm"])
    first = task(lab,"generate",model=base["id"],adapter=adapter["id"],adapter_scale=scale,**request)
    second = task(lab,"generate",model=restored["id"],**request)
    live_pixels = load_image(Path(first["path"]) / "result.png")
    fused_pixels = load_image(Path(second["path"]) / "result.png")
    assert max(hi for _,hi in ImageChops.difference(live_pixels,fused_pixels).getextrema()) <= 1
