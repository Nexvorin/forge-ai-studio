"""Read only requested batches. No image tensor is constructed in the controller."""
from array import array
from collections import OrderedDict
from contextlib import ExitStack
from operator import index

from forge.data.common import checkpoint, progress

from .index import catalog
from .settings import BAD_DATA, DDPM, bounded, require


def caption(row):
    return " ".join((row["caption"], *row["tags"])).strip()


class PictureStream:
    """One reader per worker. Split by decoded-pixel digest, independent of file order."""

    def __init__(self, ctx, p, config):
        self.resources = ExitStack()
        self.cache = OrderedDict()
        self.closed = False
        self.config = config
        self.control = ctx.control
        self.monitor_batch = None
        size = config["width"] * config["height"] * 3 * 4
        require(size > 0)
        self.capacity = min(512, (64 << 20) // size)
        self.train_indices = array("I")
        self.validation_indices = array("I")
        try:
            self.data = self.resources.enter_context(catalog(ctx.store, p["dataset"], ctx.control))
            ratio = bounded(p.get("validation_percent", 10), 0, 50, real=True)
            reserve = min(len(self.data)-1, int(len(self.data) * (ratio/100)))
            for n, i in enumerate(self.data.ordered_ids()):
                if n % 4096 == 0:
                    checkpoint(ctx.control)
                    progress(ctx.emit, "Разделение выборки", n, len(self.data))
                (self.validation_indices if n < reserve else self.train_indices).append(i)
            require(len(self.train_indices) and len(self.train_indices)+len(self.validation_indices) == len(self.data), BAD_DATA)
            self.prompt = ""
            if config.get("architecture") != DDPM and config.get("text_encoder") != "none":
                self.prompt = self._first_caption(self.train_indices)[1]
                if not self.prompt:
                    chosen, self.prompt = self._first_caption(self.validation_indices)
                    if chosen is not None:
                        # Keep a rare annotated sample on the training side.
                        self.validation_indices.remove(chosen)
                        self.train_indices.append(chosen)
                self.prompt = (p.get("prompt") or self.prompt)[:512]
        except BaseException:
            self.close()
            raise

    def _first_caption(self, indices):
        for pos, i in enumerate(indices):
            if pos % 512 == 0:
                checkpoint(self.control)
            value = caption(self.data[i])
            if value:
                return i, value
        return None, ""

    def __len__(self):
        return len(self.data)

    def batch(self, indices):
        import torch
        from .network import image_tensor

        require(not self.closed and len(indices) > 0, BAD_DATA)
        pictures = torch.empty((len(indices), 3, self.config["height"], self.config["width"]),
                               dtype=torch.float32, device="cpu")
        captions = []
        for position, raw_index in enumerate(indices):
            if self.monitor_batch and position and position % 8 == 0:
                self.monitor_batch()
            i = index(raw_index)
            if i in self.cache:
                tensor, prompt = self.cache.pop(i)
            else:
                row = self.data[i]
                prompt = caption(row)
                with self.data.picture(i, row) as image:
                    tensor = image_tensor(image, self.config)
            pictures[position].copy_(tensor)
            captions.append(prompt)
            if self.capacity:
                self.cache[i] = tensor, prompt
                if len(self.cache) > self.capacity:
                    self.cache.popitem(last=False)
            del tensor
        return pictures, captions

    def close(self):
        self.closed = True
        self.cache.clear()
        self.resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def build_stream(ctx, p, config):
    return PictureStream(ctx, p, config)
