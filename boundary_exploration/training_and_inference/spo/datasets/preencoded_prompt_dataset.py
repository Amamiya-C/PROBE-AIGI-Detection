import json
import os

from torch.utils.data import Dataset

from .builder import DATASETS


@DATASETS.register_module()
class PreEncodedPromptDataset(Dataset):
    def __init__(self, index_json_path, caption_key="prompt"):
        with open(index_json_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.caption_key = caption_key
        self.index_dir = os.path.dirname(os.path.abspath(index_json_path))

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        info = self.meta[idx]
        prompt = info[self.caption_key]
        embedding_path = os.path.expanduser(info["embedding_path"])
        if not os.path.isabs(embedding_path):
            embedding_path = os.path.normpath(os.path.join(self.index_dir, embedding_path))
        sample = {
            "prompt": prompt,
            "embedding_path": embedding_path,
        }
        return sample

    @staticmethod
    def collate_fn(examples, **kwargs):
        prompts = [item["prompt"] for item in examples]
        embedding_paths = [item["embedding_path"] for item in examples]

        return dict(
            prompts=prompts,
            embedding_paths=embedding_paths,
        )
