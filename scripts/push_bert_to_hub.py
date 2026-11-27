"""Upload the fine-tuned BERT (artifacts/bert-ner) to the Hugging Face Hub.

    pip install huggingface_hub
    huggingface-cli login            # or set HF_TOKEN
    python scripts/push_bert_to_hub.py --repo <your-hf-username>/bert-base-cased-conll2003-ner

Then run the app with  --bert-repo <repo>  or set NER_BERT_REPO=<repo>  (e.g. as a Space variable).
"""
import argparse
import os

from huggingface_hub import HfApi

p = argparse.ArgumentParser()
p.add_argument("--repo", required=True, help="e.g. SamaaOssama/bert-base-cased-conll2003-ner")
p.add_argument("--folder", default=os.path.join("artifacts", "bert-ner"))
p.add_argument("--private", action="store_true")
a = p.parse_args()

api = HfApi()
api.create_repo(a.repo, repo_type="model", private=a.private, exist_ok=True)
api.upload_folder(folder_path=a.folder, repo_id=a.repo, repo_type="model",
                  ignore_patterns=["training_args.bin", "checkpoint-*"],
                  commit_message="Fine-tuned bert-base-cased on CoNLL-2003 NER")
print(f"Uploaded to https://huggingface.co/{a.repo}")
