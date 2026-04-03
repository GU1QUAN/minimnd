from torch.utils.data import Dataset
import torch
import os
import random
from datasets import load_dataset

# 禁用 HuggingFace tokenizer 的多进程并行，避免在 DataLoader 多进程环境中产生死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"

class PretrainDataset(Dataset):
    #INIT
    def __init__(self,tokenizer, data_path, max_length=512):
        super().__init__()
        self.tokenizer=tokenizer
        self.max_length=max_length
        self.samples = self.load_data("json", data_files=data_path,
                                      split="train")  # 使用huggingface的load_data惰性加载数据,避免一次性读入过多的文件
    #__len__
    def __len__(self):
        return len(self.samples)    
    #__getitem__
    #拿到jsonl的每一行
    def __getitem__(self, index):
        sample = self.samples[index]
    #tokenizer编码成input_ids
        tokens = self.tokenizer(str(sample["text"]), add_special_tokens=False, max_length=self.max_length-2, truncation=True).input_ids
    #需要加上EOS，BOS以及PAD
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        input_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        input_ids = torch.Tensor(input_ids, dtype=torch.long)
    #需要自行编写lables,防止PAD参与loss计算
        lables = input_ids
        lables[lables == self.tokenizer.pad_token_id] = -100  # 将PAD token的标签设置为-100，告诉模型忽略这些位置的损失计算
    #编写attetion_mask, 告诉模型哪些有效哪些是PAD
        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()  # 有效位置为1，PAD位置为0
    #我们要输出的input_ids,attention_mask,labels
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": lables}


