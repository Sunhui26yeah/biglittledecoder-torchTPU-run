# matmul precision and speed probe: original BiLD model, a few validation sentences, CPU float32 as reference
import torch, time, sys, warnings; warnings.filterwarnings("ignore")
from transformers import AutoModelForSeq2SeqLM, T5Tokenizer
from datasets import load_dataset
S="kssteven/mT5-small-iwslt2017-de-en-bild-aligned"
tok=T5Tokenizer.from_pretrained("google/mt5-small"); d=load_dataset("iwslt2017","iwslt2017-de-en",split="validation[:4]")["translation"]
m=AutoModelForSeq2SeqLM.from_pretrained(S).eval(); b=[(tok(x["de"],return_tensors="pt").input_ids, tok(x["en"],return_tensors="pt").input_ids) for x in d]
f=lambda mm,dev:[mm(input_ids=i.to(dev),labels=l.to(dev)).logits.float().cpu() for i,l in b]
with torch.no_grad():
    c=f(m,"cpu"); m.to("tpu")
    for p in ("medium","high","highest"):
        torch.set_float32_matmul_precision(p); t=f(m,"tpu"); s=time.time(); t=f(m,"tpu"); e=time.time()-s
        print(p, "max |logit diff| %.5f"%max((x-y).abs().max().item() for x,y in zip(c,t)), "mean %.6f"%(sum((x-y).abs().mean().item() for x,y in zip(c,t))/4), "warm s/sentence %.3f"%(e/4), flush=True)
