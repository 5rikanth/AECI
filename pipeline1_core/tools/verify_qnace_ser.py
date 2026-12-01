"""Verify the QnAce SER model on THIS machine (run it on the RTX 3050 laptop).

    conda activate indicconformer
    set QNACE_MODEL_DIR=C:\\Users\\Srikanth\\Desktop\\ESR
    python tools\\verify_qnace_ser.py tests\\audio\\A_speech_only.wav --device cuda

Prints: checkpoint structure, label check, the device the model really ran on (+ GPU name and peak VRAM), the SER scores, and a final
line  SER OPERATIONAL: yes/no  that is "yes" ONLY if a real inference returned status ok.  Nothing is trained or modified."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--device", default=None, help="auto | cpu | cuda")
    a = ap.parse_args()
    import torch
    from ser_qnace_agent import QnAceSERAgent
    d = a.model_dir or os.environ.get("QNACE_MODEL_DIR") or "qnace_model"
    print("model dir:", d, "| torch", torch.__version__, "| cuda available:", torch.cuda.is_available(),
          "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
    ck = torch.load(os.path.join(d, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    print("checkpoint keys:", list(ck), "| tensors:", len(ck["model_state_dict"]), "| emotions:", ck["emotions"])
    cfg = json.load(open(os.path.join(d, "config.json")))
    lab = [cfg["id2label"][str(i)] for i in range(cfg["num_labels"])]
    print("config labels match checkpoint:", lab == ck["emotions"], "| classifier outputs:", ck["model_state_dict"]["classifier.12.weight"].shape[0])
    del ck
    agent = QnAceSERAgent(model_dir=d, device=a.device)
    st = agent.availability()
    print("load:", st["status"], json.dumps(st.get("data") or st.get("message"), default=str)[:400])
    if st["status"] != "ok":
        print("SER OPERATIONAL: no"); return 1
    if agent.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    r = agent.analyze_file(a.wav)
    print(json.dumps(r, indent=2, ensure_ascii=False, default=str))
    if agent.device.startswith("cuda"):
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e6:.0f} MB")
    print("ran on device:", agent.load_info.get("device"), "|", agent.load_info.get("device_note", ""))
    okay = r["status"] == "ok"
    print("SER OPERATIONAL:", "yes" if okay else "no", f"(device={agent.load_info.get('device')})")
    return 0 if okay else 1


if __name__ == "__main__":
    sys.exit(main())
