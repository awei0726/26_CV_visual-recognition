"""Exercise FaceMesh, teacher extraction and one TF4 training update on two clips."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import prepare_tf4 as prep
import extract_tf4 as kd
import train_tf4 as train


def check(data, tmp):
    torch.set_num_threads(2)
    prep._init_worker("facemesh")
    teacher = kd.load_teacher()
    records, attention = [], {}
    for split, manifest in [("grid", "grid_train"), ("lombard", "lombard_all")]:
        row = kd.read_jsonl(kd.ROOT / f"data/tf4/{manifest}.jsonl")[0]
        key = row["id"]
        raw = (data / "GRID" / (key + ".mpg") if split == "grid" else
               data / "LombardGRID/raw/lombardgrid/front" / (key.split("/")[1] + ".mov"))
        roi = tmp / (key + ".npy")
        result = prep._extract_job((key, str(raw), None, str(roi)))
        print(result)
        if result[0] != "ok" or result[-1] != row["length"]:
            raise RuntimeError(result)
        kd.extract_split(teacher, [row], tmp, tmp / split, attention, batch_size=1, label=split)
        records.append(dict(id=key, roi_path=roi, kd_path=tmp / split / (key + ".pt"),
                            targets=kd.VOCAB.encode_text(row["text"])))
    ds = train.StudentCStreamDataset(records)
    ids, video, lengths, targets, tlen, mask, feat, ctc = train.collate_student_c([ds[0], ds[1]])
    mask, targets = mask.cuda(), targets.cuda()
    video = train.augment_clip_strong_88(video.cuda().unsqueeze(2).float() / 255, mask)
    tgt_in, tgt_out, tgt_pad = train.build_att_targets(targets, tlen, video.device)
    model = train.StudentCTripleKD(num_tf_layers=4).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        c, a, f = model(video, mask, tgt_in, tgt_pad_mask=tgt_pad)
    att = torch.nn.utils.rnn.pad_sequence([attention[k] for k in ids], batch_first=True)
    la = train.compute_att_kd_loss(a.float(), att.cuda().float(), tgt_out)[0]
    lc = train.FrameLevelCTCKDLoss(mode="kd", kd_weight=0.3, temperature=2.0)(
        c.float(), targets, lengths, tlen, mask, ctc.cuda().float())[0]
    lf = train.compute_feat_kd_loss(f.float(), feat.cuda().float(), mask)
    loss = 0.5 * la + 0.3 * lc + 0.5 * lf
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters())
    opt.step()
    print("TF4 smoke test passed:", loss.item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=kd.ROOT / "data")
    with TemporaryDirectory() as temp:
        check(parser.parse_args().data, Path(temp))
