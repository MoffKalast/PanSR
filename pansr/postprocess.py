import torch
import torch.nn.functional as F
from torchvision.ops import nms


def query_scores(mask_cls, transform_eval, temperature):
	probs = mask_cls.float().sigmoid()

	if transform_eval:
		probs = F.softmax(probs / temperature, dim=-1)

	return probs.max(-1)


def suppress_duplicates(scores, boxes, mask_logits, candidates, box_threshold, mask_threshold):
	keep = torch.zeros_like(candidates)
	idx = candidates.nonzero().squeeze(1)

	if len(idx) == 0:
		return keep

	if box_threshold < 1:
		idx = idx[nms(boxes[idx].float(), scores[idx].float(), box_threshold)]
	else:
		idx = idx[scores[idx].argsort(descending=True)]

	if mask_logits is not None and mask_threshold < 1 and len(idx) > 1:
		binary = (mask_logits[idx] > 0).flatten(1).float()
		area = binary.sum(1)
		covered = ((binary @ binary.T) / area.clamp(min=1)[None]).cpu()
		nonempty = (area > 0).cpu()
		alive = torch.ones(len(idx), dtype=torch.bool)

		for j in range(1, len(idx)):
			if nonempty[j] and (alive[:j] & nonempty[:j] & (covered[:j, j] >= mask_threshold)).any():
				alive[j] = False

		idx = idx[alive.to(idx.device)]

	keep[idx] = True
	return keep


def assign_pixels(scores, isthing, mask_logits, resize, overlap_threshold, chunk_size, fill_void=None):
	shape = resize(mask_logits[:1]).shape[-2:]
	device = mask_logits.device
	index = torch.full(shape, -1, dtype=torch.int64, device=device)
	best = torch.zeros(shape, device=device)

	if len(scores) == 0:
		return index, best, []

	bg_val = torch.full(shape, float("-inf"), device=device)
	fg_val = bg_val.clone()
	bg_idx = torch.zeros(shape, dtype=torch.int64, device=device)
	fg_idx = bg_idx.clone()

	for start in range(0, len(scores), chunk_size):
		prob = scores[start:start + chunk_size, None, None] * resize(mask_logits[start:start + chunk_size]).float().sigmoid()
		thing = isthing[start:start + chunk_size, None, None]

		for val, idx, part in ((bg_val, bg_idx, prob * ~thing), (fg_val, fg_idx, prob * thing)):
			v, i = part.max(0)
			better = v > val
			val[better] = v[better]
			idx[better] = i[better] + start

	foreground = fg_val > 0.5
	assigned_ids = torch.where(foreground, fg_idx, bg_idx)
	best = torch.where(foreground, fg_val, bg_val)
	del bg_val, fg_val, fg_idx, foreground
	segments = []

	for start in range(0, len(scores), chunk_size):
		binary = resize(mask_logits[start:start + chunk_size]) >= 0

		for j in range(len(binary)):
			k = start + j
			assigned = assigned_ids == k
			mask = assigned & binary[j]

			present = mask.any() if fill_void is None else (assigned & (best >= fill_void)).any()

			if not present or assigned.sum() < overlap_threshold * binary[j].sum():
				continue

			index[mask] = k
			segments.append(k)

	if fill_void is not None and segments:
		kept = torch.zeros(len(scores), dtype=torch.bool, device=device)
		kept[segments] = True
		void = (index < 0) & (best >= fill_void)
		winner = kept[assigned_ids] & void
		index[winner] = assigned_ids[winner]
		stuff = kept[bg_idx] & ~isthing[bg_idx] & void & ~winner
		index[stuff] = bg_idx[stuff]

	return index, best, segments


def merge_fragments(index, segments, isthing, raw_logits, resize, contact_threshold, evidence_threshold):
	height, width = index.shape
	info = {}

	for k in segments:
		if not isthing[k]:
			continue

		ys, xs = (index == k).nonzero(as_tuple=True)

		if len(ys):
			info[k] = [len(ys), ys.min().item(), ys.max().item(), xs.min().item(), xs.max().item()]

	merged = set()

	for b in sorted(info, key=lambda k: info[k][0]):
		area_b, by0, by1, bx0, bx1 = info[b]
		y0, y1, x0, x1 = max(by0 - 1, 0), min(by1 + 2, height), max(bx0 - 1, 0), min(bx1 + 2, width)
		crop = index[y0:y1, x0:x1]
		mask_b = crop == b
		ring = F.max_pool2d(mask_b[None, None].float(), 3, 1, 1)[0, 0].bool() & ~mask_b
		perimeter = ring.sum().item()

		if perimeter == 0:
			continue

		neighbours, counts = crop[ring].unique(return_counts=True)
		target, target_evidence = None, evidence_threshold

		for a, contact in zip(neighbours.tolist(), counts.tolist()):
			if a not in info or a == b or info[a][0] <= area_b or contact < contact_threshold * perimeter:
				continue

			evidence = resize(raw_logits[a:a + 1])[0, y0:y1, x0:x1].float().sigmoid()[mask_b].mean().item()

			if evidence >= target_evidence:
				target, target_evidence = a, evidence

		if target is None:
			continue

		crop[mask_b] = target
		a = info[target]
		info[target] = [a[0] + area_b, min(a[1], by0), max(a[2], by1), min(a[3], bx0), max(a[4], bx1)]
		del info[b]
		merged.add(b)

	return [k for k in segments if k not in merged]


def panoptic_postprocess(mask_cls, mask_logits, boxes, thing_ids, resize, raw_logits=None, transform_eval=True, temperature=0.06, object_threshold=0.0, overlap_threshold=0.0, box_nms=0.75, mask_nms=0.8, merge_contact=0.15, merge_evidence=0.3, chunk_size=16, fill_void=None):
	scores, labels = query_scores(mask_cls, transform_eval, temperature)
	isthing = torch.isin(labels, thing_ids.to(labels.device))
	candidates = (scores > object_threshold) & (labels > 0)
	keep = (candidates & ~isthing) | suppress_duplicates(scores, boxes, mask_logits, candidates & isthing, box_nms, mask_nms)
	kept = keep.nonzero().squeeze(1)
	scores, labels, isthing = scores[kept], labels[kept], isthing[kept]

	index, best, segments = assign_pixels(scores, isthing, mask_logits[kept], resize, overlap_threshold, chunk_size, fill_void)

	if raw_logits is not None and merge_evidence < 1 and len(segments) > 1:
		segments = merge_fragments(index, segments, isthing.tolist(), raw_logits[kept], resize, merge_contact, merge_evidence)

	return {"index": index, "best": best, "segments": segments, "queries": kept, "labels": labels, "scores": scores, "isthing": isthing}
