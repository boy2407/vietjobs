# Methods for inputs that legitimately carry several class labels (ambiguous labels, not random flips)

Scope: what is known, with measured evidence, about training and evaluating a classifier when the same input carries several different labels. Setting to keep in mind: VietJobs, 16 classes, frozen PhoBERT + small head, macro-F1; 7,747 of 30,279 rows (3,453 identical-text groups) carry conflicting labels; majority-vote oracle caps macro-F1 at about 0.81. Already measured in the project: group soft labels +0.0004 macro-F1 (neutral); SCE and GCE -0.006 to -0.007; logit adjustment collapsed on top of class weights. Constraint: no relabelling.

Every citation below was opened during this research. Numbers are quoted from the paper's text or tables. Where only the abstract could be read, the note says so.

## 1. Why group soft labels are neutral when identical inputs already sit in the training set

### Takeaway
With identical texts already present as separate rows, ordinary cross-entropy on those rows already trains toward the group's empirical label distribution, so replacing them with an explicit soft target changes almost nothing. The closest primary evidence is Peterson et al. (2019): training on hard labels *sampled* from the human distribution gave the same results as training on the soft distribution itself.

### Cited Findings
- Peterson, Battleday, Griffiths, Russakovsky, "Human uncertainty makes classification more robust", ICCV 2019 (arXiv:1908.07086). They fine-tuned eight CIFAR-10 CNNs on CIFAR-10H, a dataset with about 50 human labels per image. They compared "FT CIFAR10H soft targets" against "FT CIFAR10H sampled hard targets", where each epoch draws one hard label per image from the human distribution. The two came out practically identical in held-out cross-entropy. DenseNet scored 0.32 vs 0.31 on held-out human labels, and 0.40 vs 0.40 on CIFAR10.1v4. Shake-Shake scored 0.26 vs 0.27, and 0.27 vs 0.27. — [arXiv:1908.07086](https://arxiv.org/abs/1908.07086) (Table 1 of the PDF)
- In the same paper, "category soft targets" (one soft vector per class, from class-level confusion) were also effective, "but to a lesser degree" than image-level soft labels. — [arXiv:1908.07086](https://arxiv.org/abs/1908.07086)
- In the same paper, the accuracy gains from human soft labels were small and the cross-entropy gains large. Accuracy rose from 83.5% to 84.5% on CIFAR10 and from 49.4% to 51.4% on the far-out-of-distribution set. Cross-entropy fell by 29% (0.7 to 0.5) and by 38% (2.9 to 1.8). The authors say they "found no loss in accuracy when using human labels". — [arXiv:1908.07086](https://arxiv.org/abs/1908.07086)

### Inferences
- Algebra, not a citation: suppose a group of n identical inputs x carries labels with counts c_k. The summed per-row CE is −Σ_k c_k log p_k(x), which equals n · CE(soft target c/n, p(x)). The gradients are therefore identical, up to the weight n per group. A group soft label used once per row reproduces exactly the same objective. Deduplicating to one soft row per group only changes the group weight from n to 1. Either way the gain should be about zero, which matches the measured +0.0004.
- Peterson's sampled-hard ≈ soft result is the empirical counterpart of that algebra: hard labels drawn from the distribution carry the same training signal as the distribution itself.
- Soft labels help when they add information the hard rows do not already carry: many independent judgments for an input that otherwise appears once, or within-class similarity structure. In VietJobs the "annotators" are the reposts themselves, so no information is added.

### Gaps
- No paper was found that tests explicit soft labels against duplicated hard rows of the same text. The identity above is a derivation, not a measured result.

## 2. Label distribution learning and soft-label training from annotator distributions: accuracy or only calibration?

### Takeaway
The evidence says soft-label training reliably improves fit to the label distribution (cross-entropy, entropy correlation, calibration-like measures). It improves hard accuracy only in some conditions, chiefly many high-quality judgments per item. Against an adjudicated gold label it usually does not win on hard metrics. Against majority vote it wins.

### Cited Findings
- Geng, "Label Distribution Learning" (arXiv:1408.6027, v2 2016). LDL is proposed as a generalisation that covers single-label and multi-label learning. The paper presents six LDL algorithms, tested on one artificial and fifteen real datasets with six distribution measures. Specialised algorithms performed best. The arXiv page lists no venue. The task brief cites IEEE TKDE 2016, but that venue was not confirmed on the page opened. — [arXiv:1408.6027](https://arxiv.org/abs/1408.6027)
- Uma, Fornaciari, Hovy, Paun, Plank, Poesio, "A Case for Soft Loss Functions", HCOMP 2020, vol. 8(1), pp. 173–177, DOI 10.1609/hcomp.v8i1.7478. Table 3 compares accuracy across training targets:

  | Task | Gold | Majority vote (MV) | Dawid–Skene | Soft-loss CE |
  |---|---|---|---|---|
  | POS | 89.22 | 77.90 | 77.46 | 80.03 |
  | LabelMe | 97.21 | 80.36 | 83.43 | 84.85 |
  | CIFAR-10H | 65.22 | 65.68 | 65.65 | 66.64 |

  Soft-loss had the lowest cross-entropy on all three tasks: 1.67, 1.64 and 1.11. The authors conclude that soft training "does not in general outperform gold with respect to hard evaluation metrics". It does so only with "a substantial number of annotations per item and high quality annotations". — [AAAI HCOMP page](https://ojs.aaai.org/index.php/HCOMP/article/view/7478) · [PDF](https://cdn.aaai.org/ojs/7478/7478-64-10845-1-2-20200925.pdf)
- Uma et al., "Learning from Disagreement: A Survey", JAIR 72 (2021), DOI 10.1613/jair.1.12752. Training directly on soft labels did best under both hard and soft evaluation on datasets with many high-quality judgments per item. Elsewhere, combining gold and soft labels gave the best hard-evaluation results. The relative ranking of methods depends heavily on the evaluation chosen. — [JAIR](https://www.jair.org/index.php/jair/article/view/12752)
- Fornaciari, Uma, Paun, Plank, Hovy, Poesio, "Beyond Black & White: Leveraging Annotator Disagreement via Soft-Label Multi-Task Learning", NAACL 2021, pp. 2591–2597. The soft-label distribution is an *auxiliary* task next to the hard-label loss. It is reported to reduce the penalty on ambiguous items, mitigate overfitting and "significantly" improve performance across NLP tasks. The numbers were not read; only the abstract was opened. — [ACL Anthology](https://aclanthology.org/2021.naacl-main.204/)
- Collins, Bhatt, Weller, "Eliciting and Learning with Soft Labels from Every Annotator", HCOMP 2022 (arXiv:2207.00810). Soft labels elicited from each annotator (CIFAR-10S) reach performance comparable to earlier methods with far fewer annotators. The abstract gives no numbers. — [arXiv:2207.00810](https://arxiv.org/abs/2207.00810)

### Inferences
- VietJobs has no gold label, only reposted labels, so the relevant comparison is soft vs majority vote. There the literature shows a soft-label advantage, but in VietJobs hard duplicates already behave like soft labels (§1). This explains the neutral result.
- The Fornaciari multi-task variant (hard CE plus an auxiliary soft head) is the one soft-label design not already covered by the project's experiment. It uses no relabelling. Expect at most a small effect; the gains reported there are not quantified in what was read.
- Expect better calibration and cross-entropy from soft targets rather than better macro-F1. If the thesis needs to show a benefit, report NLL/ECE next to macro-F1.

### Gaps
- No numeric results were read for Fornaciari 2021 or Collins 2022 beyond the abstracts.

## 3. Multi-label reformulation (sigmoid/BCE) and evaluation that accepts any label in the group's set

### Takeaway
The strongest primary evidence is Beyer et al. (2020) on ImageNet. Switching softmax to per-class sigmoid BCE gave consistent but small gains, +0.2 to +1.4 points of "ReaL" accuracy. ReaL accuracy counts a top-1 prediction correct if it lies in the image's set of plausible labels. This is exactly the "accept any label in the group" evaluation. It changes the metric, not the model.

### Cited Findings
- Beyer, Hénaff, Kolesnikov, Zhai, van den Oord, "Are we done with ImageNet?", arXiv:2006.07159 (2020). The paper defines ReaL accuracy: the model's top-1 prediction "is deemed correct if it is included in the set of labels, and incorrect otherwise". The stated aim is to "no longer penalise models for predicting one of multiple plausible labels". About 29% of re-annotated images either contain several objects or a class with several synonym labels. — [arXiv:2006.07159](https://arxiv.org/abs/2006.07159)
- Same paper, Table 2, ResNet-50 at 90 / 270 / 900 epochs. The baseline scored 82.5 / 82.9 / 81.6 ReaL. With sigmoid it scored 83.0 / 83.9 / 82.7 ReaL (+0.5 / +1.4 / +0.2 over the 90-epoch baseline row). With "Clean" it scored 82.8 / 83.7 / 83.3, and with both 83.1 / 84.3 / 84.1. On ResNet-152, sigmoid at 900 epochs was −1.4 ReaL relative to the 90-epoch baseline row, so the effect is not always positive. Here the sigmoid loss was trained on the *original single labels*, not on label sets. — [arXiv:2006.07159](https://arxiv.org/abs/2006.07159) (PDF Table 2)
- In the same paper, "Clean" means *removing* the roughly 10% of training images whose label disagreed with a cross-validated BiT-L model. This is filtering, not relabelling. — [arXiv:2006.07159](https://arxiv.org/abs/2006.07159)
- In the same paper, second and third predictions have much lower ReaL accuracy than the first. They are still far above chance and correlate with first-prediction accuracy. — [arXiv:2006.07159](https://arxiv.org/abs/2006.07159)

### Inferences
- For VietJobs, a "group-ReaL" macro-F1 or accuracy is computable without relabelling. A prediction would count as correct if it lies in the set of labels observed for that identical-text group. It must be reported *alongside* the standard metric, never instead of it. It measures how much of the error is the ambiguity ceiling.
- Sigmoid BCE with group label sets as multi-hot targets is a legitimate no-relabelling formulation. The ImageNet gains (≤ 1.4 points, and even softmax-with-sigmoid on single labels) suggest the expected effect is small. Note that the test protocol must still pick one class (argmax of the sigmoids) for standard macro-F1.
- Beyer's "Clean" is closer to the project constraint than relabelling, but it removes rows. Whether removal is allowed is a decision for the author. The VietJobs v3 split already removed 17-column label conflicts.

### Gaps
- No primary source was found that trains with multi-hot targets built from *duplicate-group label sets* in text classification and reports macro-F1.

## 4. Set-valued / top-k prediction and conformal prediction sets

### Takeaway
Set-valued prediction is the principled answer when the input is genuinely ambiguous. The model outputs a small set with a coverage guarantee instead of one label. It does not raise top-1 macro-F1; it adds a second, honest metric (coverage at a given average set size, or top-2 accuracy). One paper shows that standard conformal calibration on majority-voted labels under-covers when experts disagree.

### Cited Findings
- Chzhen, Denis, Hebiri, Lorieul, "Set-valued classification – overview via a unified framework", arXiv:2102.12318 (2021). Modern datasets "can be highly ambiguous", and set-valued prediction is "a natural way to deal with this ambiguity". The survey unifies the formulations, derives optimal strategies and plug-in algorithms, and compares them experimentally. — [arXiv:2102.12318](https://arxiv.org/abs/2102.12318)
- Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification", arXiv:2107.07511 (2021). Conformal sets wrap any pretrained model and contain the true label with a user-chosen probability, e.g. 90%. The guarantee is non-asymptotic and needs no distributional assumptions. — [arXiv:2107.07511](https://arxiv.org/abs/2107.07511)
- Romano, Sesia, Candès, "Classification with Valid and Adaptive Coverage", NeurIPS 2020 (arXiv:2006.02544). The paper introduces a new conformity score for categorical labels with marginal coverage, adapting to the data. It reports favourable *approximate* conditional coverage empirically, not as a formal guarantee. — [arXiv:2006.02544](https://arxiv.org/abs/2006.02544)
- Stutz, Roy, Matejovicova, Strachan, Cemgil, Doucet, "Conformal prediction under ambiguous ground truth", arXiv:2307.09302 (2023). Calibrating CP on voted one-hot labels gives guarantees for the *voted* labels, not the real label distribution. In a dermatology case study, CP calibrated for 72% coverage fell short by about 10% on average against expert annotations. Monte Carlo CP, which samples pseudo-labels from an aggregated label distribution, closes the gap. — [arXiv:2307.09302](https://arxiv.org/abs/2307.09302)
- Berrada, Zisserman, Kumar, "Smooth Loss Functions for Deep Top-k Classification", ICLR 2018 (arXiv:1802.07595). Smoothed top-k margin losses, with CE as a special case, were "more robust to noise and overfitting than cross-entropy" at k=5 when data were limited or noisy. The abstract gives no figures. — [arXiv:1802.07595](https://arxiv.org/abs/1802.07595)

### Inferences
- For VietJobs, the cheapest step is reporting top-2 accuracy or top-2 macro-recall from the existing model on `dev`; it needs no training. A conformal set on `dev` can follow: calibrate on part of `dev`, report coverage and mean set size.
- Stutz et al. imply that calibrating on the single row label under-covers. Calibration should sample the row's label from its group's label distribution, as in Monte Carlo CP. The group labels come from the data itself, so this is not relabelling.

### Gaps
- No primary source reports conformal or top-k results on job-posting or occupation classification.

## 5. Partial-label learning (candidate label sets)

### Takeaway
Partial-label learning (PLL) fits the data format: each identical-text group gives a candidate set. But its standard assumption is that exactly one candidate is the true label. When several labels are genuinely valid, PLL methods will push the model to pick one candidate per input. That matches the top-1 metric, but the choice is learned rather than given.

### Cited Findings
- Cour, Sapp, Taskar, "Learning from Partial Labels", JMLR 12 (2011), pp. 1501–1536. Each instance has a candidate set "and exactly one is correct". The paper gives a convex loss with consistency analysis. Character naming on 16 episodes of *Lost* reached about 6% error. — [JMLR](https://jmlr.org/papers/v12/cour11a.html)
- Lv, Xu, Feng, Niu, Geng, Sugiyama, "Progressive Identification of True Labels for Partial-Label Learning" (PRODEN), ICML 2020 (arXiv:2002.08053). PRODEN is a risk estimator with classifier-consistency, compatible with any model, loss and SGD. It progressively re-weights candidates by the model's own confidence. The paper assumes one true label within the candidate set and reports state of the art; no numbers appear in the abstract. — [arXiv:2002.08053](https://arxiv.org/abs/2002.08053)

### Inferences
- Applying PRODEN with candidate set = group label set changes no labels; it only reweights the loss. It amounts to soft labels that sharpen toward the model's own preferred candidate (self-training inside the set). It may help top-1 macro-F1 more than fixed soft labels, but it is an untested estimate for this setting.
- PRODEN's re-weighting interacts with class weights the same way logit adjustment did, so check minority classes separately.

### Gaps
- No evidence was found of PLL applied where several candidates are *all* valid (multi-valid ambiguity, as opposed to a single hidden truth).

## 6. Merging confusable classes and hierarchical labels

### Takeaway
Hierarchy-aware losses are documented to reduce the *severity* of mistakes. Merging classes raises any metric mechanically but changes the task. Both use only the label structure, not relabelled rows.

### Cited Findings
- Bertinetto, Mueller, Tertikas, Samangooei, Lord, "Making Better Mistakes: Leveraging Class Hierarchies with Deep Networks", CVPR 2020 (arXiv:1912.09393). The paper makes two simple modifications of cross-entropy that use a class hierarchy. They "outperform the prior art under several metrics" on tieredImageNet and iNaturalist'19, motivated by reducing how severe the mistakes are. The exact trade-off against top-1 error was not read (abstract only). — [arXiv:1912.09393](https://arxiv.org/abs/1912.09393)
- Peterson et al. (2019): class-level soft targets, built from aggregated class confusions, helped less than item-level soft targets. — [arXiv:1908.07086](https://arxiv.org/abs/1908.07086)

### Inferences
- In VietJobs, a two-level evaluation is possible without relabelling: macro-F1 on the 16 classes plus macro-F1 on merged groups of the most-confused pairs. Choose the groups from the `dev` confusion matrix or from the conflict-pair counts. The merged-group score is a reporting device. It must not replace the 16-class result.

### Gaps
- No primary source quantifies how merging classes changes macro-F1 under label ambiguity.

## 7. Learning from crowds / annotator modelling

### Takeaway
Crowd models (Raykar et al. 2010; Rodrigues & Pereira 2018) assume one hidden true label per item and labels from *identifiable* annotators. VietJobs has neither: reposts are not identifiable annotators, and the ambiguity is treated as legitimate. The methods fit poorly. Soft-loss CE matched or beat them in Uma et al. 2020.

### Cited Findings
- Raykar, Yu, Zhao, Hermosillo Valadez, Florin, Bogoni, Moy, "Learning From Crowds", JMLR 11 (2010), pp. 1297–1322. "Let y be the actual (unobserved) label… Each annotator provides a version of this hidden true label". Each annotator j has sensitivity α_j and specificity β_j, and EM jointly estimates the classifier, those rates and the hidden labels. Annotators are conditionally independent given the true label. — [JMLR](https://jmlr.org/papers/v11/raykar10a.html) (PDF §2)
- Rodrigues & Pereira, "Deep learning from crowds", AAAI 2018 (arXiv:1709.01779). The paper adds a "crowd layer" on a deep network to learn annotator reliabilities and biases end to end. It reports state of the art on crowdsourced classification, regression and sequence labelling; no numbers in the abstract. — [arXiv:1709.01779](https://arxiv.org/abs/1709.01779)
- Uma et al. 2020, Table 3: the deep crowd model DLFC reached 76.50 (POS), 83.54 (LabelMe) and 68.25 (CIFAR-10H) accuracy. Soft-loss CE reached 80.03 / 84.85 / 66.64. — [PDF](https://cdn.aaai.org/ojs/7478/7478-64-10845-1-2-20200925.pdf)

### Inferences
- One possible no-relabelling adaptation: treat the posting source or employer as the "annotator", then fit a crowd layer or a per-source confusion matrix. This is only meaningful if label disagreement is systematic by source. It has not been measured.

### Gaps
- No source was found applying crowd-layer models where the "annotators" are reposts rather than people.

## Summary table (for the report writer)

| Method | No relabelling? | Evidence of hard-metric gain | Expected effect on VietJobs |
|---|---|---|---|
| Group soft labels / LDL | yes | small (Peterson +1.0 pt acc CIFAR10); none vs gold (Uma 2020) | ≈0 because duplicates already average (measured +0.0004) |
| Hard CE + auxiliary soft head (Fornaciari 2021) | yes | "significant" (abstract; numbers not read) | untested, likely small |
| Sigmoid BCE / multi-hot group targets (Beyer 2020) | yes | +0.2 to +1.4 ReaL pts on ImageNet; one −1.4 case | small |
| Group-set ("ReaL-style") evaluation | yes | metric change, not a model gain | shows the share of error that is ambiguity |
| Top-k / conformal sets (Romano 2020; Stutz 2023) | yes | coverage guarantees; voted-label CP under-covers about 10% | adds an honest set metric |
| Partial-label learning (PRODEN) | yes | SOTA under one-true-label assumption | untested; assumption mismatch |
| Hierarchy / merged classes (Bertinetto 2020) | yes (structure only) | fewer severe mistakes | reporting device |
| Crowd models (Raykar 2010; Rodrigues 2018) | yes | below soft-loss CE in Uma 2020 | poor fit, no identifiable annotators |
| Remove conflicting rows (Beyer "Clean") | removal, not relabelling | +0.3 to +1.6 ReaL pts | author's decision |
