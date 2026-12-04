# Occupation coding: label inconsistency, inter-coder disagreement, ambiguous categories

Verification legend: **[opened]** = the page was fetched and the claim read on it. **[snippet]** = the claim comes only from a search-engine summary; the primary page could not be opened (403, cookie wall or WAF). Treat [snippet] claims as unverified until the PDF is read.

## Q1. What inter-coder agreement do studies report for occupation coding, and at which level of detail?

### Takeaway
Human coders agree on only about 35-66% of jobs at detailed (4-7 digit) levels, and agreement rises to about 75-85% only at the coarsest (1-2 digit) levels. Agreement falls as the codes get finer. Several authors say there is no true gold standard. A ceiling of about 0.81 macro-F1 on 16 coarse job-board classes is in the same range as human agreement at the 1-2 digit level.

### Cited Findings
- **CANJEM / CAPS-Canada (Rémen et al. 2018).** Two coders coded 1,000 jobs. Inter-rater reliability (IRR, % of jobs coded identically) was:
  - CCDO-1971: 35.7% at 7 digits, 53.5% at 4 digits, 66.5% at 3 digits.
  - ISCO-1968: 43.2% at 5 digits, 55.9% at 3 digits.
  - US-SOC-2010: 48.1% at 6 digits, 53.9% at 5 digits, 62.9% at 3 digits.
  - NOC-2011: 53.2% at 4 digits, 58.8% at 3 digits.
  - These figures pool all coding approaches (Table 4). The CAPS tool raised IRR over manual coding by 2.8-12.8 points (median 6.7).
  - The authors attribute disagreement to incomplete task descriptions, descriptions that do not fit the classification's structure, and personal interpretation by coders. They note that finer resolution gives more chances to disagree.
  - Source: Rémen T., Richardson L., Pilorget C., Palmer G., Siemiatycki J., Lavoué J. "Development of a Coding and Crosswalk Tool for Occupations and Industries." *Annals of Work Exposures and Health* 62(7):796-807, 2018. doi:10.1093/annweh/wxy052. [opened] — [PMC6093321](https://pmc.ncbi.nlm.nih.gov/articles/PMC6093321)
- **AsiaLymph study (Wan et al. 2023, citing Ge 2021).** Agreement between coders was 51% at the 4-digit level and 77% at the 1-digit level. The coding used the Chinese system, which has the ISCO-88 structure. A third coder resolved disagreements.
  - The authors call job coding "inherently a subjective and variable activity" with few true gold standards. They note that the same human coder may assign different codes to the same job on different occasions.
  - The same article cites manual agreement of about 60% in Kennedy et al. 2000, and 36-68% in Kromhout & Vermeulen 2001 and Koeman et al. 2013.
  - Source: Wan W., Ge C.B., Friesen M.C., Locke S.J., Russ D.E., Burstyn I., Baker C.J.O., Adisesh A., Lan Q., Rothman N., Huss A., van Tongeren M., Vermeulen R., Peters S. "Automated Coding of Job Descriptions From a General Population Study: Overview of Existing Tools, Their Application and Comparison." *Annals of Work Exposures and Health* 67(5):663-672, 2023. doi:10.1093/annweh/wxad002. [opened] — [PMC10243927](https://pmc.ncbi.nlm.nih.gov/articles/PMC10243927)
- **Two investigators hand-coding 359 EHR records (Schmitz & Forst 2016).** Agreement was kappa 0.84 (95% CI 0.79-0.88) at the 2-digit industry level and kappa 0.58 (0.52-0.63) at the 4-digit occupation level. The authors treat the moderate 4-digit kappa as a sign of how hard the coding is. Consensus was reached on every case only after discussion.
  - Source: Schmitz M., Forst L. "Industry and Occupation in the Electronic Health Record: An Investigation of the NIOSH Industry and Occupation Computerized Coding System." *JMIR Medical Informatics* 4(1):e5, 2016. doi:10.2196/medinform.4839. [opened] — [PMC4771928](https://pmc.ncbi.nlm.nih.gov/articles/PMC4771928)
- **SHARE, Dutch sample (Belloni et al. 2016).** Recoding with CASCOT as the benchmark found miscoding rates of 28% (last job) and 30% (current job), even at the ISCO-88 **one-digit** level. The authors call this a lower bound, because vague answers were excluded. Errors concentrate in ISCO-88 major groups 1 and 3, and among highly educated respondents and men.
  - The working-paper version reports 33.7% and 40%. The figures above are from the published abstract.
  - Source: Belloni M., Brugiavini A., Meschi E., Tijdens K. "Measuring and Detecting Errors in Occupational Coding: an Analysis of SHARE Data." *Journal of Official Statistics* 32(4):917-945, 2016. doi:10.1515/jos-2016-0049. [opened, abstract] — [RePEc/IDEAS](https://ideas.repec.org/a/vrs/offsta/v32y2016i4p917-945n11.html)
- **German ISCO-88 double coding of 300 graduates' parental occupations.** The two coding groups matched about 50% of the time. [snippet] — [Springer, s11618-009-0068-0](https://link.springer.com/content/pdf/10.1007/s11618-009-0068-0.pdf). Author, title and journal were not verified.

### Inferences
- The 16 VietJobs classes are about as coarse as ISCO 1-digit (10 major groups) or SOC 2-digit (23 groups). At that level, human agreement in the literature runs about 70-85% (77% at 1-digit for AsiaLymph; kappa 0.84 at 2-digit for Schmitz & Forst). Belloni et al. find 28-30% one-digit error even with coding software.
- A majority-vote ceiling of about 0.81 macro-F1 is therefore in line with measured human consistency at a comparable granularity. It is plausibly a property of the task, not only of the scraped labels. Note one caveat: the literature measures accuracy or % agreement, not macro-F1.

### Gaps
- No study found that measures inter-coder agreement on **job-board categories**, as opposed to ISCO, SOC or national codes.
- The Kennedy 2000, Kromhout & Vermeulen 2001, Koeman 2013 and Ge 2021 figures were seen only as citations inside Wan et al. 2023. The original papers were not opened.
- No measured agreement for coding Vietnamese occupations (VSCO) was found.

## Q2. Do automatic coding systems recommend top-k suggestions or human-in-the-loop for ambiguous cases? What accuracy do they report?

### Takeaway
Yes, consistently. Production autocoders (SOCcer, NIOCCS, the IAB/German systems, CASCOT, AUTONOC) code only high-confidence cases automatically. They pass the rest to human coders, often as a ranked shortlist. The usual pattern is a confidence threshold plus a top-5 or top-10 list.

### Cited Findings
- **SOCcer (NCI).**
  - The official site says SOCcer is "not intended to replace expert coders." It is meant to prioritise the job descriptions that most need expert review.
  - SOCcer v1/v2 output the **top 10** SOC codes per job, each with a score. The score is described as an estimate of the probability that an expert would pick that code. The site recommends expert review when the 6-digit score is below 0.3.
  - The successor SOCcerNET agreed with an expert on 56% of jobs at 6 digits and 63% at 5 digits (US Renal study, 11,943 jobs). Agreement rises with the score.
  - Citation from the site: Russ D.E., Ho K-Y., Colt J.S., et al. "Computer-based coding of free-text job descriptions to efficiently and reliably incorporate occupational risk factors into large-scale epidemiologic studies." *Occup Environ Med* 73(6):417-424, 2016. [opened] — [soccer.nci.nih.gov](https://soccer.nci.nih.gov)
  - The Russ et al. 2016 abstract figures are [snippet] only, because PubMed returned a cookie wall: 44.5% agreement with experts at 6 digits, 76.3% at 2 digits, and exposure-estimate kappa 0.6-0.8. — [PubMed 27102331](https://pubmed.ncbi.nlm.nih.gov/27102331/)
- **NIOCCS (CDC/NIOSH), Version 2 as evaluated in 2016.**
  - At high confidence (90% cutoff) it auto-coded only 31-36% of records. At medium confidence (70% cutoff) it auto-coded 49-58%.
  - Agreement with the investigators' consensus codes was kappa 0.84 (2-digit) and 0.70 (4-digit) at high confidence, and 0.71 and 0.60 at medium confidence.
  - The rest is left for manual coding.
  - Source: Schmitz & Forst 2016, as above. [opened] — [PMC4771928](https://pmc.ncbi.nlm.nih.gov/articles/PMC4771928)
  - NIOCCS switched to machine learning in 2021. [snippet] — [About NIOCCS](https://csams.cdc.gov/nioccs/About.aspx)
- **Schierholz 2014, IAB FDZ-Methodenreport 10/2014, "Automating survey coding for occupation."**
  - A Bayesian categorical model coded 38% of answers automatically at a 3% error rate.
  - For 74% of answers, the correct code was among the **top-5 suggestions**. This supports a suggestion-based workflow for the remaining cases.
  - [opened] — [FDZ IAB](https://fdz.iab.de/publication/?id=4617551)
- **Bethmann, Schierholz, Wenzig, Zielonka (2014).** "Automatic coding of occupations: Using machine learning algorithms for occupation coding in several German panel surveys." Statistics Canada Symposium 2014. Coding in Germany is mostly dictionary-based, with manual revision of uncoded cases. The paper proposes machine learning trained on earlier manual codes.
  - [snippet]: the StatCan page returned 403. — [StatCan 11-522-X201300014291](https://www150.statcan.gc.ca/n1/en/catalogue/11-522-X201300014291); [IAB](https://iab.de/publication/?id=5763602)
- **Schierholz M., Schonlau M. "Machine Learning for Occupation Coding—A Comparison Study."** *Journal of Survey Statistics and Methodology* 9(5):1013-1034, published online 2020 (issue 2021). doi:10.1093/jssam/smaa023.
  - The paper compares occupation-coding algorithms on five German datasets. Summaries say seven algorithms were compared.
  - Statistical learning (for example regularised multinomial regression and tree boosting) beats simple baselines only with enough coded training data.
  - The search summary says that differences between algorithms are often small compared with the variation across datasets, which is attributed to how each dataset was originally coded. It also says that training on past codes can carry questionable past coding decisions forward.
  - [snippet]: abstract seen through mirrors only, not opened; per-algorithm accuracy not obtained. — [mirror record](https://ersearch2.cvtisr.sk/vufind/SummonRecord/FETCH-LOGICAL-c309t-6034c9075b9035df1735cda51e2e8ebbbffc40f47cdc0c57a1dad136f216ae5b3/Details); [JSSAM](https://dbpia.nl.go.kr/jssam/article/9/5/1013/5952839)
- **CASCOT and AUTONOC** offer a shortlist of candidate codes for manual selection. Wan et al. 2023 suggest that tools providing such a shortlist could make coding more efficient. Wan et al. also report that automated tools agreed with manual ISCO-88 coding on 17.7-26.0% of jobs at 4 digits. The 43.8-58.1% at 1 digit is [snippet], from the search summary of the same article.
  - [opened for the shortlist statement] — [PMC10243927](https://pmc.ncbi.nlm.nih.gov/articles/PMC10243927)
- **JobBERT (Decorte J-J., Van Hautte J., Demeester T., Develder C.).** "JobBERT: Understanding Job Titles through Skills." FEAST workshop at ECML-PKDD 2021, arXiv:2109.09605.
  - It normalises job titles by learning title representations from the skills found in vacancies, and it evaluates by nearest-neighbour ranking in embedding space. In other words, it is framed as ranking (top-k), not hard single-label classification.
  - [snippet]: arXiv page listed, abstract not opened. — [arXiv 2109.09605](https://arxiv.org/abs/2109.09605)

### Inferences
- The occupation-coding literature treats a ranked top-k output plus a confidence threshold as the standard answer to ambiguous codes. Reporting top-2 or top-3 accuracy, and selective accuracy at a coverage level, for the VietJobs classifier would follow established practice: SOCcer uses top-10 with a 0.3 threshold, Schierholz 2014 reports top-5 at 74%, and NIOCCS uses 90% / 70% cutoffs.
- The warning in Schierholz & Schonlau, that a model trained on past codes inherits past coding inconsistency, applies directly to reposted VietJobs ads with conflicting labels.

### Gaps
- The full text of Schierholz & Schonlau (JSSAM) was not accessible, so no accuracy numbers were extracted.
- SkillSpan (Zhang et al. 2022) and ESCOXLM-R (Zhang et al. 2023) were not reached within the tool budget. Their bibliographic details are unverified here.
- The Russ et al. 2016 abstract numbers were not confirmed on PubMed.

## Q3. Are job-board categories known to be noisy or multi-label? Is there Vietnamese work?

### Takeaway
The VietJobs paper itself (LREC 2026) says its platform labels overlapped and were inconsistently assigned. The 24 raw platform labels were merged into the 16 domains without any reported validation. Earlier Vietnamese work treated job-title prediction as multi-label. Industry sources describe employer-specific categories and multi-SOC postings, but these were seen only in search summaries.

### Cited Findings
- **Pham Dinh H., Nguyen Huy H., El-Haj M. "VietJobs: A Vietnamese Job Advertisement Dataset."** LREC 2026; arXiv:2603.05262, submitted 5 March 2026. [opened, HTML full text] — [arXiv](https://arxiv.org/html/2603.05262); [ACL Anthology 2026.lrec-1.501](https://aclanthology.org/2026.lrec-1.501/)
  - The data came from a single platform, TopCV.vn, in July 2025: 48,092 ads.
  - The **24 raw platform labels** "exhibited semantic overlap or inconsistent assignment". One example: Financial Analyst and Accountant were in separate categories. The authors normalised them by hand into **16 domains**. No mapping rules or inter-annotator agreement are reported.
  - The Limitations section mentions "duplicated or templated content". No de-duplication is described, and reposted ads are not discussed.
  - Category sizes:
    - Business/Sales/Customer Service: 8,276
    - Manufacturing/Manual Labour/Mechanics: 6,407
    - Marketing/Communications/Advertising/Content: 5,950
    - Finance/Accounting/Banking/Insurance: 5,530
    - Tourism/Hospitality/Services: 4,243
    - Design/Arts/Entertainment/Media: 3,465
    - HR/Admin/Legal/Consulting: 3,276
    - Construction/Architecture/Real Estate: 2,811
    - IT & Digital Engineering: 1,906
    - Logistics/Transportation/Supply Chain: 1,813
    - Electrical/Electronics/Telecoms: 1,236
    - Education/Training/Research: 1,165
    - Healthcare/Pharma/Biotech: 963
    - Languages & Translation: 384
    - Agriculture/Energy/Environment: 322
    - Other Occupations: 345
  - LLM category classification results (accuracy / macro-F1):
    - Best few-shot: Qwen2.5-7B-Instruct, 0.47 / 0.42.
    - Best zero-shot: Qwen2.5-7B, 0.31 / 0.32.
    - Fine-tuned models plateau at about 0.30-0.34 accuracy.
- **Tran H.T., Vo H.H.P., Luu S.T. "Predicting Job Titles from Job Descriptions with Multi-label Text Classification."** NICS 2021 (NAFOSTED Conference on Information and Computer Science); arXiv:2112.11052.
  - Vietnamese job descriptions are framed as **multi-label**, because one description can correspond to several job titles.
  - The best model was BERT with a multilingual pre-trained model: F1 62.20% on dev and 47.44% on test.
  - The data source and label count were not stated on the abstract page.
  - [opened, abstract] — [arXiv 2112.11052](https://export.arxiv.org/abs/2112.11052)
- **Vietnamese skill detection.** "A practical method for occupational skills detection in Vietnamese job listings" uses 370,770 Vietnamese job listings. Skills are the target, not occupations. [snippet] — [arXiv 2210.14607](https://arxiv.org/pdf/2210.14607)
- **Industry and other sources on noisy or multi-label job categories.** All of these are [snippet] and unverified:
  - Joveo: a job can fall into more than one O*NET-SOC code, and each employer categorises jobs its own way. — [joveo.com](https://joveo.com/?p=2516)
  - ZipRecruiter: classifying job titles with noisy labels using REINFORCE. — [ZipRecruiter blog](https://www.ziprecruiter.com/blog/classifying-job-titles-at-ziprecruiter)
  - A Findings of ACL 2025 paper treats occupation labels in multilingual postings as silver-standard and refines them with model predictions and LLM consistency checks. — [ACL Anthology preview](https://preview.aclanthology.org/anlp-naacl/2025.findings-acl.1124.pdf)
  - Multilingual hierarchical classification of job ads for vacancy statistics. — [arXiv 2411.03779](https://arxiv.org/html/2411.03779v2)
  - Cedefop: classification of online job advertisements. — [Cedefop session 4.3](https://www.cedefop.europa.eu/files/session4.3_-_oja_classification.pdf)

### Inferences
- The VietJobs paper says the source labels were assigned by the platform. The caller's premise is that labels are employer-chosen. On TopCV the employer most likely picks the category when posting, but the paper does not state this. Write "platform/poster-assigned" unless a primary TopCV source confirms who chooses.
- The confused pairs observed are tourism-sales, marketing-design, design-construction and manufacturing-sales. These sit on the merged super-categories, which bundle heterogeneous raw labels (for example "Tourism, Hospitality & Services" and "Business, Sales & Customer Service"). This is consistent with the paper's own admission of semantic overlap in the raw labels. It is an inference and was not measured in the paper.
- The VietJobs LLM baselines (macro-F1 at most 0.42) are far below a 0.81 noise ceiling. The ceiling is therefore not what limits those baselines.

### Gaps
- No primary source was found that measures how often job-board ads carry inconsistent categories for identical text, i.e. reposting with label conflicts. This appears to be undocumented. The VietJobs repost-conflict measurement may be novel.
- No VLSP or PACLIC paper on Vietnamese occupation classification was found in the searches performed. Absence is not confirmed, because the search was limited.
- I did not find out who chooses categories on TopCV, employer or platform.
