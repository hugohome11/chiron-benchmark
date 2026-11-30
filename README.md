# Supervised readouts against Chiron on its own test splits

Code and aggregate results for the research note *How much does fine-tuning add? Supervised readouts against Chiron* by Dr. Milos Kankaras, Center for Psychology (preprint link to be added). The note benchmarks cheap readers against Chiron (Ye et al., 2026). The readers are general-purpose text embeddings with a ridge readout, and a frontier model's ratings, used directly and through the same readout. The benchmark uses the three datasets of the public Chiron data release that carry fixed train and test splits:

- Essays Big Five (Pennebaker & King, 1999), as distributed with Majumder et al. (2017);
- COVID-19 Real World Worry, RW3D (Kleinberg et al., 2020; van der Vegt & Kleinberg, 2023);
- empathic reactions (Buechel et al., 2018).

This repository contains code and aggregate results only. It contains no texts, labels, Chiron files, derived split rows, cached embeddings or model outputs. Chiron itself was not run; its figures are taken from its paper (Table 7, p. 42; Table 12, p. 48).

## Obtaining the data

1. Download the Chiron data release, which carries the fixed splits used here:
   `hf download chiron-group/chiron-data --repo-type dataset --local-dir chiron-data`
2. Each dataset keeps its own terms:
   - the essays file is distributed in https://github.com/SenticNet/personality-detection;
   - RW3D is under GPL-3.0, https://github.com/ben-aaron188/covid19worry;
   - the empathic reactions data are under CC BY 4.0, https://github.com/wwbp/empathic_reactions.

   Cite the original authors.

## Running

Python 3.12 or later; `pip install -r requirements.txt`. Working files go to the folder named in the environment variable `BENCH_WORK` (default `./work`, ignored by git). Run from the `code` folder.

| Step | Command | Note |
|---|---|---|
| Prepare | `python prep.py PATH/TO/chiron-data` | texts, 40-word chunks, targets, Chiron's splits |
| Embed | `python embed.py` | multilingual-e5-large on CPU |
| | `python embed_openai.py` | text-embedding-3-large; needs `OPENAI_API_KEY`; about USD 0.31 |
| Readouts | `python fit.py e5l`, `fit.py oai3l`, `fit.py tfidf` | ridge per construct, penalty tuned inside the training split |
| Frontier model | `python frontier.py submit` | gpt-6.2-sol through the Batch API; about USD 17 |
| | `python frontier.py fit` | direct, recalibrated direct and hybrid readouts |
| Comparisons | `python paired_bootstrap.py` | paired intervals between readers; Zou (2007) intervals against Chiron's published r |
| Split-text reliability | `python split_frontier.py sample` | fixed sample of 723 test texts (already in `results/split_sample.json`) |
| | `python split_agents.py prepare`, then `check`, then `analyse` | the route used for the reported figures: gpt-6.2-sol agents in Codex rate the half texts from packet files |
| | `python split_frontier.py estimate`, `submit`, `analyse` | the same design through the Batch API, about USD 3.20 (not used for the reported figures) |
| Appendix check | `python claude_split_packets.py`, then `claude_split_analyse.py` | Claude Opus 5.5 agents rate the same half texts |

Seed 20261128 throughout. Frontier-model outputs are not exactly reproducible between runs. The reported split-text figures come from agent ratings, with several texts per context. They therefore describe that rating procedure, not only the model.

## Results

`results/` holds the aggregate tables reported in the note:

- `<reader>_metrics.json/.csv`: held-out r, MAE, calibration, Essays accuracy and cross-validated r;
- `paired_bootstrap.*`: differences between readers;
- `unpaired_vs_chiron.json`: comparisons with Chiron's published figures;
- `split_sample.json` and `split_reliability.*`: split-text reliability on the common sample (Table 6);
- `claudesplit_reliability.*`: Appendix check (Table 7);
- `inventory.json`, `sol_batch_usage.json` and `sol_agents_split_usage.json`: data inventory and frontier-run usage.

## Licence

Code: MIT (see `LICENSE`). Results tables: CC BY 4.0 (see `LICENSE-results`).

## References

Buechel, S., Buffone, A., Slaff, B., Ungar, L., & Sedoc, J. (2018). Modeling empathy and distress in reaction to news stories. In *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing* (pp. 4758-4765). Association for Computational Linguistics. https://doi.org/10.18653/v1/D18-1507

Kleinberg, B., van der Vegt, I., & Mozes, M. (2020). Measuring emotions in the COVID-19 Real World Worry Dataset. In *Proceedings of the 1st Workshop on NLP for COVID-19 at ACL 2020*. Association for Computational Linguistics. https://aclanthology.org/2020.nlpcovid19-acl.11/

Majumder, N., Poria, S., Gelbukh, A., & Cambria, E. (2017). Deep learning-based document modeling for personality detection from text. *IEEE Intelligent Systems, 32*(2), 74-79. https://doi.org/10.1109/MIS.2017.23

Pennebaker, J. W., & King, L. A. (1999). Linguistic styles: Language use as an individual difference. *Journal of Personality and Social Psychology, 77*(6), 1296-1312. https://doi.org/10.1037/0022-3514.77.6.1296

van der Vegt, I., & Kleinberg, B. (2023). A multi-modal panel dataset to understand the psychological impact of the pandemic. *Scientific Data, 10*(1), Article 537. https://doi.org/10.1038/s41597-023-02438-y

Ye, H., Huo, T., Li, H., Zhang, X., & Song, G. (2026). *A foundation model to measure and predict human behaviour* (arXiv:2611.24830v1). arXiv. https://arxiv.org/abs/2611.24830v1

Zou, G. Y. (2007). Toward using confidence intervals to compare correlations. *Psychological Methods, 12*(4), 399-413. https://doi.org/10.1037/1082-989X.12.4.399
