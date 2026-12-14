# Hate speech, offensive language or neither?

This repository contains the TF-IDF logistic regression and fine-tuned BERT experiments and the shared evaluation protocol for a three-method comparison. The rule-based implementation is pending. **Content warning**: data, features and error examples contain offensive language and slurs.

## Reproduce from the repository root

Use 64-bit Python 3.12. The reference run used Python 3.12.16 on Linux, CPU only. The dataset and lexicon are bundled, so only package installation requires internet. No account, notebook, GPU or API key is needed. BERT additionally downloads the pretrained `bert-base-uncased` weights (about 440 MB) from Hugging Face on its first run; see [Fine-tuned BERT](#fine-tuned-bert).

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_lr.py
.\.venv\Scripts\python.exe train_rules.py
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe compare.py
```

macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_lr.py
python train_rules.py
python -m unittest -v
python compare.py
```

Training regenerates results/lr and creates data/local/lr.joblib. Only load your own locally trained model. The tests check cleaning, split isolation, vote counts, ID alignment and prediction replay. For a quick evaluation of the included predictions without training, run `python shared.py` followed by `python compare.py` in the environment. A missing rules message is expected until its predictions arrive.

### Fine-tuned BERT

BERT needs two extra, non-standard dependencies: PyTorch 2.9.1 and Hugging Face Transformers 4.57.3. Install them into the same environment with requirements-bert.txt, which also includes requirements.txt:

```bash
python -m pip install -r requirements-bert.txt
python train_bert.py --smoke   # optional: 2-minute pipeline check on 512 tweets, writes only to data/local
python train_bert.py           # full run: writes results/bert and data/local/bert
python compare.py
```

The script uses an NVIDIA GPU if available, otherwise Apple Silicon (MPS), otherwise the CPU. The reference run took about 35 minutes on an Apple M1 Pro (16 GB) for the whole search, and about 6 minutes per epoch. A recent NVIDIA GPU should be faster. CPU-only training works but takes several hours. Training creates data/local/bert (the selected checkpoint, about 440 MB, kept out of Git). `python -m unittest -v` then also replays the BERT test predictions from that checkpoint; the test is skipped if no checkpoint exists. GPU kernels are not bit-for-bit reproducible across hardware, so a rerun can differ from the reference numbers in a few predictions and in the third decimal place of the scores.

On macOS, keep the virtual environment outside folders synced by iCloud Drive (for example Desktop or Documents when Desktop & Documents sync is on). Otherwise iCloud may offload library files and make imports extremely slow.

## Data and experimental protocol

* Davidson, Warmsley, Macy & Weber (2017), [Automated Hate Speech Detection and the Problem of Offensive Language](https://ojs.aaai.org/index.php/ICWSM/article/view/14955). [Proposal dataset](https://huggingface.co/datasets/tdavidson/hate_speech_offensive) and [authors' original CSV used here](https://github.com/t-davidson/hate-speech-and-offensive-language/blob/master/data/labeled_data.csv). See data/Davidson-LICENSE.txt. The compressed CSV contains all 24,783 rows with source IDs, votes, gold labels and cleaned text. We decode HTML entities, replace HTTP(S) and www links with URLTOKEN and @handles with USERTOKEN, and collapse whitespace. Other personal details could remain. Avoid posting raw examples publicly.
* Bassignana, Basile & Patti (2018), [HurtLex](https://github.com/valeriobasile/hurtlex), English 1.2, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The TSV is gzip-compressed without content changes. Retain attribution and applicable noncommercial/share-alike terms. The project-specific identity list is in data/identity_terms.txt. Source URLs, checksums and raw preprocessing are in shared.py. If a bundle is absent the script uses the corresponding original source.
* Keep data/splits.csv fixed. StratifiedGroupKFold with ten folds and seed 42 groups lowercased, cleaned duplicates. Fold 0 is test, fold 1 dev, the remaining eight train. Train/dev/test sizes are 19,827/2,478/2,478. Gold labels are 0 hate speech, 1 offensive language and 2 neither. Use only text as input. Votes, IDs and agreement are for bookkeeping or evaluation.
* The logistic model combines separately L2-normalized word 1–2 grams and within-word character 3–5 grams, with sublinear term frequencies, minimum document frequency 2 and train-only IDF. All word lengths are retained. Multinomial logistic regression uses inverse-frequency balanced class weights, L2 regularization and L-BFGS. Select C from 0.1, 1, 3, 10 by dev macro F1, breaking ties toward smaller C. Retain the selected training-only fit. Never tune on test.
* The BERT model fine-tunes [bert-base-uncased](https://huggingface.co/bert-base-uncased) (Devlin et al., 2019) with a 3-way classification head on the cleaned text, truncated to 64 word pieces. It uses batch size 32, AdamW with weight decay 0.01, linear warmup over the first 10% of steps then linear decay, gradient clipping at 1.0 and the same inverse-frequency class weights as the logistic model, applied to the cross-entropy loss. Learning rates 2e-5 and 3e-5 are each trained for 3 epochs from the same seed. The (learning rate, epoch) pair with the best dev macro F1 is kept, with ties going to the smaller learning rate and the earlier epoch. MASKTOKEN, URLTOKEN and USERTOKEN are passed as ordinary text. Its run.json records training time for the selected configuration (excluding dev scoring), total search time and three warm test passes including tokenization.
* Evaluation reports per-class and macro precision, recall and F1 with zero for undefined scores. Unanimous means all votes agree. The other group includes every split vote. Compare group sizes and class composition before attributing differences to uncertainty.
* For the sensitivity experiment, replace case-insensitive whole terms from conservative HurtLex entries or the identity list with MASKTOKEN, longest first. Score the same trained model twice. Report prediction changes over all tweets and over matched tweets. Terms can be neutral, and masking can change meaning. Flip rates alone cannot establish contextual understanding or bias.
* run.json records one-thread BLAS settings, selected training time (feature fitting plus one classifier fit), total search time and three warm batch timings including vectorization but excluding data preparation and masking. Median batch time divided by test size measures amortized cost. Use the same hardware for direct speed comparisons or disclose differences.

## Reference runs

Logistic regression: C = 3, dev macro F1 = 0.7480. Test accuracy = 0.8886 and macro F1 = 0.7344. Of 143 hate examples, 71 were classified as offensive and 12 as neither. Review results/lr/confusion.png (rows are gold), masking.png, metrics.json, tuning.csv, predictions.csv and confusion.csv. top_features.csv ranks positive coefficients. examples.json shows the first error for each observed confusion pair and the strongest signed contributions to the predicted-minus-gold logit gap. Only the top eight terms are displayed. Match IDs to data/local/test.csv for private inspection. Timing varies by machine.

BERT: learning rate 3e-5, epoch 3, dev macro F1 = 0.7545. Test accuracy = 0.8878 and macro F1 = 0.7573 (hate F1 0.459 vs. 0.392 for logistic regression). Of 143 hate examples, 85 were classified correctly, 49 as offensive and 9 as neither, while 127 offensive tweets were predicted as hate. Masking changed 50.8% of all predictions and 62.5% of matched ones, compared with 33.2% and 40.9% for logistic regression. Trained on an Apple M1 Pro (MPS): 17 minutes for the selected configuration, 35 minutes for the whole search, and 3.5 ms per tweet at inference. Outputs in results/bert match the logistic ones, except that examples.json lists class probabilities for one error per confusion pair instead of feature contributions. results/comparison.csv puts the models side by side.

## Adding the two other models

1. Run `python shared.py` to create data/local/{train,dev,test}.csv. Use text for training and development. Freeze rules and hyperparameters before test evaluation. Keep the same splits, identity list and mask procedure. If another split was already agreed on, reconcile it before comparing any scores.
2. Save test predictions in results/rules/predictions.csv or results/bert/predictions.csv. Include id, pred and pred_masked as integers, one row per test ID. The optional label column is checked. Predict deterministically on text and masked_text with identical settings. For BERT use evaluation mode. For rules, treat MASKTOKEN as neutral.
3. Run `python compare.py` to rebuild each available evaluation and results/comparison.csv. The evaluator aligns by ID and rejects missing, duplicate or invalid predictions. Investigate any flips_without_match. Record method-specific costs, hardware, dependencies and commands with each implementation. Commit source and results in separate branches. Keep raw inputs, virtual environments and checkpoints out of Git.
