# Zone inference from allow rules

**Can the security zone of a network object be inferred from firewall policy alone?**

A firewall policy is a list of allow rules: *this source may connect to that destination*. Organisations also sort
their network into security zones (users, DMZ, application, database and so on), but the zone inventory is usually
incomplete. This project takes a policy in which 30% of the objects carry a zone tag and predicts the zone of the
other 70%, using nothing but who is allowed to talk to whom.

## The answer

Yes, for 97% of the objects. The zone barely shows in who an object connects to. It shows in who the object is
*listed next to* in rules.

| | accuracy | macro-F1 |
|---|---|---|
| Always predict the largest zone | 35.0% | 0.06 |
| Vote of labeled direct neighbours | 19.8% | 0.07 |
| Vote of all labeled context | 91.9% | 0.55 |
| **Logistic regression on rule co-membership, 5-fold cross-validation** | **95.4%** | **0.86** |
| Same model, 7,000 unlabeled objects against ground truth | 97.0% | 0.96 |

![Held-out accuracy and macro-F1 of the model and the baselines](figures/baselines.png)

## How the work went

```mermaid
flowchart LR
    A[rules.csv<br>tags.csv] --> B[1. Explore]
    B --> C[2. Features]
    C --> D[3. Model and baselines]
    D --> E[4. Cross-validate]
    E --> F[5. Predict 7,000]
    F --> G[6. Check against<br>ground truth]
```

Each step answered a question, and the answer decided the next step.

| step | question | what the data said | decision |
|---|---|---|---|
| 1 | Is there a shortcut that would not survive a real network? | Object ids are allocated zone by zone and give the zone away | Never use the id |
| 1 | Are the labels a fair sample? | No. Three zones have 9 to 13 labels each, and labeled objects are less connected than unlabeled ones | Score by macro-F1, and treat any cross-validated score as a score for a different population |
| 1 | Do direct connections tell the zone? | Barely. Connections mostly cross zones, so a neighbour's zone is a poor guess | Do not copy zones along connections |
| 1 | Can a rule's zone be copied onto its members? | No. A typical rule side is three quarters one zone, and pure rules contradict each other | Use rule-mates as evidence, not as labels |
| 2 | How should an object be described? | By the zones of the labeled objects around it, sources and destinations apart | 12 numbers for each kind of neighbour (connects to, connected from, fellow sources, fellow destinations), with the object's own label always left out |
| 3 | Is a model needed, or is counting enough? | A vote gets 92% accuracy but macro-F1 0.55: it is never right on the three rare zones | Logistic regression with balanced class weights |
| 3 | Do direct connections add anything to rule co-membership? | No. The two feature sets tie | Ship the simpler one: fellow sources and fellow destinations only, 24 features |
| 4 | Can a held-out label leak into the features? | Yes, unless handled: features are built from labels, and an object sits in the same rules as itself | Rebuild the features inside every fold from training labels only, and subtract each object's own contribution |
| 5 | Which predictions deserve a human look? | At score ≥ 0.9, 89% of held-out objects are kept at 98.6% accuracy, but rare-zone objects are held back twice as often | Report the trade-off; no threshold is hidden inside the model |
| 6 | Did the cross-validated score hold on the unlabeled objects? | Yes, and it was pessimistic: 97.0% against 95.4% | See below |

Two of the findings from step 1, as the notebook shows them.

**The leak.** Among labeled objects every zone owns one block of ids. A model given the id would score perfectly here
and learn nothing about networks, so the id is never a feature.

![Zone against numeric object id: each zone occupies one block](figures/id_leak.png)

**The labeling bias.** The labels (orange) are dominated by two zones. The unlabeled objects (blue, estimated from the id blocks, as a diagnostic only)
are spread far more evenly, and the three rarest zones are almost absent from the labels.

![Zone mix of labeled and unlabeled objects](figures/label_bias.png)

Step 1 is `01_eda.ipynb`. Steps 2 to 6 are `02_model.ipynb`. Both notebooks open with a summary table and state one
finding per section, and every number in the text is printed by the code above it.

## The check a real project cannot run

Labels in a real network are never a random sample, so nobody knows whether a score measured on the labeled objects
holds for the rest. The data here is generated, so the truth is known. It was opened once, after the predictions
were written.

![Recall and precision per zone, cross-validation against ground truth](figures/cv_vs_ground_truth.png)

The score held. Cross-validation was pessimistic about the three rare zones: it measured them on 9 to 13 examples,
while they make up 17% of the unlabeled objects.

## Data

Real firewall policies are confidential, so the project runs on a generated one. `generate_data.py` builds a tiered network of 10,000 objects in 9 zones and 500 rules, and plants three complications
that real policy exports have:

1. **Rules mix zones.** Each rule side has a primary zone plus members from one to three others.
2. **Labels are not missing at random.** Large zones and quiet objects are labeled far more often. The three smallest
   zones are 1% of the labels and 17% of the unlabeled objects.
3. **Object ids leak the zone.** Ids are allocated zone by zone.

The EDA is written as if the export were real: it has to find these complications, and it never reads the truth.

| file | content |
|---|---|
| `rules.csv` | `rule_id, src_obj_id, dst_obj_id`: one allowed connection per row, 96k rows |
| `tags.csv` | `obj_id, tag`: the 3,000 known zones |
| `truth.csv` | the zone of all 10,000 objects, opened once, at the end of the model notebook |

## How to use it

**Reproduce everything.** Python 3.10 or newer.

```bash
git clone https://github.com/orlevit/firewall-zone-inference.git && cd firewall-zone-inference
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_data.py                                      # rules.csv, tags.csv, truth.csv (seeded, about 2 seconds)
jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb 02_model.ipynb
```

The data files and executed notebooks are committed, so the notebooks can also be read on GitHub without running
anything. Re-running reproduces the same data and the same scores.

**Just read it.** Start with `01_eda.ipynb`, then `02_model.ipynb`. Each opens with a summary table.

**Change the network.** Edit `ZONES` (sizes, number of labels) or `FLOWS` (which zone talks to which) at the top of
`generate_data.py`, regenerate, and re-run the notebooks. The numbers quoted in the notebook text describe the
committed data and will no longer match.

**Try a real policy.** Provide `rules.csv` (`rule_id, src_obj_id, dst_obj_id`) and `tags.csv` (`obj_id, tag`) in the
same folder. Three things need adjusting: the `SHORT` dictionary of zone display names at the top of each notebook,
the id-leak sections of the EDA (1.3 and 2.1), which assume ids of the form `obj_00042`, and section 4.2 of the model
notebook, which needs a ground truth that a real policy does not have.

| file | what it is |
|---|---|
| `generate_data.py` | Synthetic policy generator |
| `01_eda.ipynb` | Explores the policy: what the labels cover, where the zone signal lives, what must not be used |
| `02_model.ipynb` | Features, model, baselines, cross-validation, error analysis, ground-truth check |
| `rules.csv`, `tags.csv`, `truth.csv` | The generated data |
| `predictions.csv` | Predicted zone for each of the 7,000 unlabeled objects |
| `metrics.csv` | Every score quoted above |
| `figures/` | The charts shown on this page, exported from the notebooks |

## Limits and next steps

- The policy is generated. The results show how the method behaves, not how it performs on a given real network,
  which will have nested groups, any-to-any rules, stale rules and many services.
- The predicted probabilities are not calibrated.
- The model can only assign zones it has seen labeled.
- Next: run the same notebooks on a real policy export, calibrate the scores, and compare against label propagation
  and a small graph neural network on the same folds.
