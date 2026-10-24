# DF26 Dataset License and Terms of Use

Version 1.0

## 1. Dataset

DF26 is a controlled-access research benchmark for evaluating AI-generated video and deepfake detection systems in single-person public-speaking scenarios.

Access is requested through the gated Hugging Face dataset repository. By downloading, accessing, copying, using, or redistributing any permitted part of DF26, you agree to these Terms.

A subset of the synthetic videos was produced with commercial closed-source generators under evaluation-only terms. That content, and any derivative of it, is subject to these Terms and to the restrictions in Section 7.

## 2. Permitted users

Applicants must provide:

- name and affiliation
- institutional email address
- research purpose / intended use
- agreement to these Terms

Requests submitted through the Hugging Face access form are approved automatically so that legitimate researchers can obtain the data without a review queue. Access remains tied to a named, accountable Hugging Face account. Incomplete, inaccurate, or clearly false entries may be revoked on review. The maintainers may deny or revoke access at any time.

## 3. Permitted uses

DF26 may be used only for non-commercial research, benchmarking, reproducibility studies, and academic evaluation.

The default permitted use is held-out evaluation of pretrained or externally trained detectors.

## 4. Training and fine-tuning restrictions

Training, fine-tuning, distillation, representation learning, hyperparameter selection, threshold tuning, model selection, or any other model-update procedure using DF26 is prohibited except as expressly allowed below.

**Generative models.** Use of DF26, or any content derived from it, to train, fine-tune, distill, prompt-optimize, or otherwise develop a generative model is strictly prohibited.

**Detectors, open-source-generator subset.** Training or fine-tuning a *detection* model is permitted only on the open-source-generator subset, and only under the predefined leave-one-generator-out (LOGOS) protocol described in the dataset card.

**Detectors, closed-source-generator subset.** The closed-source-generator subset is strictly evaluation-only. It may not be used for:

- training
- fine-tuning
- distillation
- representation learning
- prompt optimization
- detector calibration
- threshold tuning
- data augmentation
- synthetic data generation
- model selection
- any other procedure that updates or adapts a model, detector, feature extractor, classifier, or any other model or algorithm

The generator inventory in `metadata/generators.csv` is the authoritative list of open versus closed generators in this release.

## 5. Redistribution restrictions

DF26 is distributed as a controlled-access benchmark. Users may not redistribute, sublicense, sell, publish, mirror, upload, or otherwise transfer the dataset, in whole or in part, to any third party.

Users may share only:

- benchmark results
- aggregate statistics
- code that does not contain DF26 data
- model outputs or examples that do not enable reconstruction or redistribution of the dataset
- small illustrative excerpts only when expressly permitted by the maintainers and consistent with all source-data licenses

Sharing a Hugging Face access grant, a copy of the files, or a derived corpus with anyone who has not agreed to these Terms is redistribution.

## 6. Source-specific rights and restrictions

DF26 contains or references materials derived from multiple source datasets. Use of each sample remains subject to the license and redistribution restrictions of its original source.

- OpenVid-derived samples are subject to the OpenVid license terms, including CC BY 4.0 where applicable.
- MAVOS-DD-derived samples are subject to the MAVOS-DD license terms, including CC BY-NC-SA 4.0 where applicable.
- TalkingCelebs-derived samples may involve public figures and may be subject to non-commercial, attribution, publicity, privacy, or redistribution restrictions.

Users are responsible for complying with all applicable source-dataset licenses, platform terms, copyright restrictions, publicity rights, privacy rights, and other legal obligations.

## 7. Commercial closed-source content

Synthetic videos produced with commercial closed-source generators are licensed for evaluation of detection methods only. They may not be used as training data for generative systems and may not be redistributed. They remain subject to the evaluation-only terms under which they were obtained.

## 8. Security and access control

Users must store DF26 securely and limit access to approved members of their research group who have agreed to these Terms.

Users must promptly notify the dataset maintainers of any unauthorized access, loss, leak, or redistribution of DF26.

Access must be deleted upon request by the dataset maintainers or when the approved research purpose ends.

## 9. Dataset changes and withdrawal

The dataset maintainers may update, correct, restrict, or withdraw any part of DF26 at any time, including in response to source-license changes, rights-holder requests, privacy concerns, safety concerns, or discovered errors.

Users must make reasonable efforts to comply with takedown or deletion requests communicated by the maintainers.

## 10. Contact

For dataset access, permissions, takedown requests, or questions about these Terms, contact the dataset maintainers through the Community tab of the Hugging Face repository:

https://huggingface.co/datasets/DF26/DF26
