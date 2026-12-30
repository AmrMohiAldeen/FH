# 07 — Draft email to the professor

Replace everything in square brackets before sending. Attach/link the curated archive and GitHub repository as appropriate. Do not claim the raw multi-GB data is inside the zip; give the Drive link(s) as described in `06_DRIVE_UPLOAD_AND_PACKAGE.md`.

---

**To:** [Professor's Email Address]  
**Subject:** FH research handover and apology

Dear Professor [Professor's Name],

I am writing to let you know that I am not able to continue the FH compression work, and to hand over everything I have completed in the best state I can leave it.

I recently started a company, and it has turned out to require all of my time and attention. I had hoped to keep the research moving alongside it, and I tried to do so over the break, but I was not able to give the project the time and focus it needed. I am genuinely sorry about this. I know that you gave me an opportunity and trusted me to carry this work through, and I understand that stepping away now is a disappointment. I take full responsibility for not being able to finish it, and I regret the position this leaves you in.

Rather than leave the work scattered or unexplained, I have prepared a complete handover:

- **Handover guide (start here):** [Google Drive link to `FH_Research_Handover_2026-12-30.zip` / folder]
- **GitHub repository:** https://github.com/AmrMohiAldeen/FH
- **Raw outputs:** [Google Drive link(s) for the large raw folders, if uploaded separately — otherwise state that they remain on the original workstation and are available on request]

The handover documents explain the research question, every experiment that was run, the methods and limitations, the main results, how to reproduce them, and where every artifact lives. In short:

- The study compares lossless BDI and FPC block compression on CIFAR-10 weights and activations for nine models.
- Completed work includes the legacy estimator study, validated physical-stream measurements, all-model weight-width sweeps (216 configurations), full-test accuracy for 99 model/policy combinations (independently verified), a ConvNeXt checkpoint audit, tail analysis, and a BDI-vs-FPC comparison.
- The main result is strongly model-dependent: FPC gives large savings on the sparse INT8 GoogLeNet and InceptionV3 weights (about 59% and 71% at the best measured width), while several other checkpoints show little saving or slight expansion. The evidence also shows that quantization policy, format overhead, block width, and checkpoint quality matter more than a single pooled average suggests.
- Important limitations are documented explicitly: five of the nine supplied checkpoints have near-chance FP32 accuracy (including ConvNeXtV2 Nano, which appears initialization-like), accuracy was simulated in floating point rather than run on native integer kernels, and complete activation width sweeps were not finished.

A new student should be able to pick this up from the handover folder without reconstructing my work. I have tried to make clear which results are solid, which are legacy estimates, and which questions remain open.

I am sorry again for the way this has ended and for any difficulty it causes you or the group. If it would be useful, I am willing to answer brief questions to help clarify the handover, but I do not want to overstate what I can commit to going forward.

Respectfully,

**Amr Mohi Aldeen**  
amrmohi117@gmail.com
