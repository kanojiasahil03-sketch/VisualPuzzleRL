# VisualPuzzleRL — Project Rules

1. **PPO remains the main sequential decision-maker.** Compatibility models provide evidence; they do not replace PPO in the final system.

2. **true_edges are never policy input.** They are allowed only for supervised labels, reward, and evaluation.

3. **The solved reference image is not used during final inference.**

4. **Original source-image coordinates are not used during final inference.** This includes bbox positions, centroids, and hidden relative placement.

5. **Any bbox-based result must be labelled a privileged spatial baseline.**

6. **Piece IDs are bookkeeping only.** They must not encode placement information.

7. **Visual models may use only visible evidence:** RGB/RGBA pixels, masks, boundary masks derived from visible pieces, and global context from the available piece set.

8. **Train, validation, and test must be split by source image.** Different cuts from one source image must not cross splits.

9. **Validation should be split by whole puzzle or source image, not random pairs from the same puzzle.**

10. **Every experiment must record:** dataset, source split, model path, seed, epochs/steps, reward configuration, evaluation script, and metrics.

11. **Do not directly compare results from different rewards, datasets, or model configurations without clear labels.**

12. **Negative results must be preserved.** They are valid scientific findings.

13. **Change one major component at a time.** Keep reward, dataset, and PPO settings fixed during representation ablations.

14. **Evaluate a new compatibility model standalone before PPO integration.** Use AUC, Precision@T, Recall@T, per-puzzle AUC, and separation.

15. **Missing piece files or masks must not be silently replaced in final experiments.** Fail clearly or skip with a logged reason.

16. **Action masking must remain active.**

17. **Candidate ranking and PPO action selection are different and must be reported separately.**

18. **Greedy is a baseline, not the research goal.**

19. **Claims must match evidence.** Do not claim full semantic understanding, arbitrary real-world solving, or global optimality without proof.

20. **Do not run `git add -A` at repository root while unrelated data, logs, and generated files are present.** Stage only intended files.

21. **Generated datasets, checkpoints, and logs should be ignored where practical.**

22. **Documentation is the source of truth.** Update architecture, phases, memory, and experiments whenever a major decision changes.

23. **Do not add GNNs, attention, ViTs, or end-to-end visual-RL training before the core boundary-aware model and final evaluation are complete.**

24. **The final non-privileged method should combine local visual evidence, global puzzle context, graph state, and PPO without original-layout leakage.**
