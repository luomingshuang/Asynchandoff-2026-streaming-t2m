# AsyncHandoff project page

A self-contained static academic project page with paper figures, qualitative motion videos, scoped results, checkpoint links and supplementary material.

## Preview

From the repository root:

```bash
python -m http.server 8000 --directory project
```

Open http://localhost:8000. All videos and figures are local assets. No build step, external JavaScript or tracking service is needed.

## Hosting

The repository remains private. At the time of preparation its GitHub Pages settings required an account upgrade or public repository visibility. This source is ready for static hosting; no visibility change is made automatically. When Pages is available, the provided `.github/workflows/pages.yml` publishes only `project/`.

## Scientific scope

Project-page demonstrations are selected qualitative cases, separate from the frozen full-test observations. Fresh target generation, original display timing, connector identity and case-selection details accompany the media. Paper metrics are kept in their original evaluation scopes. The target's native features and frame order remain unchanged; surface visualization does not refine the generated motion.

The framework and motivation figures are from the paper. Upstream generator weights and third-party data are not rehosted.
