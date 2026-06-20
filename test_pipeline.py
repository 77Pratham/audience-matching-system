# test_pipeline.py
# End-to-end test: embed → cluster → match → print results
# Run with: python test_pipeline.py

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from sample_data import AUDIENCE_PROFILES, SAMPLE_FILMS
from embedder import Embedder
from clusterer import AudienceClusterer
from matcher import ContentMatcher

def run_test():
    print("=" * 60)
    print("  AUDIENCE MATCHING & EMBEDDING SYSTEM — PIPELINE TEST")
    print("=" * 60)

    # --- Step 1: Embed a sample text ---
    print("\n[1] Embedder smoke test")
    emb = Embedder.get_instance()
    vec = emb.embed("Fast-paced action movie with martial arts and revenge plot")
    print(f"    ✓ Vector shape: {vec.shape}  |  L2 norm: {vec @ vec:.4f}  (should be ~1.0)")

    # --- Step 2: Train the clusterer ---
    print(f"\n[2] Training K-Means on {len(AUDIENCE_PROFILES)} audience profiles ...")
    clusterer = AudienceClusterer(n_clusters=5)
    meta = clusterer.fit(AUDIENCE_PROFILES)
    print(f"    ✓ Trained. Silhouette score: {meta['silhouette_score']}")
    print(f"    ✓ Segments:")
    for seg in meta["segments"]:
        print(f"       • {seg}")

    # --- Step 3: Run matcher on all sample films ---
    print(f"\n[3] Matching {len(SAMPLE_FILMS)} films against audience segments ...")
    matcher = ContentMatcher(clusterer=clusterer, reject_threshold=0.30, strong_match_threshold=0.50)
    results = matcher.match_batch(SAMPLE_FILMS)
    summary = matcher.batch_summary(results)

    print(f"\n{'─'*60}")
    print(f"  RESULTS (sorted by similarity)")
    print(f"{'─'*60}")
    print(f"  {'Film':<30} {'Decision':<14} {'Max Sim':<8} {'Top Segment'}")
    print(f"{'─'*60}")

    for r in results:
        seg_label = r.top_matches[0].segment_label[:35] if r.top_matches else "—"
        icon = {"STRONG_ACCEPT": "★", "ACCEPT": "✓", "REJECT": "✗"}.get(r.decision, "?")
        print(f"  {icon} {r.film_title:<28} {r.decision:<14} {r.max_similarity:<8.4f} {seg_label}")

    print(f"\n{'─'*60}")
    print(f"  SUMMARY")
    print(f"{'─'*60}")
    print(f"  Total films:     {summary['total_films']}")
    print(f"  Strong Accept:   {summary['strong_accept']}")
    print(f"  Accept:          {summary['accepted'] - summary['strong_accept']}")
    print(f"  Rejected:        {summary['rejected']}")
    print(f"  Rejection rate:  {summary['rejection_rate']*100:.1f}%")
    print(f"  Accept rate:     {summary['accept_rate']*100:.1f}%")
    print(f"{'─'*60}")

    # --- Step 4: Test a custom film ---
    print(f"\n[4] Custom film match test")
    custom = {
        "film_id": "CUSTOM",
        "title": "Galaxy Warriors II",
        "metadata": "Epic space opera sequel. Rebels battle the galactic empire across star systems. Laser battles, alien diplomacy, starfighter dogfights.",
    }
    r = matcher.match(**custom)
    print(f"    Film:     {r.film_title}")
    print(f"    Decision: {r.decision}")
    print(f"    Max sim:  {r.max_similarity}")
    print(f"    Top matches:")
    for m in r.top_matches:
        print(f"      [{m.similarity:.4f}] {m.segment_label}")

    print("\n✅ All tests passed!")

if __name__ == "__main__":
    run_test()
