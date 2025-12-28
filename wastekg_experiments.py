#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
WasteKG Experiments Runner
- Implements baselines B0/B1/B2 and ontology variants O1/O2/O3
- Reads:
  (1) OWL KG (RDF/XML): WasteKG_TACO_RealWaste.owl
  (2) Query set CSV: marketplace_query_set.csv
- Produces:
  (a) Console summary table
  (b) CSV: metrics_summary.csv
  (c) Optional per-query details: per_query_metrics.csv
"""

import argparse
import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from rdflib import Graph, Namespace, URIRef, Literal
from rdflib.namespace import RDF, RDFS, SKOS

# ----------------------------
# Data structures
# ----------------------------

@dataclass
class Listing:
    uri: URIRef
    text: str                         # for baseline/embedding
    concept_uris: Set[URIRef]          # listingHasConcept (gold concepts)
    item_uris: Set[URIRef]             # subset typed WasteItem
    material_uris: Set[URIRef]         # subset typed Material (explicit)
    inferred_material_uris: Set[URIRef]# from items via hasMaterial
    treatment_uris: Set[URIRef]        # inferred via recommendedTreatment

@dataclass
class Query:
    query_id: str
    query_text: str
    intent_type: str
    must_concepts: List[str]
    should_concepts: List[str]
    exclude_concepts: List[str]
    rule_id: str
    notes: str

# ----------------------------
# Utility: text normalization
# ----------------------------

def norm_text(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s

def split_semicolon_field(s: str) -> List[str]:
    s = (s or "").strip()
    if not s:
        return []
    parts = [p.strip() for p in s.split(";") if p.strip()]
    return parts

# ----------------------------
# Load KG and build indices
# ----------------------------

def load_kg(owl_path: str) -> Graph:
    g = Graph()
    g.parse(owl_path, format="xml")  # RDF/XML
    return g

def build_label_index(g: Graph) -> Tuple[Dict[str, URIRef], Dict[URIRef, str]]:
    """
    Build:
      label_to_uri: normalized label -> concept URI
      uri_to_label: concept URI -> preferred label (or localname)
    """
    label_to_uri: Dict[str, URIRef] = {}
    uri_to_label: Dict[URIRef, str] = {}

    # Collect all subjects that have labels
    for s, p, o in g.triples((None, None, None)):
        if p in (SKOS.prefLabel, RDFS.label) and isinstance(o, Literal):
            lab = str(o)
            if lab:
                uri_to_label[s] = lab
                key = norm_text(lab)
                # Keep first occurrence; if conflicts exist, you can extend to list
                label_to_uri.setdefault(key, s)

    # Fallback: use localname for anything without label
    for s in set(g.subjects()):
        if isinstance(s, URIRef) and s not in uri_to_label:
            local = s.split("#")[-1].split("/")[-1]
            if local:
                uri_to_label[s] = local
                label_to_uri.setdefault(norm_text(local), s)

    return label_to_uri, uri_to_label

def get_typed_instances(g: Graph, cls_uri: URIRef) -> Set[URIRef]:
    return set(g.subjects(RDF.type, cls_uri))

def build_mappings(
    g: Graph,
    ex: Namespace,
) -> Tuple[Dict[URIRef, Set[URIRef]], Dict[URIRef, Set[URIRef]]]:
    """
    item_to_materials: via ex:hasMaterial
    concept_to_treatments: via ex:recommendedTreatment
    """
    item_to_materials: Dict[URIRef, Set[URIRef]] = {}
    concept_to_treatments: Dict[URIRef, Set[URIRef]] = {}

    for s, _, o in g.triples((None, ex.hasMaterial, None)):
        item_to_materials.setdefault(s, set()).add(o)

    for s, _, o in g.triples((None, ex.recommendedTreatment, None)):
        concept_to_treatments.setdefault(s, set()).add(o)

    return item_to_materials, concept_to_treatments

def extract_listings(
    g: Graph,
    ex: Namespace,
    uri_to_label: Dict[URIRef, str],
) -> List[Listing]:
    """
    Primary: use ex:Listing individuals and ex:listingHasConcept
    Fallback: if no Listing exists, create one per Image that has annotations.
    """
    listing_cls = ex.Listing
    image_cls = ex.Image
    annot_prop = ex.hasAnnotation
    listing_has_concept = ex.listingHasConcept
    annotates = ex.annotatesConcept

    waste_item_cls = ex.WasteItem
    material_cls = ex.Material

    listings_uris = set(g.subjects(RDF.type, listing_cls))

    # Fallback: auto-create listing URIs for images with annotations if no explicit listings
    if not listings_uris:
        image_uris = set(g.subjects(RDF.type, image_cls))
        auto_listings = []
        for img in image_uris:
            anns = list(g.objects(img, annot_prop))
            if not anns:
                continue
            concepts = set()
            for a in anns:
                for c in g.objects(a, annotates):
                    concepts.add(c)
            if concepts:
                # Create a pseudo listing URI
                auto_uri = URIRef(str(img) + "/autoListing")
                # Not writing back to KG; just create in memory
                listings_uris.add(auto_uri)
                # Attach concepts by memory-only convention
                auto_listings.append((auto_uri, concepts, img))
        # Build Listing objects from auto_listings
        out = []
        for luri, concepts, img in auto_listings:
            labels = [uri_to_label.get(c, c.split("/")[-1]) for c in concepts]
            text = " ".join([uri_to_label.get(img, "image")] + labels)
            # Type sets are approximated via rdf:type if present for concepts
            item_uris = {c for c in concepts if (c, RDF.type, waste_item_cls) in g}
            material_uris = {c for c in concepts if (c, RDF.type, material_cls) in g}
            out.append(Listing(
                uri=luri,
                text=text,
                concept_uris=concepts,
                item_uris=item_uris,
                material_uris=material_uris,
                inferred_material_uris=set(),
                treatment_uris=set()
            ))
        return out

    # Normal case: explicit listings in KG
    out: List[Listing] = []
    for l in listings_uris:
        concepts = set(g.objects(l, listing_has_concept))
        labels = [uri_to_label.get(c, c.split("/")[-1]) for c in concepts]
        text = " ".join([uri_to_label.get(l, "listing")] + labels)

        item_uris = {c for c in concepts if (c, RDF.type, waste_item_cls) in g}
        material_uris = {c for c in concepts if (c, RDF.type, material_cls) in g}

        out.append(Listing(
            uri=l,
            text=text,
            concept_uris=concepts,
            item_uris=item_uris,
            material_uris=material_uris,
            inferred_material_uris=set(),
            treatment_uris=set()
        ))
    return out

def enrich_listings(
    listings: List[Listing],
    item_to_materials: Dict[URIRef, Set[URIRef]],
    concept_to_treatments: Dict[URIRef, Set[URIRef]],
) -> None:
    """
    Populate inferred_material_uris and treatment_uris for each listing in-place.
    """
    for L in listings:
        inferred_mats: Set[URIRef] = set()
        for item in L.item_uris:
            inferred_mats |= item_to_materials.get(item, set())

        # treatments can come from explicit materials + inferred materials,
        # and (if you extend ontology) from any concept directly
        treat: Set[URIRef] = set()
        for c in (L.material_uris | inferred_mats | L.concept_uris):
            treat |= concept_to_treatments.get(c, set())

        L.inferred_material_uris = inferred_mats
        L.treatment_uris = treat

# ----------------------------
# Query loading
# ----------------------------

def load_queries(csv_path: str) -> List[Query]:
    df = pd.read_csv(csv_path)
    out: List[Query] = []
    for _, row in df.iterrows():
        out.append(Query(
            query_id=str(row["query_id"]),
            query_text=str(row["query_text"]),
            intent_type=str(row.get("intent_type", "")),
            must_concepts=split_semicolon_field(str(row.get("must_concepts", ""))),
            should_concepts=split_semicolon_field(str(row.get("should_concepts", ""))),
            exclude_concepts=split_semicolon_field(str(row.get("exclude_concepts", ""))),
            rule_id=str(row.get("relevance_rule_id", "")),
            notes=str(row.get("notes", "")),
        ))
    return out

# ----------------------------
# Map query concept strings -> URIs
# ----------------------------

def concept_uris_from_strings(
    concept_names: List[str],
    label_to_uri: Dict[str, URIRef]
) -> List[URIRef]:
    uris = []
    for name in concept_names:
        key = norm_text(name)
        if key in label_to_uri:
            uris.append(label_to_uri[key])
    return uris

# ----------------------------
# Relevance grading (R1..R10)
# ----------------------------

def grade_relevance(
    q: Query,
    L: Listing,
    label_to_uri: Dict[str, URIRef],
    item_to_materials: Dict[URIRef, Set[URIRef]],
    concept_to_treatments: Dict[URIRef, Set[URIRef]],
    ex: Namespace
) -> int:
    """
    Returns graded relevance in {0,1,2} based on query.rule_id and gold listing concepts.
    Uses gold item/material/treatment derived from listing concept_uris (+ item->material mapping).
    """
    # gold sets
    gold_items = set(L.item_uris)
    gold_materials = set(L.material_uris)
    # also allow material inferred from items (for grading)
    for it in gold_items:
        gold_materials |= item_to_materials.get(it, set())
    gold_treatments: Set[URIRef] = set()
    for m in gold_materials:
        gold_treatments |= concept_to_treatments.get(m, set())

    rid = (q.rule_id or "").strip()

    # Helper: map strings to URIs
    must_uris = concept_uris_from_strings(q.must_concepts, label_to_uri)
    should_uris = concept_uris_from_strings(q.should_concepts, label_to_uri)
    excl_uris = concept_uris_from_strings(q.exclude_concepts, label_to_uri)

    # Some queries encode "Material;Treatment" in must_concepts (e.g., Plastic;Recycle)
    # In CSV we stored them as two separate tokens already; still handle safely.
    # Identify treatments among URIs by checking if they are instances of TreatmentMethod (optional)
    # Here we match by label only; you can strengthen by RDF typing.
    def is_treatment_uri(u: URIRef) -> bool:
        # crude: check localname/label; adjust as needed
        return str(u).lower().endswith(("recycle", "compost", "landfill", "specialhandling", "special%20handling"))

    # R1 — Material query
    if rid == "R1":
        # must_uris should contain a Material
        target = must_uris[0] if must_uris else None
        return 2 if (target is not None and target in gold_materials) else 0

    # R2 — Item query (item exact=2; material-only=1)
    if rid == "R2":
        target_item = should_uris[0] if should_uris else (must_uris[0] if must_uris else None)
        if target_item is None:
            return 0
        if target_item in gold_items:
            return 2
        mapped = item_to_materials.get(target_item, set())
        return 1 if (mapped & gold_materials) else 0

    # R3 — Treatment query
    if rid == "R3":
        target_t = must_uris[0] if must_uris else None
        return 2 if (target_t is not None and target_t in gold_treatments) else 0

    # R4 — Material AND Treatment
    if rid == "R4":
        # expect must_concepts like ["Plastic", "Recycle"] or similar
        if len(must_uris) < 2:
            return 0
        mat, tr = must_uris[0], must_uris[1]
        return 2 if (mat in gold_materials and tr in gold_treatments) else 0

    # R5 — Item group (OR)
    if rid == "R5":
        # should_uris contain items; if any item exact ->2; else if any mapped material ->1
        for it in should_uris:
            if it in gold_items:
                return 2
        for it in should_uris:
            if item_to_materials.get(it, set()) & gold_materials:
                return 1
        return 0

    # R6 — Material required, item preferred
    if rid == "R6":
        # must_concepts contain required material, should_concepts contain preferred item
        req_mat = must_uris[0] if must_uris else None
        pref_item = should_uris[0] if should_uris else None
        if req_mat is None:
            return 0
        if req_mat not in gold_materials:
            return 0
        return 2 if (pref_item is not None and pref_item in gold_items) else 1

    # R7 — Negative treatment (“non-recyclable”)
    if rid == "R7":
        # exclude_concepts typically includes "Recycle"
        excl_t = excl_uris[0] if excl_uris else None
        if excl_t is None:
            return 0
        if excl_t in gold_treatments:
            return 0
        # relevant if there is any non-recycle treatment
        return 2 if len(gold_treatments) > 0 else 0

    # R8 — Negative material (“not plastic”)
    if rid == "R8":
        excl_m = excl_uris[0] if excl_uris else None
        if excl_m is None:
            return 0
        return 2 if excl_m not in gold_materials else 0

    # R9 — Item AND Treatment
    if rid == "R9":
        # should_concepts has item; must_concepts has treatment or vice versa
        item = should_uris[0] if should_uris else None
        tr = must_uris[0] if must_uris else None
        if item is None or tr is None:
            return 0
        if item in gold_items and tr in gold_treatments:
            return 2
        if item in gold_items:
            return 1
        return 0

    # R10 — Multi-material OR with treatment constraint
    if rid == "R10":
        # should_concepts list materials, must_concepts includes treatment
        tr = must_uris[0] if must_uris else None
        mats = should_uris if should_uris else must_uris[1:]
        if tr is None or not mats:
            return 0
        any_mat = any(m in gold_materials for m in mats)
        return 2 if (any_mat and tr in gold_treatments) else 0

    # Default fallback: binary relevance by any overlap of must URIs
    if must_uris and any(u in (gold_items | gold_materials) for u in must_uris):
        return 2
    return 0

# ----------------------------
# Ranking methods
# ----------------------------

def rank_B0(q: Query, listings: List[Listing]) -> List[int]:
    """Exact label keyword matching (string-only)."""
    qtxt = norm_text(q.query_text)
    scores = []
    for i, L in enumerate(listings):
        ltxt = norm_text(L.text)
        # score 1 if query appears; else token overlap count
        if qtxt and qtxt in ltxt:
            s = 10.0
        else:
            qtok = set(qtxt.split())
            ltok = set(ltxt.split())
            s = float(len(qtok & ltok))
        scores.append((s, i))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [i for _, i in scores]

def rank_B1(q: Query, listings: List[Listing], uri_to_label: Dict[URIRef, str]) -> List[int]:
    """Lookup mapping baseline: enrich listing text with inferred materials (still no SPARQL)."""
    qtxt = norm_text(q.query_text)
    scores = []
    for i, L in enumerate(listings):
        extra = " ".join(uri_to_label.get(m, "") for m in L.inferred_material_uris)
        ltxt = norm_text(L.text + " " + extra)
        if qtxt and qtxt in ltxt:
            s = 10.0
        else:
            qtok = set(qtxt.split())
            ltok = set(ltxt.split())
            s = float(len(qtok & ltok))
        scores.append((s, i))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [i for _, i in scores]

def rank_B2_tfidf(queries: List[Query], listings: List[Listing]) -> Dict[str, List[int]]:
    """
    Embedding baseline (offline): TF-IDF as "embeddings".
    Returns ranking list per query_id.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    corpus = [L.text for L in listings]
    vec = TfidfVectorizer(min_df=1)
    X = vec.fit_transform(corpus)

    out = {}
    for q in queries:
        qv = vec.transform([q.query_text])
        sims = cosine_similarity(qv, X).flatten()
        order = np.argsort(-sims)
        out[q.query_id] = order.tolist()
    return out

def rank_O1(q: Query, listings: List[Listing], label_to_uri: Dict[str, URIRef], uri_to_label: Dict[URIRef, str]) -> List[int]:
    """
    KG exact matching: only listingHasConcept matches, no inference.
    Uses query.must/should/exclude concept strings (assumed available as part of your experimental protocol).
    """
    must_uris = set(concept_uris_from_strings(q.must_concepts, label_to_uri))
    should_uris = set(concept_uris_from_strings(q.should_concepts, label_to_uri))
    excl_uris = set(concept_uris_from_strings(q.exclude_concepts, label_to_uri))

    scores = []
    for i, L in enumerate(listings):
        # hard exclude
        if excl_uris and (L.concept_uris & excl_uris):
            s = -999.0
        else:
            # must: count matches; should: bonus
            must_hits = len(L.concept_uris & must_uris) if must_uris else 0
            should_hits = len(L.concept_uris & should_uris) if should_uris else 0
            s = 10.0 * must_hits + 1.0 * should_hits
        scores.append((s, i))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [i for _, i in scores]

def rank_O2(q: Query, listings: List[Listing], label_to_uri: Dict[str, URIRef]) -> List[int]:
    """
    KG + enrichment: matching considers inferred materials and treatments.
    """
    must_uris = set(concept_uris_from_strings(q.must_concepts, label_to_uri))
    should_uris = set(concept_uris_from_strings(q.should_concepts, label_to_uri))
    excl_uris = set(concept_uris_from_strings(q.exclude_concepts, label_to_uri))

    scores = []
    for i, L in enumerate(listings):
        enriched = set(L.concept_uris) | set(L.inferred_material_uris) | set(L.treatment_uris)

        if excl_uris and (enriched & excl_uris):
            s = -999.0
        else:
            must_hits = len(enriched & must_uris) if must_uris else 0
            should_hits = len(enriched & should_uris) if should_uris else 0
            s = 10.0 * must_hits + 1.0 * should_hits
        scores.append((s, i))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [i for _, i in scores]

def rank_O3_hybrid(
    q: Query,
    listings: List[Listing],
    label_to_uri: Dict[str, URIRef],
    tfidf_rank: List[int]
) -> List[int]:
    """
    KG filter (O2-style) + embedding rank among survivors.
    """
    must_uris = set(concept_uris_from_strings(q.must_concepts, label_to_uri))
    excl_uris = set(concept_uris_from_strings(q.exclude_concepts, label_to_uri))

    survivors = []
    for idx in tfidf_rank:  # start from embedding order
        L = listings[idx]
        enriched = set(L.concept_uris) | set(L.inferred_material_uris) | set(L.treatment_uris)
        if excl_uris and (enriched & excl_uris):
            continue
        if must_uris and not (enriched & must_uris):
            # if must specified, require at least one must match
            continue
        survivors.append(idx)
    # If filtering too strict, fall back to embedding rank
    return survivors if survivors else tfidf_rank

# ----------------------------
# Metrics
# ----------------------------

def dcg_at_k(rels: List[int], k: int) -> float:
    s = 0.0
    for i, rel in enumerate(rels[:k], start=1):
        s += (2**rel - 1) / math.log2(i + 1)
    return s

def ndcg_at_k(rels: List[int], k: int) -> float:
    dcg = dcg_at_k(rels, k)
    ideal = dcg_at_k(sorted(rels, reverse=True), k)
    return 0.0 if ideal == 0 else dcg / ideal

def mrr(rels: List[int]) -> float:
    for i, rel in enumerate(rels, start=1):
        if rel > 0:
            return 1.0 / i
    return 0.0

def precision_at_k(rels: List[int], k: int) -> float:
    top = rels[:k]
    return float(sum(1 for r in top if r > 0)) / float(k)

def recall_at_k(rels: List[int], total_relevant: int, k: int) -> float:
    if total_relevant == 0:
        return 0.0
    top = rels[:k]
    return float(sum(1 for r in top if r > 0)) / float(total_relevant)

# ----------------------------
# Main experiment loop
# ----------------------------

def run_experiments(owl_path: str, query_csv: str, out_dir: str, k: int = 10) -> None:
    g = load_kg(owl_path)
    ex = Namespace("http://example.org/wastekg/")

    label_to_uri, uri_to_label = build_label_index(g)
    item_to_materials, concept_to_treatments = build_mappings(g, ex)

    listings = extract_listings(g, ex, uri_to_label)
    if not listings:
        raise RuntimeError("No listings or image-annotations found in KG. Add Listing instances or Image/Annotation data.")

    enrich_listings(listings, item_to_materials, concept_to_treatments)

    queries = load_queries(query_csv)

    # Precompute TF-IDF rankings for B2 and for hybrid O3
    tfidf_rankings = rank_B2_tfidf(queries, listings)

    methods = ["B0", "B1", "B2", "O1", "O2", "O3"]

    per_query_rows = []
    summary = {m: {"nDCG@10": [], "MRR": [], "P@10": [], "R@10": []} for m in methods}

    for q in queries:
        # compute gold relevance for all candidates (method-independent)
        gold = []
        for L in listings:
            gold.append(grade_relevance(q, L, label_to_uri, item_to_materials, concept_to_treatments, ex))

        total_rel = sum(1 for r in gold if r > 0)

        # Rankings
        rank_b0 = rank_B0(q, listings)
        rank_b1 = rank_B1(q, listings, uri_to_label)
        rank_b2 = tfidf_rankings[q.query_id]
        rank_o1 = rank_O1(q, listings, label_to_uri, uri_to_label)
        rank_o2 = rank_O2(q, listings, label_to_uri)
        rank_o3 = rank_O3_hybrid(q, listings, label_to_uri, rank_b2)

        ranks = {
            "B0": rank_b0,
            "B1": rank_b1,
            "B2": rank_b2,
            "O1": rank_o1,
            "O2": rank_o2,
            "O3": rank_o3,
        }

        for m, order in ranks.items():
            rels_ranked = [gold[i] for i in order]

            nd = ndcg_at_k(rels_ranked, k)
            rr = mrr(rels_ranked)
            p10 = precision_at_k(rels_ranked, k)
            r10 = recall_at_k(rels_ranked, total_rel, k)

            summary[m]["nDCG@10"].append(nd)
            summary[m]["MRR"].append(rr)
            summary[m]["P@10"].append(p10)
            summary[m]["R@10"].append(r10)

            per_query_rows.append({
                "query_id": q.query_id,
                "method": m,
                "nDCG@10": nd,
                "MRR": rr,
                "P@10": p10,
                "R@10": r10,
                "total_relevant_in_pool": total_rel
            })

    # Aggregate
    summary_rows = []
    for m in methods:
        summary_rows.append({
            "method": m,
            "nDCG@10": float(np.mean(summary[m]["nDCG@10"])) if summary[m]["nDCG@10"] else 0.0,
            "MRR": float(np.mean(summary[m]["MRR"])) if summary[m]["MRR"] else 0.0,
            "P@10": float(np.mean(summary[m]["P@10"])) if summary[m]["P@10"] else 0.0,
            "R@10": float(np.mean(summary[m]["R@10"])) if summary[m]["R@10"] else 0.0,
            "num_queries": len(queries),
            "num_listings": len(listings)
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("nDCG@10", ascending=False)
    perq_df = pd.DataFrame(per_query_rows)

    # Save
    import os
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "metrics_summary.csv")
    perq_path = os.path.join(out_dir, "per_query_metrics.csv")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8")
    perq_df.to_csv(perq_path, index=False, encoding="utf-8")

    print("\n=== WasteKG Retrieval Evaluation Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved: {summary_path}")
    print(f"Saved: {perq_path}")
    print("\nNote: Metrics are meaningful only if your KG contains many listings/images.\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--owl", required=True, help="Path to WasteKG OWL (.owl, RDF/XML)")
    parser.add_argument("--queries", required=True, help="Path to marketplace_query_set.csv")
    parser.add_argument("--out", default="./outputs", help="Output folder")
    parser.add_argument("--k", type=int, default=10, help="k for @k metrics (default=10)")
    args = parser.parse_args()

    run_experiments(args.owl, args.queries, args.out, k=args.k)

if __name__ == "__main__":
    main()
