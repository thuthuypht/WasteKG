# populate_wastekg_from_datasets.py
# Build a large WasteKG by ingesting TACO (detection) + RealWaste (classification)
# and materializing Image/Annotation/Listing individuals into an existing OWL file.

import argparse
import json
import os
import random
import re
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from rdflib import Graph, Literal, Namespace, RDF, RDFS, URIRef
from rdflib.namespace import XSD

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


# -----------------------------
# Defaults (download URLs)
# -----------------------------
DEFAULT_TACO_ZIP = "https://zenodo.org/records/3354286/files/TACO.zip?download=1"
DEFAULT_REALWASTE_ZIP = "https://archive.ics.uci.edu/static/public/908/realwaste.zip"


# -----------------------------
# Helpers
# -----------------------------
def slugify(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unnamed"

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def download_file(url: str, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"[download] Exists, skip: {out_path}")
        return

    print(f"[download] {url}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", "0") or "0")
        chunk_size = 1024 * 1024

        if tqdm and total > 0:
            bar = tqdm(total=total, unit="B", unit_scale=True, desc=out_path.name)
        else:
            bar = None

        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    if bar:
                        bar.update(len(chunk))
        if bar:
            bar.close()

def unzip(zip_path: Path, out_dir: Path) -> None:
    ensure_dir(out_dir)
    marker = out_dir / ".unzipped_ok"
    if marker.exists():
        print(f"[unzip] Already unzipped: {out_dir}")
        return

    print(f"[unzip] {zip_path} -> {out_dir}")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(out_dir)
    marker.write_text("ok", encoding="utf-8")

def find_first(root: Path, filename: str) -> Optional[Path]:
    for p in root.rglob(filename):
        return p
    return None

def find_realwaste_root(root: Path) -> Optional[Path]:
    # UCI zip usually contains something like: realwaste-main/RealWaste/<Class>/*.jpg
    candidates = []
    for p in root.rglob("RealWaste"):
        if p.is_dir():
            candidates.append(p)
    if candidates:
        return candidates[0]

    # Fallback: maybe folder name is exactly dataset name
    for p in root.rglob("*"):
        if p.is_dir():
            # heuristic: expect many class subfolders containing jpgs
            subdirs = [d for d in p.iterdir() if d.is_dir()]
            if len(subdirs) >= 6:
                jpgs = list(p.rglob("*.jpg"))
                if len(jpgs) >= 100:
                    return p
    return None

def is_image_file(p: Path) -> bool:
    return p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]

def normalize_realwaste_label(folder_name: str) -> str:
    # Handle common naming variants in folders
    s = folder_name.replace("_", " ").strip()
    s = re.sub(r"\s+", " ", s)
    return s

def material_uri_from_label(EX: Namespace, label: str) -> URIRef:
    # Map RealWaste labels into the Material layer used by your current ontology
    # Your current ontology has: Plastic, Glass, Organic, Cardboard, Metal, Paper, MiscTrash, Textile
    L = label.lower()

    if "plastic" in L:
        return EX.Plastic
    if "glass" in L:
        return EX.Glass
    if "metal" in L or "aluminium" in L or "aluminum" in L or "tin" in L or "steel" in L:
        return EX.Metal
    if "cardboard" in L:
        return EX.Cardboard
    if "paper" in L:
        return EX.Paper
    if "textile" in L or "fabric" in L or "cloth" in L:
        return EX.Textile
    if "organ" in L or "food" in L or "vegetation" in L or "green" in L:
        return EX.Organic
    if "misc" in L or "trash" in L or "landfill" in L or "other" in L:
        return EX.MiscTrash

    # default fallback
    return EX.MiscTrash

def infer_material_from_taco_category(EX: Namespace, cat_name: str, supercat: str = "") -> URIRef:
    # Best-effort mapping so O2/O3 can actually gain from hasMaterial
    text = f"{cat_name} {supercat}".lower()

    if "plastic" in text:
        return EX.Plastic
    if "glass" in text:
        return EX.Glass
    if any(k in text for k in ["metal", "aluminium", "aluminum", "tin", "steel", "can"]):
        return EX.Metal
    if "cardboard" in text:
        return EX.Cardboard
    if "paper" in text:
        return EX.Paper
    if any(k in text for k in ["organic", "food", "compost", "vegetation", "leaf", "plant"]):
        return EX.Organic
    if any(k in text for k in ["textile", "cloth", "fabric"]):
        return EX.Textile

    return EX.MiscTrash


# -----------------------------
# KG construction helpers
# -----------------------------
def add_literal(g: Graph, s: URIRef, p: URIRef, v, dtype=None):
    if dtype:
        g.add((s, p, Literal(v, datatype=dtype)))
    else:
        g.add((s, p, Literal(v)))

def ensure_node(g: Graph, s: URIRef, rdf_type: URIRef, label: Optional[str] = None):
    g.add((s, RDF.type, rdf_type))
    if label:
        g.add((s, RDFS.label, Literal(label)))

def load_base_graph(base_owl: Path) -> Graph:
    g = Graph()
    # Base file is RDF/XML .owl
    g.parse(str(base_owl), format="xml")
    return g

def safe_add_materials_if_missing(g: Graph, EX: Namespace):
    # Ensure the 8 base Material nodes exist (your ontology already has them, but keep robust)
    materials = {
        "Plastic": "Plastic",
        "Glass": "Glass",
        "Organic": "Organic",
        "Cardboard": "Cardboard",
        "Metal": "Metal",
        "Paper": "Paper",
        "MiscTrash": "Miscellaneous Trash",
        "Textile": "Textile",
    }
    for local, lab in materials.items():
        uri = getattr(EX, local)
        g.add((uri, RDF.type, EX.Material))
        g.add((uri, RDFS.label, Literal(lab)))

def ensure_dataset_individual(g: Graph, EX: Namespace, DCAT: Namespace, PROV: Namespace,
                              uri: URIRef, name: str, source_url: str):
    g.add((uri, RDF.type, EX.Dataset))
    g.add((uri, RDF.type, DCAT.Dataset))
    g.add((uri, RDFS.label, Literal(name)))
    g.add((uri, PROV.wasDerivedFrom, URIRef(source_url)))


# -----------------------------
# Ingest TACO
# -----------------------------
def ingest_taco(
    g: Graph,
    EX: Namespace,
    DCAT: Namespace,
    PROV: Namespace,
    taco_root: Path,
    dataset_uri: URIRef,
    max_images: Optional[int],
    seed: int
) -> Tuple[int, int, int]:
    """
    Returns counts: (num_images, num_annotations, num_listings)
    """
    ann_path = find_first(taco_root, "annotations.json")
    if not ann_path:
        raise FileNotFoundError(
            f"Could not find annotations.json under {taco_root}. "
            f"Please check the extracted TACO structure."
        )

    print(f"[TACO] annotations: {ann_path}")
    data = json.loads(ann_path.read_text(encoding="utf-8"))

    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])

    # Optionally limit images for testing
    if max_images is not None and max_images > 0:
        images = images[:max_images]
        valid_img_ids = set(i["id"] for i in images)
        annotations = [a for a in annotations if a.get("image_id") in valid_img_ids]

    # Build category nodes
    cat_id_to_concept: Dict[int, URIRef] = {}
    for c in categories:
        cid = int(c["id"])
        cname = str(c.get("name", f"cat_{cid}"))
        supercat = str(c.get("supercategory", ""))

        concept_uri = EX[f"taco_label_{cid:04d}"]
        cat_id_to_concept[cid] = concept_uri

        # Treat as WasteItem concept
        ensure_node(g, concept_uri, EX.WasteItem, label=cname)
        add_literal(g, concept_uri, EX.sourceDataset, "TACO", dtype=XSD.string)
        if supercat:
            add_literal(g, concept_uri, EX.superCategory, supercat, dtype=XSD.string)

        # Add hasMaterial mapping (enables O2/O3 reasoning)
        m_uri = infer_material_from_taco_category(EX, cname, supercat)
        g.add((concept_uri, EX.hasMaterial, m_uri))

    # Index image records
    img_id_to_rec = {int(im["id"]): im for im in images}

    # Create Image individuals
    # We'll also create Listing per image and attach listingHasConcept.
    taco_image_count = 0
    taco_ann_count = 0
    taco_listing_count = 0

    # For concept aggregation per image
    img_to_concepts: Dict[int, List[URIRef]] = {int(im["id"]): [] for im in images}

    for ann in annotations:
        image_id = int(ann["image_id"])
        cat_id = int(ann["category_id"])
        if image_id not in img_id_to_rec:
            continue

        bbox = ann.get("bbox", None)  # [x,y,w,h] in COCO
        ann_id = int(ann.get("id", 0))

        img_uri = EX[f"taco_img_{image_id:06d}"]
        ann_uri = EX[f"taco_ann_{ann_id:06d}"]
        concept_uri = cat_id_to_concept.get(cat_id)
        if not concept_uri:
            continue

        # Ensure Image node
        im = img_id_to_rec[image_id]
        file_name = str(im.get("file_name", f"{image_id}.jpg"))
        width = im.get("width", None)
        height = im.get("height", None)

        ensure_node(g, img_uri, EX.Image, label=f"TACO Image {image_id}")
        g.add((img_uri, EX.inDataset, dataset_uri))
        add_literal(g, img_uri, EX.fileName, file_name, dtype=XSD.string)
        if width is not None:
            add_literal(g, img_uri, EX.width, int(width), dtype=XSD.integer)
        if height is not None:
            add_literal(g, img_uri, EX.height, int(height), dtype=XSD.integer)

        # Annotation node
        ensure_node(g, ann_uri, EX.Annotation, label=f"TACO Ann {ann_id}")
        g.add((img_uri, EX.hasAnnotation, ann_uri))
        g.add((ann_uri, EX.annotatesConcept, concept_uri))
        add_literal(g, ann_uri, EX.confidence, 1.0, dtype=XSD.decimal)

        if bbox and isinstance(bbox, list) and len(bbox) == 4:
            x, y, w, h = bbox
            add_literal(g, ann_uri, EX.bboxX, float(x), dtype=XSD.decimal)
            add_literal(g, ann_uri, EX.bboxY, float(y), dtype=XSD.decimal)
            add_literal(g, ann_uri, EX.bboxW, float(w), dtype=XSD.decimal)
            add_literal(g, ann_uri, EX.bboxH, float(h), dtype=XSD.decimal)

        img_to_concepts[image_id].append(concept_uri)
        taco_ann_count += 1

    # Create listings per image
    # Note: if multi-object, we attach multiple WasteItem concepts.
    img_ids = list(img_id_to_rec.keys())
    random.Random(seed).shuffle(img_ids)

    for image_id in img_ids:
        img_uri = EX[f"taco_img_{image_id:06d}"]

        # If the image had no annotations after filtering, skip listing (rare)
        concepts = list(dict.fromkeys(img_to_concepts.get(image_id, [])))
        if not concepts:
            continue

        listing_uri = EX[f"listing_taco_{image_id:06d}"]
        ensure_node(g, listing_uri, EX.Listing, label=f"Listing (TACO) {image_id}")
        g.add((listing_uri, EX.listingHasImage, img_uri))

        # attach raw concepts (WasteItem). Material is inferred later via hasMaterial.
        for c in concepts:
            g.add((listing_uri, EX.listingHasConcept, c))

        # Also add a lightweight text field to help B2 embedding baseline
        # (your experiments script can read rdfs:label already, but this is convenient)
        text = " ".join([str(g.value(c, RDFS.label) or "") for c in concepts]).strip()
        if text:
            add_literal(g, listing_uri, EX.listingText, text, dtype=XSD.string)

        taco_listing_count += 1

    # Count images we actually created (approx = #unique images referenced by annotations)
    taco_image_count = len(set(int(a["image_id"]) for a in annotations if int(a["image_id"]) in img_id_to_rec))

    print(f"[TACO] images={taco_image_count} anns={taco_ann_count} listings={taco_listing_count}")
    return taco_image_count, taco_ann_count, taco_listing_count


# -----------------------------
# Ingest RealWaste
# -----------------------------
def ingest_realwaste(
    g: Graph,
    EX: Namespace,
    DCAT: Namespace,
    PROV: Namespace,
    realwaste_root: Path,
    dataset_uri: URIRef,
    max_images: Optional[int],
    seed: int
) -> Tuple[int, int, int]:
    """
    RealWaste is folder-per-class classification. We create:
    Image -> hasAnnotation -> Annotation -> annotatesConcept(Material)
    Listing per image -> listingHasConcept(Material) + listingHasImage(Image)
    """
    rw_base = find_realwaste_root(realwaste_root)
    if not rw_base:
        raise FileNotFoundError(
            f"Could not locate the RealWaste folder structure under {realwaste_root}. "
            f"Expected something like */RealWaste/<Class>/*.jpg"
        )

    print(f"[RealWaste] root: {rw_base}")

    # Collect (image_path, class_label)
    items: List[Tuple[Path, str]] = []
    for class_dir in sorted([d for d in rw_base.iterdir() if d.is_dir()]):
        label = normalize_realwaste_label(class_dir.name)
        for img_path in class_dir.rglob("*"):
            if img_path.is_file() and is_image_file(img_path):
                items.append((img_path, label))

    if max_images is not None and max_images > 0:
        items = items[:max_images]

    # Shuffle for stable IDs
    random.Random(seed).shuffle(items)

    rw_image_count = 0
    rw_ann_count = 0
    rw_listing_count = 0

    for idx, (img_path, label) in enumerate(items, start=1):
        # Create Image
        img_uri = EX[f"rw_img_{idx:06d}"]
        ensure_node(g, img_uri, EX.Image, label=f"RealWaste Image {idx}")
        g.add((img_uri, EX.inDataset, dataset_uri))
        add_literal(g, img_uri, EX.fileName, str(img_path.name), dtype=XSD.string)

        # Material concept (mapped to your ontology’s core Material nodes)
        mat_uri = material_uri_from_label(EX, label)

        # Annotation
        ann_uri = EX[f"rw_ann_{idx:06d}"]
        ensure_node(g, ann_uri, EX.Annotation, label=f"RealWaste Ann {idx}")
        g.add((img_uri, EX.hasAnnotation, ann_uri))
        g.add((ann_uri, EX.annotatesConcept, mat_uri))
        add_literal(g, ann_uri, EX.confidence, 1.0, dtype=XSD.decimal)
        add_literal(g, ann_uri, EX.sourceLabel, label, dtype=XSD.string)

        # Listing
        listing_uri = EX[f"listing_rw_{idx:06d}"]
        ensure_node(g, listing_uri, EX.Listing, label=f"Listing (RealWaste) {idx}")
        g.add((listing_uri, EX.listingHasImage, img_uri))
        g.add((listing_uri, EX.listingHasConcept, mat_uri))
        add_literal(g, listing_uri, EX.listingText, label, dtype=XSD.string)

        rw_image_count += 1
        rw_ann_count += 1
        rw_listing_count += 1

    print(f"[RealWaste] images={rw_image_count} anns={rw_ann_count} listings={rw_listing_count}")
    return rw_image_count, rw_ann_count, rw_listing_count


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_owl", required=True, help="Existing ontology (.owl) to extend (RDF/XML).")
    ap.add_argument("--out_owl", required=True, help="Output populated ontology (.owl).")
    ap.add_argument("--data_dir", default="datasets", help="Where to download/unzip datasets.")
    ap.add_argument("--taco_zip_url", default=DEFAULT_TACO_ZIP, help="TACO zip URL.")
    ap.add_argument("--realwaste_zip_url", default=DEFAULT_REALWASTE_ZIP, help="RealWaste zip URL.")
    ap.add_argument("--skip_download", action="store_true", help="Do not download; assume zips already exist.")
    ap.add_argument("--max_taco_images", type=int, default=0, help="Limit TACO images (0 = no limit).")
    ap.add_argument("--max_realwaste_images", type=int, default=0, help="Limit RealWaste images (0 = no limit).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = ap.parse_args()

    base_owl = Path(args.base_owl).resolve()
    out_owl = Path(args.out_owl).resolve()
    data_dir = Path(args.data_dir).resolve()
    ensure_dir(data_dir)

    taco_zip = data_dir / "TACO.zip"
    rw_zip = data_dir / "realwaste.zip"

    if not args.skip_download:
        download_file(args.taco_zip_url, taco_zip)
        download_file(args.realwaste_zip_url, rw_zip)
    else:
        if not taco_zip.exists() or not rw_zip.exists():
            raise FileNotFoundError(
                f"--skip_download set, but zip files not found:\n  {taco_zip}\n  {rw_zip}"
            )

    taco_dir = data_dir / "taco"
    rw_dir = data_dir / "realwaste"

    unzip(taco_zip, taco_dir)
    unzip(rw_zip, rw_dir)

    # Load base ontology graph
    print(f"[KG] Loading base OWL: {base_owl}")
    g = load_base_graph(base_owl)

    EX = Namespace("http://example.org/wastekg/")
    SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")
    DCAT = Namespace("http://www.w3.org/ns/dcat#")
    PROV = Namespace("http://www.w3.org/ns/prov#")

    g.bind("ex", EX)
    g.bind("skos", SKOS)
    g.bind("dcat", DCAT)
    g.bind("prov", PROV)

    # Ensure core materials exist
    safe_add_materials_if_missing(g, EX)

    # Dataset individuals
    taco_dataset_uri = EX.Dataset_TACO
    rw_dataset_uri = EX.Dataset_RealWaste
    ensure_dataset_individual(g, EX, DCAT, PROV, taco_dataset_uri, "TACO Dataset", args.taco_zip_url)
    ensure_dataset_individual(g, EX, DCAT, PROV, rw_dataset_uri, "RealWaste Dataset", args.realwaste_zip_url)

    # Ingest
    max_taco = args.max_taco_images if args.max_taco_images > 0 else None
    max_rw = args.max_realwaste_images if args.max_realwaste_images > 0 else None

    taco_counts = ingest_taco(
        g=g, EX=EX, DCAT=DCAT, PROV=PROV,
        taco_root=taco_dir, dataset_uri=taco_dataset_uri,
        max_images=max_taco, seed=args.seed
    )

    rw_counts = ingest_realwaste(
        g=g, EX=EX, DCAT=DCAT, PROV=PROV,
        realwaste_root=rw_dir, dataset_uri=rw_dataset_uri,
        max_images=max_rw, seed=args.seed
    )

    total_triples = len(g)
    print(f"[KG] Total triples after ingestion: {total_triples}")

    # Save populated KG
    ensure_dir(out_owl.parent)
    print(f"[KG] Writing OWL (RDF/XML): {out_owl}")
    g.serialize(destination=str(out_owl), format="xml")

    print("\nDone.")
    print(f"Output: {out_owl}")
    print(f"TACO counts (images, anns, listings): {taco_counts}")
    print(f"RealWaste counts (images, anns, listings): {rw_counts}")

if __name__ == "__main__":
    main()
