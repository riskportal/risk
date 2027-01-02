"""
tests/test_load_annotation
~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

import json

import pandas as pd
import pytest
from scipy.sparse import csr_matrix, vstack

from risk.annotation import get_weighted_description, get_word_rarity


def test_missing_annotation_file(risk_obj, dummy_network):
    """
    Test loading an annotation file that does not exist.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        dummy_network: The network object to which annotation will be applied.
    """
    annotation_file = "nonexistent_file.csv"
    with pytest.raises(FileNotFoundError):
        risk_obj.load_annotation_csv(
            filepath=annotation_file,
            network=dummy_network,
            min_nodes_per_term=1,
            max_nodes_per_term=1000,
        )


def test_load_annotation_csv(risk_obj, cytoscape_network, data_path):
    """
    Test loading a CSV annotation file and associating it with a network.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        cytoscape_network: The network object to which annotation will be applied.
        data_path: The base path to the directory containing the annotation files.
    """
    annotation_file = data_path / "csv" / "annotation" / "go_biological_process.csv"
    annotation = risk_obj.load_annotation_csv(
        filepath=str(annotation_file),
        network=cytoscape_network,
        min_nodes_per_term=1,
        max_nodes_per_term=1000,
    )

    assert annotation is not None
    assert len(annotation) > 0  # Check that annotation is loaded.


def test_csv_annotation_structure(risk_obj, cytoscape_network, data_path):
    """
    Test that loaded CSV annotation have the correct structure.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        cytoscape_network: The network object to which annotation will be applied.
        data_path: The base path to the directory containing the annotation files.
    """
    annotation_file = data_path / "csv" / "annotation" / "go_biological_process.csv"
    annotation = risk_obj.load_annotation_csv(
        filepath=str(annotation_file),
        network=cytoscape_network,
        min_nodes_per_term=1,
        max_nodes_per_term=1000,
    )

    assert isinstance(annotation, dict), "Annotation should be a dictionary"
    assert "matrix" in annotation, "Key 'matrix' missing in annotation"
    assert "ordered_annotation" in annotation, "Key 'ordered_annotation' missing in annotation"
    assert "ordered_nodes" in annotation, "Key 'ordered_nodes' missing in annotation"
    assert isinstance(annotation["matrix"], csr_matrix), "'matrix' should be a sparse matrix"
    assert isinstance(
        annotation["ordered_annotation"], tuple
    ), "'ordered_annotation' should be a tuple"
    assert isinstance(annotation["ordered_nodes"], tuple), "'ordered_nodes' should be a tuple"


def test_load_annotation_dict(risk_obj, dummy_network, dummy_annotation_dict):
    """
    Test loading annotation from a dictionary and associating them with a network.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        dummy_network: The network object to which annotation will be applied.
        dummy_annotation_dict: A dictionary containing annotation.
    """
    annotation = risk_obj.load_annotation_dict(
        content=dummy_annotation_dict,
        network=dummy_network,
        min_nodes_per_term=1,
        max_nodes_per_term=1000,
    )

    assert annotation is not None
    assert len(annotation) > 0  # Check that annotation is loaded.


def test_dict_annotation_structure(risk_obj, dummy_network, dummy_annotation_dict):
    """
    Test the structure of dictionary-loaded annotation.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        dummy_network: The network object to which annotation will be applied.
        dummy_annotation_dict: A dictionary containing annotation.
    """
    annotation = risk_obj.load_annotation_dict(
        content=dummy_annotation_dict,
        network=dummy_network,
        min_nodes_per_term=1,
        max_nodes_per_term=1000,
    )

    assert isinstance(annotation, dict), "Annotation should be a dictionary"
    assert "matrix" in annotation, "Key 'matrix' missing in annotation"
    assert "ordered_annotation" in annotation, "Key 'ordered_annotation' missing in annotation"
    assert "ordered_nodes" in annotation, "Key 'ordered_nodes' missing in annotation"
    assert isinstance(annotation["matrix"], csr_matrix), "'matrix' should be a sparse matrix"
    assert isinstance(
        annotation["ordered_annotation"], tuple
    ), "'ordered_annotation' should be a tuple"
    assert isinstance(annotation["ordered_nodes"], tuple), "'ordered_nodes' should be a tuple"


def test_load_annotation_json(risk_obj, cytoscape_network, data_path):
    """
    Test loading a JSON annotation file and associating it with a network.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        cytoscape_network: The network object to which annotation will be applied.
        data_path: The base path to the directory containing the annotation files.
    """
    annotation_file = data_path / "json" / "annotation" / "go_biological_process.json"
    annotation = risk_obj.load_annotation_json(
        filepath=str(annotation_file),
        network=cytoscape_network,
        min_nodes_per_term=1,
        max_nodes_per_term=1000,
    )

    assert annotation is not None
    assert len(annotation) > 0  # Check that annotation is loaded.


def test_json_annotation_structure(risk_obj, cytoscape_network, data_path):
    """
    Test the structure of JSON-loaded annotation.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        cytoscape_network: The network object to which annotation will be applied.
        data_path: The base path to the directory containing the annotation files.
    """
    annotation_file = data_path / "json" / "annotation" / "go_biological_process.json"
    annotation = risk_obj.load_annotation_json(
        filepath=str(annotation_file),
        network=cytoscape_network,
        min_nodes_per_term=1,
        max_nodes_per_term=1000,
    )

    assert isinstance(annotation, dict), "Annotation should be a dictionary"
    assert "matrix" in annotation, "Key 'matrix' missing in annotation"
    assert "ordered_annotation" in annotation, "Key 'ordered_annotation' missing in annotation"
    assert "ordered_nodes" in annotation, "Key 'ordered_nodes' missing in annotation"
    assert isinstance(annotation["matrix"], csr_matrix), "'matrix' should be a sparse matrix"
    assert isinstance(
        annotation["ordered_annotation"], tuple
    ), "'ordered_annotation' should be a tuple"
    assert isinstance(annotation["ordered_nodes"], tuple), "'ordered_nodes' should be a tuple"


def test_load_annotation_tsv(risk_obj, cytoscape_network, data_path):
    """
    Test loading a TSV annotation file and associating it with a network.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        cytoscape_network: The network object to which annotation will be applied.
        data_path: The base path to the directory containing the annotation files.
    """
    annotation_file = data_path / "tsv" / "annotation" / "go_biological_process.tsv"
    annotation = risk_obj.load_annotation_tsv(
        filepath=str(annotation_file),
        network=cytoscape_network,
        min_nodes_per_term=1,
        max_nodes_per_term=1000,
    )

    assert annotation is not None
    assert len(annotation) > 0  # Check that annotation is loaded.


def test_tsv_annotation_structure(risk_obj, cytoscape_network, data_path):
    """
    Test the structure of TSV-loaded annotation.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        cytoscape_network: The network object to which annotation will be applied.
        data_path: The base path to the directory containing the annotation files.
    """
    annotation_file = data_path / "tsv" / "annotation" / "go_biological_process.tsv"
    annotation = risk_obj.load_annotation_tsv(
        filepath=str(annotation_file),
        network=cytoscape_network,
        min_nodes_per_term=1,
        max_nodes_per_term=1000,
    )

    assert isinstance(annotation, dict), "Annotation should be a dictionary"
    assert "matrix" in annotation, "Key 'matrix' missing in annotation"
    assert "ordered_annotation" in annotation, "Key 'ordered_annotation' missing in annotation"
    assert "ordered_nodes" in annotation, "Key 'ordered_nodes' missing in annotation"
    assert isinstance(annotation["matrix"], csr_matrix), "'matrix' should be a sparse matrix"
    assert isinstance(
        annotation["ordered_annotation"], tuple
    ), "'ordered_annotation' should be a tuple"
    assert isinstance(annotation["ordered_nodes"], tuple), "'ordered_nodes' should be a tuple"


def test_load_annotation_excel(risk_obj, cytoscape_network, data_path):
    """
    Test loading an Excel annotation file and associating it with a network.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        cytoscape_network: The network object to which annotation will be applied.
        data_path: The base path to the directory containing the annotation files.
    """
    annotation_file = data_path / "excel" / "annotation" / "go_biological_process.xlsx"
    annotation = risk_obj.load_annotation_excel(
        filepath=str(annotation_file),
        network=cytoscape_network,
        min_nodes_per_term=1,
        max_nodes_per_term=1000,
    )

    assert annotation is not None
    assert len(annotation) > 0  # Check that annotation is loaded.


def test_excel_annotation_structure(risk_obj, cytoscape_network, data_path):
    """
    Test the structure of Excel-loaded annotation.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        cytoscape_network: The network object to which annotation will be applied.
        data_path: The base path to the directory containing the annotation files.
    """
    annotation_file = data_path / "excel" / "annotation" / "go_biological_process.xlsx"
    annotation = risk_obj.load_annotation_excel(
        filepath=str(annotation_file),
        network=cytoscape_network,
        min_nodes_per_term=1,
        max_nodes_per_term=1000,
    )

    assert isinstance(annotation, dict), "Annotation should be a dictionary"
    assert "matrix" in annotation, "Key 'matrix' missing in annotation"
    assert "ordered_annotation" in annotation, "Key 'ordered_annotation' missing in annotation"
    assert "ordered_nodes" in annotation, "Key 'ordered_nodes' missing in annotation"
    assert isinstance(annotation["matrix"], csr_matrix), "'matrix' should be a sparse matrix"
    assert isinstance(
        annotation["ordered_annotation"], tuple
    ), "'ordered_annotation' should be a tuple"
    assert isinstance(annotation["ordered_nodes"], tuple), "'ordered_nodes' should be a tuple"


def test_combined_annotation(risk_obj, cytoscape_network, data_path):
    """
    Test combining annotations from multiple sources.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        cytoscape_network: The network object to which annotation will be applied.
        data_path: The base path to the directory containing the annotation files.
    """
    csv_file = data_path / "csv" / "annotation" / "go_biological_process.csv"
    json_file = data_path / "json" / "annotation" / "go_biological_process.json"
    csv_annotation = risk_obj.load_annotation_csv(
        filepath=str(csv_file),
        network=cytoscape_network,
        min_nodes_per_term=1,
        max_nodes_per_term=1000,
    )
    json_annotation = risk_obj.load_annotation_json(
        filepath=str(json_file),
        network=cytoscape_network,
        min_nodes_per_term=1,
        max_nodes_per_term=1000,
    )
    # Combine the components of the annotations
    combined_annotation = {
        "matrix": vstack(
            (csv_annotation["matrix"], json_annotation["matrix"])
        ),  # Use vstack for sparse matrices
        "ordered_annotation": csv_annotation["ordered_annotation"]
        + json_annotation["ordered_annotation"],
        "ordered_nodes": csv_annotation["ordered_nodes"] + json_annotation["ordered_nodes"],
    }

    # Validate the combined annotation
    assert (
        combined_annotation["matrix"].shape[0]
        == csv_annotation["matrix"].shape[0] + json_annotation["matrix"].shape[0]
    )
    assert len(combined_annotation["ordered_annotation"]) == len(
        csv_annotation["ordered_annotation"]
    ) + len(json_annotation["ordered_annotation"])
    assert len(combined_annotation["ordered_nodes"]) == len(csv_annotation["ordered_nodes"]) + len(
        json_annotation["ordered_nodes"]
    )


def test_min_max_nodes_per_term(risk_obj, cytoscape_network, data_path):
    """
    Test that loaded annotation respects min and max node limits per term.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        cytoscape_network: The network object to which annotation will be applied.
        data_path: The base path to the directory containing the annotation files.
    """
    annotation_file = data_path / "json" / "annotation" / "go_biological_process.json"
    min_nodes = 2
    max_nodes = 100
    # Load annotation with filtering
    annotation = risk_obj.load_annotation_json(
        filepath=str(annotation_file),
        network=cytoscape_network,
        min_nodes_per_term=min_nodes,
        max_nodes_per_term=max_nodes,
    )
    # Extract the mapping of term to genes from the raw JSON input
    with open(annotation_file, "r") as f:
        raw_dict = json.load(f)

    filtered_terms = annotation["ordered_annotation"]
    for term in filtered_terms:
        gene_count = len(raw_dict[term])
        assert gene_count >= min_nodes, f"Term {term} has too few genes: {gene_count}"
        assert gene_count <= max_nodes, f"Term {term} has too many genes: {gene_count}"


def test_get_weighted_description_skips_stopwords_but_keeps_other_words():
    """
    Test that stopwords are matched case-insensitively and nothing else is dropped, while the
    casing of the remaining words is kept.
    """
    description = get_weighted_description(
        pd.Series(["Into RNA metabolic process", "Involved in RNA splicing via spliceosome"]),
        pd.Series([1.0, 1.0]),
        max_words=None,
    )

    assert set(description.split()) == {
        "RNA",
        "metabolic",
        "process",
        "Involved",
        "splicing",
        "via",
        "spliceosome",
    }


def test_get_weighted_description_lists_each_word_once_without_merging_lookalikes():
    """
    Test that words with the same letters stay apart and no word is listed twice.
    """
    description = get_weighted_description(
        pd.Series(["tea eat ate", "tea eat"]), pd.Series([1.0, 2.0])
    )

    assert sorted(description.split()) == ["ate", "eat", "tea"]


def test_get_weighted_description_limits_words_by_weight_and_none_removes_the_limit():
    """
    Test that max_words keeps the heaviest words, and None keeps every word.
    """
    phrases = pd.Series(["alpha beta gamma delta epsilon zeta eta theta"] * 2 + ["alpha beta"])
    scores = pd.Series([1.0, 1.0, 1.0])

    assert get_weighted_description(phrases, scores).split() == [
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "zeta",
    ]
    assert get_weighted_description(phrases, scores, max_words=2) == "alpha beta"
    assert len(get_weighted_description(phrases, scores, max_words=None).split()) == 8


def _synthetic_terms():
    """
    Build a 60-term library where most terms start with the shared words "regulation of".

    Returns:
        list: The synthetic annotation terms.
    """
    fillers = [f"regulation of filler{i}" for i in range(54)]
    return fillers + [
        "regulation of ribosome biogenesis assembly",
        "regulation of peroxisome organization",
        "regulation of telomere maintenance",
        "regulation of kinetochore assembly",
        "regulation of autophagy initiation",
        "regulation of glycolysis",
    ]


def test_get_weighted_description_without_rarity_weighs_words_by_frequency():
    """
    Test that, without word rarity, the description is the weighted summary of all the words.
    """
    description = get_weighted_description(
        pd.Series(
            [
                "Into RNA metabolic process",
                "RNA splicing via spliceosome",
                "regulation of RNA splicing",
            ]
        ),
        pd.Series([1.0, 3.0, 2.0]),
    )

    assert description == "RNA splicing via spliceosome regulation metabolic"


def test_get_weighted_description_ranks_shared_words_behind_specific_ones():
    """
    Test that, with word rarity, a word shared by most terms is dropped while the specific words
    are kept.
    """
    phrases = pd.Series(
        [
            "regulation of ribosome biogenesis",
            "regulation of telomere maintenance",
            "regulation of peroxisome organization",
            "regulation of kinetochore assembly",
        ]
    )
    scores = pd.Series([1.0, 2.0, 3.0, 4.0])
    word_rarity = get_word_rarity(_synthetic_terms())

    unweighted = get_weighted_description(phrases, scores)
    weighted = get_weighted_description(phrases, scores, word_rarity)

    assert unweighted.split()[0] == "regulation"
    assert "regulation" not in weighted.split()
    assert len(weighted.split()) == 6


def test_get_weighted_description_orders_words_by_the_best_term():
    """
    Test that, with word rarity, words are written in the order of the phrase that contains the
    most of them.
    """
    phrases = pd.Series(
        ["regulation of peroxisome organization", "regulation of ribosome biogenesis assembly"]
    )
    scores = pd.Series([5.0, 1.0])
    word_rarity = get_word_rarity(_synthetic_terms())

    description = get_weighted_description(phrases, scores, word_rarity)

    assert description == "ribosome biogenesis assembly peroxisome organization"


def test_get_weighted_description_ignores_rarity_for_a_small_library():
    """
    Test that a library with fewer than 30 terms has no rarity and keeps the unweighted description.
    """
    phrases = pd.Series(
        ["regulation of peroxisome organization", "regulation of ribosome assembly"]
    )
    scores = pd.Series([5.0, 1.0])
    word_rarity = get_word_rarity(_synthetic_terms()[:10])

    assert word_rarity == {}
    assert get_weighted_description(phrases, scores, word_rarity) == get_weighted_description(
        phrases, scores
    )


def test_load_annotation_dict_default_term_sizes(risk_obj, dummy_network):
    """
    Test that by default a term needs two network nodes and has no upper size limit.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        dummy_network: The network the annotation is matched to.
    """
    labels = [data["label"] for _, data in dummy_network.nodes(data=True)]
    content = {"single": labels[:1], "pair": labels[:2], "all": labels}

    annotation = risk_obj.load_annotation_dict(network=dummy_network, content=content)

    assert annotation["ordered_annotation"] == ("pair", "all")


def test_load_annotation_dict_counts_a_repeated_member_once(risk_obj, dummy_network):
    """
    Test that a node listed twice in a term counts as one member.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        dummy_network: The network the annotation is matched to.
    """
    first, second = [data["label"] for _, data in dummy_network.nodes(data=True)][:2]
    content = {"repeated": [first, first], "pair": [first, second, second]}

    annotation = risk_obj.load_annotation_dict(network=dummy_network, content=content)

    assert annotation["ordered_annotation"] == ("pair",)
    assert annotation["matrix"].max() == 1


def test_load_annotation_csv_ignores_spaces_and_empty_cells(risk_obj, dummy_network, tmp_path):
    """
    Test that spaces around members are ignored and a term with an empty cell is skipped.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        dummy_network: The network the annotation is matched to.
        tmp_path: Temporary directory for the annotation file.
    """
    first, second = [data["label"] for _, data in dummy_network.nodes(data=True)][:2]
    filepath = tmp_path / "annotation.csv"
    filepath.write_text(f"label,nodes\nspaced, {first} ; {second};\nempty,\n")

    annotation = risk_obj.load_annotation_csv(network=dummy_network, filepath=str(filepath))

    assert annotation["ordered_annotation"] == ("spaced",)
    assert annotation["matrix"].sum() == 2


def _write_table(rows, path):
    """
    Write rows, the header first, as a CSV, TSV or Excel file chosen by the path's suffix.
    """
    if path.suffix == ".xlsx":
        pd.DataFrame(rows[1:], columns=rows[0]).to_excel(path, index=False)
    else:
        delimiter = "\t" if path.suffix == ".tsv" else ","
        path.write_text("".join(delimiter.join(row) + "\n" for row in rows))


@pytest.mark.parametrize("suffix", ["csv", "tsv", "xlsx"])
def test_load_annotation_table_unites_the_rows_of_a_term(risk_obj, dummy_network, tmp_path, suffix):
    """
    Test that a term listed on several rows holds the nodes of all of them.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        dummy_network: The network whose nodes the terms name.
        tmp_path: Directory for the annotation file.
        suffix (str): File format of the annotation.
    """
    first, second = [str(dummy_network.nodes[node]["label"]) for node in list(dummy_network)[:2]]
    path = tmp_path / f"terms.{suffix}"
    _write_table([["label", "nodes"], ["term", first], ["term", second]], path)
    load = getattr(risk_obj, f"load_annotation_{'excel' if suffix == 'xlsx' else suffix}")

    annotation = load(network=dummy_network, filepath=str(path))

    assert list(annotation["ordered_annotation"]) == ["term"]
    assert annotation["matrix"].sum() == 2


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
def test_load_annotation_table_refuses_two_columns_of_one_name(
    risk_obj, dummy_network, tmp_path, suffix
):
    """
    Test that a table with two columns of the asked name is refused rather than read from the first.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        dummy_network: The network whose nodes the terms name.
        tmp_path: Directory for the annotation file.
        suffix (str): File format of the annotation.
    """
    path = tmp_path / f"terms.{suffix}"
    pd.DataFrame([["term", "A", "B"]], columns=["label", "nodes", "nodes"]).pipe(
        lambda table: (
            table.to_excel(path, index=False)
            if suffix == "xlsx"
            else table.to_csv(path, index=False)
        )
    )
    load = getattr(risk_obj, f"load_annotation_{'excel' if suffix == 'xlsx' else suffix}")

    with pytest.raises(ValueError, match="two columns named 'nodes'"):
        load(network=dummy_network, filepath=str(path))


def test_get_weighted_description_lists_a_word_once_whatever_its_case():
    """
    Test that words differing only in case are one word of a label.
    """
    description = get_weighted_description(
        pd.Series(["Nuclear export", "nuclear pore"]), pd.Series([2.0, 1.0])
    )

    assert sorted(word.lower() for word in description.split()) == ["export", "nuclear", "pore"]


def test_load_annotation_json_rejects_a_string_of_members(risk_obj, dummy_network, tmp_path):
    """
    Test that a single string is not split into one node per character.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        dummy_network: The network whose nodes the terms name.
        tmp_path: Directory for the annotation file.
    """
    dummy_network.nodes["n1"]["label"] = "A"
    dummy_network.nodes["n2"]["label"] = "B"
    path = tmp_path / "terms.json"
    path.write_text(json.dumps({"term": "AB"}))

    with pytest.raises(ValueError, match="Members of 'term'"):
        risk_obj.load_annotation_json(network=dummy_network, filepath=str(path))


@pytest.mark.parametrize("suffix", ["csv", "tsv", "xlsx"])
def test_load_annotation_table_preserves_numeric_term_names(
    risk_obj, dummy_network, tmp_path, suffix
):
    """
    Test that leading zeros distinguish otherwise identical term names.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        dummy_network: The network whose nodes the terms name.
        tmp_path: Directory for the annotation file.
        suffix (str): File format of the annotation.
    """
    path = tmp_path / f"terms.{suffix}"
    _write_table([["label", "nodes"], ["001", "n1"], ["1", "n2"]], path)
    load = getattr(risk_obj, f"load_annotation_{'excel' if suffix == 'xlsx' else suffix}")

    annotation = load(network=dummy_network, filepath=str(path), min_nodes_per_term=1)

    assert annotation["ordered_annotation"] == ("001", "1")
    assert annotation["matrix"].toarray().tolist() == [[1, 0], [0, 1]]


def test_load_annotation_rejects_duplicate_node_labels(risk_obj, dummy_network):
    """
    Test that two nodes cannot share a row in the annotation matrix.

    Args:
        risk_obj: The RISK object instance used for loading annotation.
        dummy_network: The network whose nodes the terms name.
    """
    dummy_network.nodes["n2"]["label"] = "n1"

    with pytest.raises(ValueError, match="unique node labels"):
        risk_obj.load_annotation_dict(
            network=dummy_network, content={"term": ["n1"]}, min_nodes_per_term=1
        )


def test_get_weighted_description_keeps_phrase_order_when_a_word_comes_in_two_cases():
    """
    Test that a word listed in its heaviest spelling keeps its place in the phrase that orders the label.
    """
    description = get_weighted_description(
        pd.Series(["nuclear pore nucleus", "Nuclear"]),
        pd.Series([1.0, 3.0]),
        word_rarity={"nuclear": 1.0, "Nuclear": 1.0, "pore": 1.0, "nucleus": 1.0},
    )

    assert description == "Nuclear pore nucleus"
