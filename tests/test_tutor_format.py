"""The tutor only exposes visuals and follow-ups grounded in course units."""

from study.tutor import related_topic, source_visual


def unit(ident, concepts, *, image=None, modality="text", locator=None):
    return {
        "id": ident,
        "source_id": "source",
        "text": ident,
        "concepts": concepts,
        "image": image,
        "modality": modality,
        "locator": locator or {"type": "page", "source_id": "source", "page": 1},
    }


def test_source_visual_uses_only_cited_units_and_prefers_diagram():
    page = unit("page", ["force"])
    diagram = unit("diagram", ["force"], image="page-2.png", modality="figure")
    frame = unit(
        "frame",
        ["force"],
        image="frame.jpg",
        modality="transcript",
        locator={"type": "video", "source_id": "source", "t0": 5, "t1": 15},
    )
    assert source_visual([page])["image_url"] == "/api/units/page/asset"
    assert source_visual([page, diagram])["image_url"] == "/api/units/diagram/image"
    assert source_visual([frame])["image_url"] == "/api/units/frame/image"
    assert source_visual([]) is None


def test_related_topic_has_course_evidence():
    force = unit("force-unit", ["force"])
    energy = unit("energy-unit", ["energy"])
    concepts = [
        {"id": "force", "name": "Force", "topic": "Mechanics", "prerequisites": []},
        {"id": "energy", "name": "Energy", "topic": "Mechanics", "prerequisites": []},
    ]
    suggestion = related_topic(concepts, [force, energy], [force])
    assert suggestion["name"] == "Energy"
    assert suggestion["citation"]["unit_id"] == "energy-unit"
    assert related_topic(concepts, [force], [force])["name"] == "Mechanics"
