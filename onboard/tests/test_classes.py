from app.utils.classes import CLASS_IDS, NUM_CLASSES, SemanticClass, class_id


def test_ids_follow_the_dataset_order():
    assert class_id(SemanticClass.BACKGROUND) == 0
    assert class_id(SemanticClass.BUILDING_MINOR_DAMAGE) == 3
    assert class_id(SemanticClass.BUILDING_MAJOR_DAMAGE) == 4
    assert class_id(SemanticClass.BUILDING_TOTAL_DESTRUCTION) == 5
    assert class_id(SemanticClass.ROAD_BLOCKED) == 7
    assert class_id(SemanticClass.POOL) == 10


def test_eleven_classes_with_consecutive_ids():
    assert NUM_CLASSES == 11
    assert sorted(CLASS_IDS.values()) == list(range(11))

