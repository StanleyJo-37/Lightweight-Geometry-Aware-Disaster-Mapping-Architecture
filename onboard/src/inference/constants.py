NUM_CLASSES = 11

TASK_CONFIG: dict[str, tuple[bool, bool]] = {
  'vanilla':           (False, False),
  'additional-depth':  (True,  False),
  'additional-normal': (False, True),
  'additional-both':   (True,  True),
}