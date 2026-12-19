from typing import Literal

type DeviceType = Literal['cuda', 'cpu']
type AblationStudyType = Literal[
  'vanilla',
  'additional-depth',
  'additional-normal',
  'additional-both'
]
type ckpt = Literal['first-run', 'after-resume']