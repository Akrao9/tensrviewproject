"""The readers that belong to one library, a module for each, passed at `init` to read that library's specifics.

`olmo_core` holds OLMo-core's (`SkipStepAdamWReader`, `OlmoCoreAttentionReader`). This package imports none of its
modules, since a reader's base class comes from a module that imports torch: `import tensorquill.readers` loads no
library and no torch. A reader module imports no library either; it finds what it reads in `sys.modules`.
"""
