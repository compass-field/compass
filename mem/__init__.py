"""Reference task-field builders for the four real-world tasks.

Each ``*_ref.py`` module turns the per-layout decisions of compilation (target
order, object extents, goals) into a compiled task-field spec that
:meth:`compass.runtime.CompassRunner.from_field_spec` can execute. The
accompanying Markdown notes record the task judgment consulted during
compilation.
"""
