"""The kernel interfaces of each op family, and the call specs they take.

A kernel package imports the family's module: a kernel inherits one of its interfaces and
decides from the call spec whether it serves a call. Importing one imports no kernel and no
TileLang. Unless an interface's ``forward`` says otherwise, every tensor is on ``call.device``,
no input is written, and each output is a new tensor that shares no memory with an input.
"""
