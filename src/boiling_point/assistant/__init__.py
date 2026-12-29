"""A boiling-point assistant for researchers, served over the Model Context
Protocol (MCP).

Every number it returns comes from code with its provenance: a measured value
with its source, or a model estimate with a 90% prediction interval, only for
molecules inside the domain where the project showed the interval holds
(ASSISTANT.md). Modules:

- domain: the validated-domain check (the gate);
- modelling: builds a model with the 3 fold models CV+ needs (Steps 2a, 2b, 7);
- predictor: point estimate, 90% interval and P(boiling point in a range);
- measured: the measured-value index (literature labels, NIST lookups);
- resolve: names, SMILES, InChI and InChIKeys to structures;
- search: compounds whose boiling point lies in a range;
- server: the MCP server (needs the optional `assistant` extra).
"""
