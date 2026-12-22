"""V2.2 hybrid retrieval over the V2.1 document ingestion. No generative model."""

SERIALIZER_VERSION = "1"
"""How elements become the text of a retrieval unit. A change needs a new value: it is part of
the index identity, so units and embeddings of different serialisations are never mixed."""

NORMALIZER_VERSION = "2"
"""How text is normalised for lexical search. Part of the index identity too."""
