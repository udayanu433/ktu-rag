from neo4j import GraphDatabase

from .config import (
    NEO4J_URI,
    NEO4J_USERNAME,
    NEO4J_PASSWORD,
    NEO4J_DATABASE
)


# --------------------------------------------------
# 1. Neo4j connection
# --------------------------------------------------

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
)


def verify_connection():
    """Check whether Neo4j is reachable."""
    driver.verify_connectivity()
    print("Connected to Neo4j successfully.")


def close_connection():
    """Close the Neo4j driver."""
    driver.close()


# --------------------------------------------------
# 2. Initialize graph schema
# --------------------------------------------------

def initialize_graph():
    """Create uniqueness constraints for graph nodes."""

    queries = [
        """
        CREATE CONSTRAINT document_id_unique IF NOT EXISTS
        FOR (d:Document)
        REQUIRE d.id IS UNIQUE
        """,
        """
        CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS
        FOR (c:Chunk)
        REQUIRE c.id IS UNIQUE
        """,
        """
        CREATE CONSTRAINT entity_key_unique IF NOT EXISTS
        FOR (e:Entity)
        REQUIRE e.key IS UNIQUE
        """
    ]

    with driver.session(database=NEO4J_DATABASE) as session:
        for query in queries:
            session.run(query)

    print("Graph schema initialized.")


# --------------------------------------------------
# 3. Store document and chunk
# --------------------------------------------------

def _write_document_chunk(tx, chunk_id, text, source, page):
    """Create or update a document and its chunk."""

    tx.run(
        """
        MERGE (d:Document {id: $source})
        SET d.filename = $source

        MERGE (c:Chunk {id: $chunk_id})
        SET c.text = $text,
            c.source = $source,
            c.page = $page

        MERGE (d)-[:HAS_CHUNK]->(c)
        """,
        chunk_id=chunk_id,
        text=text,
        source=source,
        page=page
    )


def _clear_chunk_graph(tx, chunk_id):
    """Remove old links, so re-indexing a chunk leaves nothing stale."""

    tx.run(
        "MATCH (:Entity)-[m:MENTIONED_IN]->(:Chunk {id: $chunk_id}) DELETE m",
        chunk_id=chunk_id
    )
    tx.run(
        "MATCH ()-[r:RELATED_TO {evidence_chunk_id: $chunk_id}]->() DELETE r",
        chunk_id=chunk_id
    )


# --------------------------------------------------
# 4. Store entities
# --------------------------------------------------

def _write_entities(tx, chunk_id, entities):
    """Create entities and connect them to their source chunk."""

    if not entities:
        return

    # A course first seen only by its code gets its title later.
    tx.run(
        """
        MATCH (c:Chunk {id: $chunk_id})

        UNWIND $entities AS entity

        MERGE (e:Entity {key: entity.key})
        ON CREATE SET
            e.name = entity.name,
            e.type = entity.type

        SET e += entity.properties
        SET e.name = CASE
            WHEN e.name = e.code THEN entity.name
            ELSE e.name
        END

        MERGE (e)-[:MENTIONED_IN]->(c)
        """,
        chunk_id=chunk_id,
        entities=entities
    )


# --------------------------------------------------
# 5. Store relationships
# --------------------------------------------------

def _write_relationships(tx, chunk_id, relationships):
    """
    Store relationships between entities.

    Relationship type is stored as a property instead
    of a dynamic Cypher relationship type.
    """

    if not relationships:
        return

    tx.run(
        """
        UNWIND $relationships AS rel

        MATCH (source:Entity {key: rel.source_key})
        MATCH (target:Entity {key: rel.target_key})

        MERGE (source)-[r:RELATED_TO {
            evidence_chunk_id: $chunk_id,
            relation: rel.relation
        }]->(target)

        SET r.evidence = rel.evidence,
            r.origin = rel.origin
        """,
        chunk_id=chunk_id,
        relationships=relationships
    )


# --------------------------------------------------
# 6. Main graph storage function
# --------------------------------------------------

def store_chunk_graph(
    chunk_id,
    text,
    source,
    page,
    entities,
    relationships
):
    """Store all graph information for one chunk in one transaction."""

    def write(tx):
        _write_document_chunk(tx, chunk_id, text, source, page)
        _clear_chunk_graph(tx, chunk_id)
        _write_entities(tx, chunk_id, entities)
        _write_relationships(tx, chunk_id, relationships)

    with driver.session(database=NEO4J_DATABASE) as session:
        session.execute_write(write)


# --------------------------------------------------
# 7. Retrieve chunks related to an entity
# --------------------------------------------------

def get_entity_chunks(entity_name, limit=10):

    query = """
    MATCH (e:Entity)
    WHERE toLower(e.name) = toLower($entity_name)
       OR e.code = toUpper(replace($entity_name, ' ', ''))

    MATCH (e)-[:MENTIONED_IN]->(c:Chunk)

    RETURN DISTINCT
        c.id AS chunk_id,
        c.text AS text,
        c.source AS source,
        c.page AS page

    LIMIT $limit
    """

    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run(
            query,
            entity_name=entity_name,
            limit=limit
        )

        return [record.data() for record in result]


# --------------------------------------------------
# 8. Retrieve prerequisites of a course
# --------------------------------------------------

def get_prerequisites(course_code):
    """Direct and indirect prerequisites of a course."""

    query = """
    MATCH (:Entity {key: $key})
          -[:RELATED_TO*1..6 {relation: 'HAS_PREREQUISITE'}]->(p:Entity)

    RETURN DISTINCT p.code AS code, p.name AS name
    """

    key = "COURSE:" + course_code.upper().replace(" ", "")

    with driver.session(database=NEO4J_DATABASE) as session:
        return [record.data() for record in session.run(query, key=key)]

# --------------------------------------------------
# 9. Helpers for ingest and hybrid retrieval
# --------------------------------------------------

def _read(query, **params):
    with driver.session(database=NEO4J_DATABASE) as session:
        return [record.data() for record in session.run(query, **params)]


def chunk_is_built(chunk_id, text):
    """True if this exact chunk was already extracted and stored."""
    return bool(_read(
        "MATCH (c:Chunk {id: $id}) WHERE c.text = $text RETURN c.id AS id",
        id=chunk_id, text=text
    ))


def list_entities():
    return _read(
        """
        MATCH (e:Entity)
        RETURN e.key AS key, e.name AS name, e.type AS type, e.code AS code,
               e.title AS title, e.number AS number,
               e.course_code AS course_code, e.credits AS credits
        """
    )


def get_module_keys(course_keys):
    rows = _read(
        """
        MATCH (c:Entity)-[:RELATED_TO {relation: 'HAS_MODULE'}]->(m:Entity)
        WHERE c.key IN $keys
        RETURN DISTINCT m.key AS key
        """,
        keys=course_keys
    )
    return [row["key"] for row in rows]


def get_facts(keys):
    """Relationships touching these entities, plus prerequisite chains."""
    fields = """
        RETURN s.key AS source_key, s.name AS source,
               r.relation AS relation,
               t.key AS target_key, t.name AS target,
               r.evidence_chunk_id AS chunk_id
    """
    direct = _read(
        """
        MATCH (s:Entity)-[r:RELATED_TO]->(t:Entity)
        WHERE s.key IN $keys OR t.key IN $keys
        """ + fields,
        keys=keys
    )
    chain = _read(
        """
        MATCH path = (start:Entity)
              -[:RELATED_TO*1..6 {relation: 'HAS_PREREQUISITE'}]->(:Entity)
        WHERE start.key IN $keys
        UNWIND relationships(path) AS r
        WITH DISTINCT r, startNode(r) AS s, endNode(r) AS t
        """ + fields,
        keys=keys
    )
    return chain + direct


def get_mention_chunk_ids(keys, limit=20):
    rows = _read(
        """
        MATCH (e:Entity)-[:MENTIONED_IN]->(c:Chunk)
        WHERE e.key IN $keys
        RETURN c.id AS id, count(DISTINCT e) AS hits
        ORDER BY hits DESC, id
        LIMIT $limit
        """,
        keys=keys, limit=limit
    )
    return [row["id"] for row in rows]


def get_chunks(chunk_ids):
    return _read(
        """
        MATCH (c:Chunk)
        WHERE c.id IN $ids
        RETURN c.id AS chunk_id, c.text AS text,
               c.source AS source, c.page AS page
        """,
        ids=chunk_ids
    )
