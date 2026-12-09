-- Failure signals: explicit evidence that a request went badly.
--
-- traces holds what the model said. This table holds the reasons to doubt it
-- that the api can observe directly. Curation (S3-1) selects on these beside
-- the two signals it derives itself, low logprob and low judge score.
--
-- Written only by the api, off the request path, through the same queue as
-- traces. Read by curation and the failure-rate panel.

CREATE TABLE failure_signals (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    -- X-Request-ID of the request the signal is about. Not a foreign key on
    -- purpose: a 502 writes a signal and no trace, and a thumbs-down can
    -- arrive for a trace that was dropped. Curation joins and discards
    -- orphans it cannot use.
    request_id  text NOT NULL,

    -- A fixed list, so a typo in the api fails the insert and shows up on the
    -- write-failure counter. A new kind is a new migration.
    --   thumbs_down         the user rated the answer down (S1-7)
    --   upstream_error      the model server refused or could not be reached,
    --                       connect timeouts included; the user got a 502
    --   stream_interrupted  the connection dropped after tokens were sent
    --   truncated           generation ended on finish_reason "length"
    kind        text NOT NULL
        CHECK (kind IN ('thumbs_down', 'upstream_error',
                        'stream_interrupted', 'truncated')),

    -- Short free text for a human reading the row: the upstream status line,
    -- the chunk count before a drop. Never the conversation.
    detail      text,

    created_at  timestamptz NOT NULL DEFAULT now(),

    -- One signal of each kind per request. A double-clicked thumbs-down or a
    -- retried write is then a no-op under the writer's untargeted
    -- ON CONFLICT DO NOTHING, which is the only form an INSERT-only role may
    -- use (see 0002).
    UNIQUE (request_id, kind)
);

-- The failure-rate panel and curation both scan by time window.
CREATE INDEX failure_signals_created_at_idx ON failure_signals (created_at);

-- Same rule as traces: the serving path may add rows and nothing else. No
-- sequence grant is needed, an identity column's sequence is not checked
-- against the inserting role.
GRANT INSERT ON TABLE failure_signals TO api_writer;
