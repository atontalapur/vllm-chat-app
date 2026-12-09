-- Corrections: the answer a failed trace should have had.
--
-- Training on the response in `traces` would teach the failure, so every
-- selected trace needs a corrected target before it can become an example.
-- This table holds that target and says where it came from.

CREATE TABLE corrections (
    -- One correction per trace. Not a foreign key constraint with cascade:
    -- nothing deletes traces, and a correction must never vanish silently.
    request_id   text PRIMARY KEY REFERENCES traces (request_id),

    -- The corrected assistant answer, used verbatim as the training target.
    target       text NOT NULL CHECK (length(target) > 0),

    -- Where the target came from. A new source is a new migration.
    --   bank     the hand-checked gold answer of a prompt-bank item
    --   teacher  a stronger model through a paid API (S3-9)
    source       text NOT NULL CHECK (source IN ('bank', 'teacher')),

    -- The bank or eval-schema item the target was checked against, e.g.
    -- wb-004-a. Null when there was nothing to check against.
    item_id      text,

    -- True only when the judge passed the target against the item's claims.
    -- Export takes verified rows and nothing else: a wrong correction is
    -- worse than a missing example.
    verified     boolean NOT NULL DEFAULT false,

    created_at   timestamptz NOT NULL DEFAULT now()
);

-- The curator writes corrections and may later mark one verified. It cannot
-- change a target once written or delete a row: a dataset built from this
-- table has to stay explainable.
GRANT SELECT, INSERT ON TABLE corrections TO curator;
GRANT UPDATE (verified) ON TABLE corrections TO curator;
