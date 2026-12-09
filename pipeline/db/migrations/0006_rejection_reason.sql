-- Why curation rejected a trace.
--
-- curation_status says which stage turned a trace away (rejected_quality,
-- rejected_duplicate, rejected_contaminated). This says what that stage saw:
-- 'truncated', 'empty_response', the id of the eval item it resembled. The
-- funnel counts are rebuilt from it, and a rejection nobody can explain is
-- one nobody can tune.
ALTER TABLE traces ADD COLUMN rejection_reason text;

GRANT UPDATE (rejection_reason) ON TABLE traces TO curator;
