-- Configure read-only analyst role for PostgreSQL warehouse.
-- Executed by an administrative role after warehouse tables and views exist.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'analyst_readonly') THEN
        CREATE ROLE analyst_readonly LOGIN PASSWORD 'analyst_readonly_pass';
    END IF;
END
$$;

ALTER ROLE analyst_readonly SET statement_timeout = '5000ms';
ALTER ROLE analyst_readonly SET default_transaction_read_only = on;

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE CREATE ON SCHEMA public FROM analyst_readonly;

GRANT USAGE ON SCHEMA public TO analyst_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO analyst_readonly;

ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT ON TABLES TO analyst_readonly;
