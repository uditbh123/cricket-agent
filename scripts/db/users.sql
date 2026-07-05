-- Read-only user for the API (agent uses this)
CREATE USER cricket_readonly WITH PASSWORD 'cricket_readonly_pass';
GRANT CONNECT ON DATABASE cricket TO cricket_readonly;
GRANT USAGE ON SCHEMA public TO cricket_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO cricket_readonly;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT ON TABLES TO cricket_readonly;

-- Admin user for import scripts
-- cricket_user already exists (created by POSTGRES_USER in docker-compose)
GRANT USAGE, CREATE ON SCHEMA public TO cricket_user;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO cricket_user;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO cricket_user;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO cricket_user;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT USAGE ON SEQUENCES TO cricket_user;