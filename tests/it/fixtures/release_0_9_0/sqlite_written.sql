PRAGMA foreign_keys=OFF;
BEGIN TRANSACTION;
CREATE TABLE ducklake_inlined_data_tables (
    table_id INTEGER,
    table_name VARCHAR,
    schema_version INTEGER
);
INSERT INTO ducklake_inlined_data_tables VALUES(1,'ducklake_inlined_data_1_1',1);
CREATE TABLE ducklake_tag (
    object_id BIGINT,
    begin_snapshot BIGINT,
    end_snapshot BIGINT,
    key VARCHAR,
    value VARCHAR
);
CREATE TABLE ducklake_column_tag (
    table_id BIGINT,
    column_id BIGINT,
    begin_snapshot BIGINT,
    end_snapshot BIGINT,
    key VARCHAR,
    value VARCHAR
);
CREATE TABLE ducklake_metadata (
    key VARCHAR NOT NULL,
    value VARCHAR NOT NULL,
    scope VARCHAR,
    scope_id INTEGER
);
INSERT INTO ducklake_metadata VALUES('next_column_id','24',NULL,NULL);
INSERT INTO ducklake_metadata VALUES('next_partition_id','0',NULL,NULL);
INSERT INTO ducklake_metadata VALUES('next_sort_id','0',NULL,NULL);
INSERT INTO ducklake_metadata VALUES('data_path','{DATA_PATH}',NULL,NULL);
CREATE TABLE ducklake_snapshot (
    snapshot_id INTEGER PRIMARY KEY,
    snapshot_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    schema_version INTEGER NOT NULL DEFAULT 0
);
INSERT INTO ducklake_snapshot VALUES(1,'2026-11-30 13:59:19',1);
INSERT INTO ducklake_snapshot VALUES(2,'2026-11-30 13:59:19',1);
INSERT INTO ducklake_snapshot VALUES(3,'2026-11-30 13:59:19',2);
INSERT INTO ducklake_snapshot VALUES(4,'2026-11-30 13:59:19',2);
INSERT INTO ducklake_snapshot VALUES(5,'2026-11-30 13:59:19',2);
INSERT INTO ducklake_snapshot VALUES(6,'2026-11-30 13:59:19',2);
INSERT INTO ducklake_snapshot VALUES(7,'2026-11-30 13:59:19',2);
INSERT INTO ducklake_snapshot VALUES(8,'2026-11-30 13:59:19',2);
CREATE TABLE ducklake_schema_versions (
    begin_snapshot INTEGER NOT NULL,
    schema_version INTEGER NOT NULL,
    table_id INTEGER NOT NULL,
    UNIQUE (table_id, begin_snapshot)
);
INSERT INTO ducklake_schema_versions VALUES(1,1,1);
INSERT INTO ducklake_schema_versions VALUES(3,2,2);
CREATE TABLE ducklake_schema (
    schema_id INTEGER PRIMARY KEY,
    schema_name VARCHAR NOT NULL,
    path VARCHAR NOT NULL DEFAULT '',
    path_is_relative BOOLEAN NOT NULL DEFAULT 1,
    begin_snapshot INTEGER NOT NULL,
    end_snapshot INTEGER
);
INSERT INTO ducklake_schema VALUES(1,'main','main/',1,1,NULL);
CREATE TABLE ducklake_table (
    table_id INTEGER PRIMARY KEY,
    schema_id INTEGER NOT NULL,
    table_name VARCHAR NOT NULL,
    path VARCHAR NOT NULL DEFAULT '',
    path_is_relative BOOLEAN NOT NULL DEFAULT 1,
    begin_snapshot INTEGER NOT NULL,
    end_snapshot INTEGER
);
INSERT INTO ducklake_table VALUES(1,1,'inlined','inlined/',1,1,NULL);
INSERT INTO ducklake_table VALUES(2,1,'filed','filed/',1,3,NULL);
CREATE TABLE ducklake_view (
    view_id BIGINT,
    view_uuid UUID,
    begin_snapshot BIGINT,
    end_snapshot BIGINT,
    schema_id BIGINT,
    view_name VARCHAR,
    dialect VARCHAR,
    sql VARCHAR,
    column_aliases VARCHAR
);
CREATE TABLE ducklake_column (
    column_id BIGINT,
    begin_snapshot BIGINT,
    end_snapshot BIGINT,
    table_id BIGINT,
    column_order BIGINT,
    column_name VARCHAR,
    column_type VARCHAR,
    initial_default VARCHAR,
    default_value VARCHAR,
    nulls_allowed BOOLEAN,
    parent_column BIGINT,
    default_value_type VARCHAR,
    default_value_dialect VARCHAR
);
INSERT INTO ducklake_column VALUES(1,1,NULL,1,0,'id','int32',NULL,NULL,1,NULL,NULL,NULL);
INSERT INTO ducklake_column VALUES(2,1,NULL,1,1,'at','timestamptz',NULL,NULL,1,NULL,NULL,NULL);
INSERT INTO ducklake_column VALUES(3,1,NULL,1,2,'ratio','float32',NULL,NULL,1,NULL,NULL,NULL);
INSERT INTO ducklake_column VALUES(4,1,NULL,1,3,'name','varchar',NULL,NULL,1,NULL,NULL,NULL);
INSERT INTO ducklake_column VALUES(9,3,NULL,2,0,'id','int32',NULL,NULL,1,NULL,NULL,NULL);
INSERT INTO ducklake_column VALUES(10,3,NULL,2,1,'at','timestamptz',NULL,NULL,1,NULL,NULL,NULL);
INSERT INTO ducklake_column VALUES(11,3,NULL,2,2,'ratio','float32',NULL,NULL,1,NULL,NULL,NULL);
INSERT INTO ducklake_column VALUES(12,3,NULL,2,3,'name','varchar',NULL,NULL,1,NULL,NULL,NULL);
CREATE TABLE ducklake_data_file (
    data_file_id INTEGER PRIMARY KEY,
    table_id INTEGER NOT NULL,
    path VARCHAR NOT NULL,
    path_is_relative BOOLEAN NOT NULL DEFAULT 1,
    file_size_bytes INTEGER NOT NULL,
    footer_size INTEGER,
    encryption_key VARCHAR,
    record_count INTEGER,
    row_id_start INTEGER,
    mapping_id INTEGER,
    begin_snapshot INTEGER NOT NULL,
    end_snapshot INTEGER,
    partial_max INTEGER,
    -- References ducklake_partition_info.partition_id: the partition spec this
    -- file was written under. NULL for files of an unpartitioned table.
    partition_id INTEGER
);
INSERT INTO ducklake_data_file VALUES(1,2,'96ba735e-cc7f-4f29-9456-3f0159e5b796.parquet',1,1543,1229,NULL,2,0,NULL,3,NULL,NULL,NULL);
INSERT INTO ducklake_data_file VALUES(2,2,'5859c97f-4903-4ab7-9e2a-a61bc9a27663.parquet',1,1558,1229,NULL,3,2,NULL,4,NULL,NULL,NULL);
INSERT INTO ducklake_data_file VALUES(3,2,'7238fd6d-edfb-43bc-aa7f-61e9ae9c2bd0.parquet',1,1969,1581,NULL,1,5,NULL,7,NULL,NULL,NULL);
INSERT INTO ducklake_data_file VALUES(4,1,'01450d70-6a86-4daf-b06c-5bf21561344a.parquet',1,1532,1231,NULL,1,4,NULL,8,NULL,NULL,NULL);
CREATE TABLE ducklake_snapshot_changes (
    snapshot_id INTEGER PRIMARY KEY,
    changes_made VARCHAR,
    author VARCHAR,
    commit_message VARCHAR,
    commit_extra_info VARCHAR
);
INSERT INTO ducklake_snapshot_changes VALUES(1,'created_schema:"main",created_table:"main"."inlined",inlined_insert:1',NULL,NULL,NULL);
INSERT INTO ducklake_snapshot_changes VALUES(2,'inlined_insert:1',NULL,NULL,NULL);
INSERT INTO ducklake_snapshot_changes VALUES(3,'created_table:"main"."filed",inserted_into_table:2',NULL,NULL,NULL);
INSERT INTO ducklake_snapshot_changes VALUES(4,'inserted_into_table:2',NULL,NULL,NULL);
INSERT INTO ducklake_snapshot_changes VALUES(5,'inlined_delete:1',NULL,NULL,NULL);
INSERT INTO ducklake_snapshot_changes VALUES(6,'deleted_from_table:2',NULL,NULL,NULL);
INSERT INTO ducklake_snapshot_changes VALUES(7,'deleted_from_table:2,inserted_into_table:2',NULL,NULL,NULL);
INSERT INTO ducklake_snapshot_changes VALUES(8,'inserted_into_table:1',NULL,NULL,NULL);
CREATE TABLE ducklake_table_stats (
    table_id INTEGER PRIMARY KEY,
    record_count INTEGER NOT NULL DEFAULT 0,
    next_row_id INTEGER NOT NULL DEFAULT 0,
    file_size_bytes INTEGER NOT NULL DEFAULT 0
);
INSERT INTO ducklake_table_stats VALUES(1,5,5,1532);
INSERT INTO ducklake_table_stats VALUES(2,6,6,5070);
CREATE TABLE ducklake_file_column_stats (
    data_file_id INTEGER NOT NULL,
    table_id INTEGER NOT NULL,
    column_id INTEGER NOT NULL,
    column_size_bytes INTEGER,
    value_count INTEGER,
    null_count INTEGER,
    min_value VARCHAR,
    max_value VARCHAR,
    contains_nan BOOLEAN,
    extra_stats VARCHAR
);
INSERT INTO ducklake_file_column_stats VALUES(1,2,9,34,2,0,'5','6',NULL,NULL);
INSERT INTO ducklake_file_column_stats VALUES(1,2,10,43,2,0,'2020-01-01 00:00:05.000005+00','2020-01-01 00:00:06.000006+00',NULL,NULL);
INSERT INTO ducklake_file_column_stats VALUES(1,2,11,32,2,0,'5.1','6.1',0,NULL);
INSERT INTO ducklake_file_column_stats VALUES(1,2,12,36,1,1,'n5','n5',NULL,NULL);
INSERT INTO ducklake_file_column_stats VALUES(2,2,9,34,3,0,'7','9',NULL,NULL);
INSERT INTO ducklake_file_column_stats VALUES(2,2,10,43,3,0,'2020-01-01 00:00:07.000007+00','2020-01-01 00:00:09.000009+00',NULL,NULL);
INSERT INTO ducklake_file_column_stats VALUES(2,2,11,36,3,0,'7.1','9.1',0,NULL);
INSERT INTO ducklake_file_column_stats VALUES(2,2,12,47,2,1,'n7','n8',NULL,NULL);
INSERT INTO ducklake_file_column_stats VALUES(3,2,9,29,1,0,'5','5',NULL,NULL);
INSERT INTO ducklake_file_column_stats VALUES(3,2,10,36,1,0,'2020-01-01 00:00:05.000005+00','2020-01-01 00:00:05.000005+00',NULL,NULL);
INSERT INTO ducklake_file_column_stats VALUES(3,2,11,28,1,0,'5.1','5.1',0,NULL);
INSERT INTO ducklake_file_column_stats VALUES(3,2,12,41,1,0,'updated','updated',NULL,NULL);
INSERT INTO ducklake_file_column_stats VALUES(4,1,1,29,1,0,'10','10',NULL,NULL);
INSERT INTO ducklake_file_column_stats VALUES(4,1,2,36,1,0,'2021-01-01 00:00:00.5+00','2021-01-01 00:00:00.5+00',NULL,NULL);
INSERT INTO ducklake_file_column_stats VALUES(4,1,3,28,1,0,'2.5','2.5',0,NULL);
INSERT INTO ducklake_file_column_stats VALUES(4,1,4,37,1,0,'ten','ten',NULL,NULL);
CREATE TABLE ducklake_table_column_stats (
    table_id INTEGER NOT NULL,
    column_id INTEGER NOT NULL,
    contains_null BOOLEAN,
    contains_nan BOOLEAN,
    min_value VARCHAR,
    max_value VARCHAR,
    extra_stats VARCHAR
);
INSERT INTO ducklake_table_column_stats VALUES(2,9,0,NULL,'5','9',NULL);
INSERT INTO ducklake_table_column_stats VALUES(2,10,0,NULL,'2020-01-01 00:00:05.000005+00','2020-01-01 00:00:09.000009+00',NULL);
INSERT INTO ducklake_table_column_stats VALUES(2,11,0,0,'5.1','9.1',NULL);
INSERT INTO ducklake_table_column_stats VALUES(2,12,1,NULL,'n5','updated',NULL);
INSERT INTO ducklake_table_column_stats VALUES(1,1,0,NULL,'10','10',NULL);
INSERT INTO ducklake_table_column_stats VALUES(1,2,0,NULL,'2021-01-01 00:00:00.5+00','2021-01-01 00:00:00.5+00',NULL);
INSERT INTO ducklake_table_column_stats VALUES(1,3,0,0,'2.5','2.5',NULL);
INSERT INTO ducklake_table_column_stats VALUES(1,4,0,NULL,'ten','ten',NULL);
CREATE TABLE ducklake_delete_file (
    delete_file_id INTEGER PRIMARY KEY,
    data_file_id INTEGER NOT NULL,
    table_id INTEGER NOT NULL,
    path VARCHAR NOT NULL,
    path_is_relative BOOLEAN NOT NULL DEFAULT 1,
    file_size_bytes INTEGER NOT NULL,
    footer_size INTEGER,
    encryption_key VARCHAR,
    delete_count INTEGER,
    begin_snapshot INTEGER NOT NULL,
    end_snapshot INTEGER,
    -- Max embedded per-row snapshot of a cumulative delete file (current
    -- DuckLake spec). This crate's writer emits per-snapshot delete files and
    -- leaves it NULL; readers use it to window cumulative files by row.
    partial_max INTEGER
);
INSERT INTO ducklake_delete_file VALUES(1,2,2,'610f036f-6963-47aa-8953-55dbfae32956.parquet',1,1143,836,NULL,1,6,NULL,NULL);
INSERT INTO ducklake_delete_file VALUES(2,1,2,'10acc8ca-146f-46ad-adbb-095768d8a792.parquet',1,1143,836,NULL,1,7,NULL,NULL);
CREATE TABLE ducklake_files_scheduled_for_deletion (
    data_file_id INTEGER NOT NULL,
    path VARCHAR NOT NULL,
    path_is_relative BOOLEAN NOT NULL DEFAULT 1,
    schedule_start TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE ducklake_partition_info (
    partition_id INTEGER NOT NULL,
    table_id INTEGER NOT NULL,
    begin_snapshot INTEGER NOT NULL,
    end_snapshot INTEGER
);
CREATE TABLE ducklake_partition_column (
    partition_id INTEGER NOT NULL,
    table_id INTEGER NOT NULL,
    partition_key_index INTEGER NOT NULL,
    column_id INTEGER NOT NULL,
    transform VARCHAR NOT NULL
);
CREATE TABLE ducklake_file_partition_value (
    data_file_id INTEGER NOT NULL,
    table_id INTEGER NOT NULL,
    partition_key_index INTEGER NOT NULL,
    partition_value VARCHAR
);
CREATE TABLE ducklake_sort_info (
    sort_id INTEGER NOT NULL,
    table_id INTEGER NOT NULL,
    begin_snapshot INTEGER NOT NULL,
    end_snapshot INTEGER
);
CREATE TABLE ducklake_sort_expression (
    sort_id INTEGER NOT NULL,
    table_id INTEGER NOT NULL,
    sort_key_index INTEGER NOT NULL,
    expression VARCHAR NOT NULL,
    dialect VARCHAR NOT NULL,
    sort_direction VARCHAR NOT NULL,
    null_order VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS "ducklake_inlined_data_1_1" (row_id BIGINT, begin_snapshot BIGINT, end_snapshot BIGINT, "id" BIGINT, "at" VARCHAR, "ratio" DOUBLE, "name" VARCHAR);
INSERT INTO ducklake_inlined_data_1_1 VALUES(0,1,NULL,1,'2020-01-01T00:00:01.000001Z',1.100000023841857911,'n1');
INSERT INTO ducklake_inlined_data_1_1 VALUES(1,1,5,2,'2020-01-01T00:00:02.000002Z',2.099999904632568359,'n2');
INSERT INTO ducklake_inlined_data_1_1 VALUES(2,1,NULL,3,'2020-01-01T00:00:03.000003Z',3.099999904632568359,NULL);
INSERT INTO ducklake_inlined_data_1_1 VALUES(3,2,NULL,4,'2020-01-01T00:00:04.000004Z',4.099999904632568359,'n4');
CREATE INDEX idx_file_partition_value_table_key
    ON ducklake_file_partition_value (table_id, partition_key_index);
COMMIT;
