//! Writes the catalog the 0.9.0 release produces for a small history, for the
//! format-migration tests of later releases.
//! Usage: make_fixture <dir>   (creates <dir>/catalog.sqlite and <dir>/data/)
use std::sync::Arc;

use arrow::array::{Float32Array, Int32Array, RecordBatch, StringArray, TimestampMicrosecondArray};
use arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use datafusion::prelude::*;
use datafusion_ducklake::{
    DuckLakeCatalog, DuckLakeTableWriter, DuckLakeWriteOptions, MetadataWriter,
    SqliteMetadataProvider, SqliteMetadataWriter,
};
use object_store::local::LocalFileSystem;

fn batch(ids: Vec<i32>) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        Field::new("at", DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())), true),
        Field::new("ratio", DataType::Float32, true),
        Field::new("name", DataType::Utf8, true),
    ]));
    let at = ids.iter().map(|id| 1_577_836_800_000_000 + i64::from(*id) * 1_000_001).collect::<Vec<_>>();
    let ratio = ids.iter().map(|id| *id as f32 + 0.1).collect::<Vec<_>>();
    let name = ids.iter().map(|id| if id % 3 == 0 { None } else { Some(format!("n{id}")) }).collect::<Vec<_>>();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(TimestampMicrosecondArray::from(at).with_timezone("UTC")),
            Arc::new(Float32Array::from(ratio)),
            Arc::new(StringArray::from(name)),
        ],
    )
    .unwrap()
}

#[tokio::main]
async fn main() {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).unwrap());
    let data = dir.join("data");
    std::fs::create_dir_all(&data).unwrap();
    let conn = format!("sqlite:{}?mode=rwc", dir.join("catalog.sqlite").display());
    let writer: Arc<dyn MetadataWriter> =
        Arc::new(SqliteMetadataWriter::new_with_init(&conn).await.unwrap());
    writer.set_data_path(data.to_str().unwrap()).unwrap();
    let table_writer = |limit: usize| {
        DuckLakeTableWriter::new(Arc::clone(&writer), Arc::new(LocalFileSystem::new()))
            .unwrap()
            .with_options(&DuckLakeWriteOptions::default().with_data_inlining_row_limit(limit))
    };
    table_writer(100).append_table("main", "inlined", &[batch(vec![1, 2, 3])]).await.unwrap();
    table_writer(100).append_table("main", "inlined", &[batch(vec![4])]).await.unwrap();
    table_writer(0).append_table("main", "filed", &[batch(vec![5, 6])]).await.unwrap();
    table_writer(0).append_table("main", "filed", &[batch(vec![7, 8, 9])]).await.unwrap();

    let provider = SqliteMetadataProvider::new(&conn).await.unwrap();
    let catalog = DuckLakeCatalog::with_writer(Arc::new(provider), Arc::clone(&writer)).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", Arc::new(catalog));
    for sql in [
        "DELETE FROM lake.main.inlined WHERE id = 2",
        "DELETE FROM lake.main.filed WHERE id = 8",
        "UPDATE lake.main.filed SET name = 'updated' WHERE id = 5",
        "INSERT INTO lake.main.inlined VALUES (10, TIMESTAMP '2021-01-01 00:00:00.5+00', 2.5, 'ten')",
    ] {
        ctx.sql(sql).await.unwrap().collect().await.unwrap();
    }
    for table in ["inlined", "filed"] {
        let rows = ctx
            .sql(&format!("SELECT * FROM lake.main.{table} ORDER BY id"))
            .await.unwrap().collect().await.unwrap();
        println!("{table}\n{}", arrow::util::pretty::pretty_format_batches(&rows).unwrap());
    }
}
