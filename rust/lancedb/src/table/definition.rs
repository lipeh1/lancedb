// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The LanceDB Authors

use std::sync::Arc;

use arrow_schema::SchemaRef;
use serde::{Deserialize, Serialize};

use crate::embeddings::EmbeddingDefinition;
use crate::{Error, Result};

const COLUMN_DEFINITIONS_KEY: &str = "lancedb::column_definitions";

/// Defines the type of column
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ColumnKind {
    /// Columns populated by data from the user (this is the most common case)
    Physical,
    /// Columns populated by applying an embedding function to the input
    Embedding(EmbeddingDefinition),
}

/// Defines a column in a table
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColumnDefinition {
    /// The source of the column data
    pub kind: ColumnKind,
}

#[derive(Debug, Clone)]
pub struct TableDefinition {
    pub column_definitions: Vec<ColumnDefinition>,
    pub schema: SchemaRef,
}

impl TableDefinition {
    pub fn new(schema: SchemaRef, column_definitions: Vec<ColumnDefinition>) -> Self {
        Self {
            column_definitions,
            schema,
        }
    }

    pub fn new_from_schema(schema: SchemaRef) -> Self {
        let column_definitions = schema
            .fields()
            .iter()
            .map(|_| ColumnDefinition {
                kind: ColumnKind::Physical,
            })
            .collect();
        Self::new(schema, column_definitions)
    }

    pub fn try_from_rich_schema(schema: SchemaRef) -> Result<Self> {
        let Some(metadata) = schema.metadata.get(COLUMN_DEFINITIONS_KEY) else {
            return Ok(Self::new_from_schema(schema));
        };
        let column_definitions = serde_json::from_str(metadata).map_err(|e| Error::Runtime {
            message: format!("Failed to deserialize column definitions: {e}"),
        })?;
        Ok(Self::new(schema, column_definitions))
    }

    pub fn into_rich_schema(self) -> SchemaRef {
        // We have full control over the structure of column definitions.  This should
        // not fail, except for a bug
        let lancedb_metadata = serde_json::to_string(&self.column_definitions).unwrap();
        let mut schema_with_metadata = (*self.schema).clone();
        schema_with_metadata
            .metadata
            .insert(COLUMN_DEFINITIONS_KEY.to_string(), lancedb_metadata);
        Arc::new(schema_with_metadata)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::{DataType, Field, Schema};

    fn schema() -> SchemaRef {
        let item = Arc::new(Field::new("item", DataType::Float32, true));
        Arc::new(Schema::new(vec![
            Field::new("text", DataType::Utf8, false),
            Field::new("vector", DataType::FixedSizeList(item, 2), true),
        ]))
    }

    #[test]
    fn plain_schema_defaults_to_physical_columns() {
        let schema = schema();
        let table = TableDefinition::try_from_rich_schema(schema.clone()).unwrap();
        assert_eq!(table.schema, schema);
        assert_eq!(table.column_definitions.len(), schema.fields().len());
        for column in table.column_definitions {
            assert!(matches!(column.kind, ColumnKind::Physical));
        }
    }

    #[test]
    fn embedding_round_trip_preserves_schema_metadata() {
        let mut schema = schema();
        Arc::make_mut(&mut schema)
            .metadata
            .insert("source".into(), "documents".into());
        let embedding = EmbeddingDefinition::new("text", "test", Some("vector"));
        let mut table = TableDefinition::new_from_schema(schema.clone());
        table.column_definitions[1].kind = ColumnKind::Embedding(embedding.clone());

        let rich = table.into_rich_schema();
        assert_eq!(rich.fields(), schema.fields());
        assert_eq!(rich.metadata["source"], "documents");
        assert!(rich.metadata.contains_key("lancedb::column_definitions"));
        let restored = TableDefinition::try_from_rich_schema(rich).unwrap();
        let columns = restored.column_definitions;
        assert_eq!(columns.len(), 2);
        assert!(matches!(columns[0].kind, ColumnKind::Physical));
        assert!(matches!(&columns[1].kind, ColumnKind::Embedding(def) if def == &embedding));
    }

    #[test]
    fn invalid_column_metadata_is_not_treated_as_a_plain_schema() {
        let mut schema = schema();
        Arc::make_mut(&mut schema)
            .metadata
            .insert("lancedb::column_definitions".into(), "invalid".into());
        let err = TableDefinition::try_from_rich_schema(schema).unwrap_err();
        assert!(matches!(err, Error::Runtime { .. }));
        let message = err.to_string();
        assert!(message.contains("Failed to deserialize column definitions"));
    }
}
