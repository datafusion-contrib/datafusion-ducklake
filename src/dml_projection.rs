//! Resolve leaf-expression projections before DataFusion extracts DML expressions.

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::common::Result;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::datasource::source_as_provider;
use datafusion::execution::context::SessionContext;
use datafusion::logical_expr::{Expr, ExpressionPlacement, LogicalPlan, WriteOp};
use datafusion::optimizer::optimize_projections::OptimizeProjections;
use datafusion::optimizer::push_down_filter::replace_cols_by_name;
use datafusion::optimizer::{OptimizerConfig, OptimizerRule};

use crate::table::DuckLakeTable;

const RULE_NAME: &str = "ducklake_dml_projections";

pub(crate) fn register(ctx: &SessionContext) {
    if !ctx
        .state()
        .optimizers()
        .iter()
        .any(|rule| rule.name() == RULE_NAME)
    {
        ctx.add_optimizer_rule(Arc::new(DuckLakeDmlProjections));
    }
}

#[derive(Debug)]
struct DuckLakeDmlProjections;

impl OptimizerRule for DuckLakeDmlProjections {
    fn name(&self) -> &str {
        RULE_NAME
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Dml(mut dml) = plan else {
            return Ok(Transformed::no(plan));
        };
        if !matches!(dml.op, WriteOp::Delete | WriteOp::Update)
            || !source_as_provider(&dml.target)
                .is_ok_and(|provider| provider.downcast_ref::<DuckLakeTable>().is_some())
            || !has_leaf_projection_on_target(&dml.input, &dml.table_name)
        {
            return Ok(Transformed::no(LogicalPlan::Dml(dml)));
        }

        // The physical DML planner reads filters and assignments, not the
        // projections that define extracted leaf columns. Inline them for DML
        // only; SELECT can still benefit from leaf-expression pushdown.
        let input = dml
            .input
            .as_ref()
            .clone()
            .transform_up(inline_leaf_projections)?;
        let input = OptimizeProjections::new().rewrite(input.data, config)?;
        if dml.input.as_ref() == &input.data {
            return Ok(Transformed::no(LogicalPlan::Dml(dml)));
        }
        dml.input = Arc::new(input.data);
        Ok(Transformed::yes(LogicalPlan::Dml(dml)))
    }
}

// Only a linear scan of the DML target can be reduced to the filters and
// assignments the table provider consumes. In particular, never change aliases
// in joins produced from IN/EXISTS subqueries: they own a different scope.
fn has_leaf_projection_on_target(
    mut plan: &LogicalPlan,
    target: &datafusion::common::TableReference,
) -> bool {
    let mut has_leaf = false;
    loop {
        plan = match plan {
            LogicalPlan::Projection(projection) => {
                has_leaf |= projection
                    .expr
                    .iter()
                    .any(|expr| expr.placement() == ExpressionPlacement::MoveTowardsLeafNodes);
                &projection.input
            },
            LogicalPlan::Filter(filter) => &filter.input,
            LogicalPlan::SubqueryAlias(alias) => &alias.input,
            LogicalPlan::TableScan(scan) => {
                return has_leaf && scan.table_name.resolved_eq(target);
            },
            _ => return false,
        };
    }
}

fn inline_leaf_projections(plan: LogicalPlan) -> Result<Transformed<LogicalPlan>> {
    if let LogicalPlan::SubqueryAlias(alias) = plan {
        // Express the qualifier change as an identity projection so that the
        // existing projection merger can resolve assignments through aliases.
        let expr = alias
            .input
            .schema()
            .columns()
            .into_iter()
            .map(Expr::Column)
            .collect();
        return datafusion::logical_expr::Projection::try_new_with_schema(
            expr,
            alias.input,
            alias.schema,
        )
        .map(|projection| Transformed::yes(LogicalPlan::Projection(projection)));
    }
    let LogicalPlan::Filter(mut filter) = plan else {
        return Ok(Transformed::no(plan));
    };
    let mut projections = Vec::new();
    while let LogicalPlan::Projection(projection) = filter.input.as_ref() {
        // These are the projections inserted by leaf-expression extraction.
        // Do not duplicate volatile values or move arbitrary user computation.
        if !projection.expr.iter().all(|expr| {
            !expr.is_volatile()
                && matches!(
                    expr.placement(),
                    ExpressionPlacement::Column | ExpressionPlacement::MoveTowardsLeafNodes
                )
        }) {
            break;
        }
        let replacements: HashMap<_, _> = projection
            .schema
            .iter()
            .zip(&projection.expr)
            .map(|((qualifier, field), expr)| {
                let name =
                    datafusion::common::Column::new(qualifier.cloned(), field.name()).flat_name();
                (name, expr.clone().unalias())
            })
            .collect();
        filter.predicate = replace_cols_by_name(filter.predicate, &replacements)?;
        let projection = projection.clone();
        filter.input = Arc::clone(&projection.input);
        projections.push(projection);
    }
    if projections.is_empty() {
        return Ok(Transformed::no(LogicalPlan::Filter(filter)));
    }
    let mut plan = LogicalPlan::Filter(filter);
    for mut projection in projections.into_iter().rev() {
        projection.input = Arc::new(plan);
        plan = LogicalPlan::Projection(projection);
    }
    Ok(Transformed::yes(plan))
}
