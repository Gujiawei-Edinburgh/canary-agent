pub mod agent_loop;
pub mod context;
pub mod error;
pub mod events;
mod execution;
pub mod functions;
pub mod metrics;
pub mod model;
pub mod session;
pub mod steering;
pub mod store;
pub mod trace;

pub use agent_loop::{
    turn_abort_pair, Agent, AgentConfig, FunctionCallHook, FunctionCallHookContext,
    FunctionCallHookResult, FunctionHookEvent, FunctionHookPhase, TurnAbortHandle, TurnAbortSignal,
    TurnExecutionLimits, TurnModelEvent, TurnOutcome, TurnStateEvent, TurnStreamEvent,
};
pub use context::{
    ApproximateTokenEstimator, CompactingContextBuilder, CompactionInput, ContextBuildInput,
    ContextBuildOutput, ContextBuilder, ContextCompactor, OversizedGroupPolicy, TokenEstimator,
};
pub use error::{AgentError, Result};
pub use events::{AgentEvent, AgentEventSource};
pub use execution::{InterestHandle, Registration};
pub use functions::{
    AgentFunction, DiscardResolver, FunctionContext, FunctionDescriptor, FunctionExecution,
    FunctionLimits, FunctionOutputResolver, FunctionRecoveryPolicy, FunctionRegistry,
    SimpleFunction, SuspensionResolution,
};
pub use metrics::{
    FunctionCallOutcome, FunctionCallSkipReason, MetricStatus, MetricsRecorder,
    NoopMetricsRecorder, RuntimeMetric,
};
pub use model::{
    DriverFuture, LiveReceiver, LiveSender, LiveSession, LiveSessionClient, LiveSessionDriver,
    ModelCapabilities, ModelCommand, ModelDriver, ModelEvent, ModelInput, ModelIo, ModelOutput,
    ModelSessionContext, RequestResponseDriver,
};
pub use model::{
    FunctionSpec, ModelClient, ModelContinuation, ModelDescriptor, ModelFunctionCall, ModelRequest,
    ModelResponse, ModelStreamEvent,
};
pub use session::{LeaseFence, LocalSessionCoordinator, SessionCoordinator, SessionLease};
pub use steering::SteeringReceipt;
pub use store::{ThreadContextCache, ThreadStore};
pub use trace::{NoopTraceCollector, TraceCollector, TraceEvent, TraceEventKind, TraceTurnStatus};
