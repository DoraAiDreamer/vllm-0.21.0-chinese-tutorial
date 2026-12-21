# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import enum
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import TYPE_CHECKING

from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorBase_V1
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.metrics.stats import SchedulerStats
    from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
    from vllm.v1.request import Request, RequestStatus
    from vllm.v1.structured_output import StructuredOutputManager


class PauseState(enum.IntEnum):
    """Scheduler pause state.

    - UNPAUSED: Normal operation
    - PAUSE_NEW: No new requests are scheduled, requests already in
                 running state are scheduled.
    - PAUSE_ALL: No requests are scheduled

    UNPAUSED：正常调度；PAUSED_NEW：不再接纳新请求，但 running 请求继续；
    PAUSED_ALL：所有请求都停止调度。
    """

    UNPAUSED = 0
    PAUSED_NEW = 1
    PAUSED_ALL = 2


class SchedulerInterface(ABC):
    """V1 调度器的抽象接口。

    调度器位于 EngineCore 与模型执行器之间，负责维护 waiting/running 请求、
    分配和回收 KV Cache、决定每个调度步处理哪些请求及多少 token，并根据
    ModelRunnerOutput 更新生成状态、结束请求和组装 EngineCoreOutputs。

    EngineCore.step() 的基本协作关系：
        schedule() -> execute_model()/sample_tokens()
        -> get_grammar_bitmask()（可与模型执行并行准备）
        -> update_from_output()

    此外还支持 abort、投机解码 draft tokens、暂停/恢复、前缀/编码器缓存
    重置、运行指标和 KV connector 等能力。

    当前实现体系：
    * Scheduler：默认的完整实现，维护请求队列、KV Cache、调度策略和
      输出更新逻辑；未开启 async_scheduling 时使用。
    * AsyncScheduler：继承 Scheduler，通过 output placeholders 提前推进
      调度，并在真实输出返回后结算；开启 async_scheduling 时使用。
    * 自定义 SchedulerInterface/Scheduler 子类：可通过 scheduler_cls 指定，
      但该接口目前不是稳定的公开插件 API。
    """

    @abstractmethod
    def __init__(
        self,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        structured_output_manager: "StructuredOutputManager",
        block_size: int,
        hash_block_size: int,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        """初始化调度器及 KV Cache、结构化输出等协作组件。

        block_size 是 KV cache block 的实际大小；hash_block_size 是前缀
        缓存哈希粒度；include_finished_set 控制是否维护/返回已完成请求
        集合；log_stats 控制调度统计。
        """
        raise NotImplementedError

    @abstractmethod
    def schedule(self) -> "SchedulerOutput":
        """Schedule the requests to process in this scheduling step.

        The scheduling decision is made at the iteration level. Each scheduling
        step corresponds to a single forward pass of the model. Therefore, this
        method is called repeatedly by a busy loop in the engine.

        Essentially, the scheduler produces a dictionary of {req_id: num_tokens}
        that specifies how many tokens to process for each request in this
        scheduling step. For example, num_tokens can be as large as the number
        of prompt tokens for new requests, or it can be 1 for the requests that
        are auto-regressively generating new tokens one by one. Otherwise, it
        can be somewhere in between in case of chunked prefills, prefix caching,
        speculative decoding, etc.

        Additionally, the scheduler also returns useful data about each request
        or the batch as a whole. The model runner will use this information in
        preparing inputs to the model.

        Returns:
            A SchedulerOutput object containing information about the scheduled
            requests.

        每个调度步对应一次模型迭代。核心结果是 {request_id: num_scheduled_tokens}，
        但还包含 KV cache blocks、多模态输入、投机解码 token、抢占/完成请求等
        模型 Runner 所需信息。prefill、chunked prefill、decode 和前缀缓存都通过
        “本步推进多少 token”统一表达，而不是划分为完全独立的调度阶段。
        """
        raise NotImplementedError

    @abstractmethod
    def get_grammar_bitmask(
        self, scheduler_output: "SchedulerOutput"
    ) -> "GrammarOutput | None":
        """为本步使用结构化输出的请求生成采样 token 允许掩码。

        返回的 GrammarOutput 会传给 sample_tokens()；没有需要约束的请求
        或当前无需计算时返回 None。
        """
        raise NotImplementedError

    @abstractmethod
    def update_from_output(
        self,
        scheduler_output: "SchedulerOutput",
        model_runner_output: "ModelRunnerOutput",
    ) -> dict[int, "EngineCoreOutputs"]:
        """Update the scheduler state based on the model runner output.

        This method is called after the model runner has processed the scheduled
        requests. The model runner output includes generated token ids, draft
        token ids for next step, etc. The scheduler uses this information to
        update its states, checks the finished requests, and returns the output
        for each request.

        Returns:
            A dict of client index to EngineCoreOutputs object containing the
            outputs for each request originating from that client.

        这是调度闭环的另一半：消费采样 token、logprobs、pooler 输出和
        KV connector 输出，推进请求状态并判断 stop/长度/abort 等完成条件，
        同时释放或保留相应 KV Cache。返回值按 client_index 分组，供
        EngineCore 发往不同前端。
        """
        raise NotImplementedError

    @abstractmethod
    def update_draft_token_ids(self, draft_token_ids: "DraftTokenIds") -> None:
        """Update requests with newly generated draft token ids, applying
        structured output grammar validation if needed.

        Args:
            draft_token_ids: The input draft token ids for each request.

        非 async scheduling 下，将 proposer 新生成的草稿 token 写回对应
        请求；必要时使用结构化输出 grammar 验证/过滤。
        """
        raise NotImplementedError

    @abstractmethod
    def update_draft_token_ids_in_output(
        self, draft_token_ids: "DraftTokenIds", scheduler_output: "SchedulerOutput"
    ) -> None:
        """Update scheduler output with newly generated draft token ids, applying
        structured output grammar validation if needed.

        Args:
            draft_token_ids: The input draft token ids for each request.
            scheduler_output: Update the given scheduler_output
                with the corresponding draft token ids.

        与 update_draft_token_ids() 类似，但直接更新已经生成的
        SchedulerOutput，主要用于 batch queue/延迟 grammar 计算等场景。
        """
        raise NotImplementedError

    @abstractmethod
    def add_request(self, request: "Request") -> None:
        """Add a new request to the scheduler's internal queue.

        Args:
            request: The new request being added.

        请求通常先进入 waiting 队列，后续由 schedule() 根据 token 预算、
        KV Cache 和调度策略决定是否接纳，而不是立即开始模型执行。
        """
        raise NotImplementedError

    @abstractmethod
    def finish_requests(
        self,
        request_ids: str | Iterable[str] | None,
        finished_status: "RequestStatus",
    ) -> list[tuple[str, int]]:
        """Finish the requests in the scheduler's internal queue. If the request
        is not in the queue, this method will do nothing for that request.

        This method is called in two cases:
        1. When the request is aborted by the client.
        2. When the frontend process detects a stop string of the request after
           de-tokenizing its generated tokens.

        Args:
            request_ids: A single or a list of request IDs, or None to finish all.
            finished_status: The finished status of the given requests.

        Returns:
            Tuple of (req_id, client_index) for requests that were aborted. Will not
            include any that were already finished.

        将匹配请求标记为指定的完成状态并从调度队列移除/进入清理流程；
        request_ids=None 表示结束全部请求。已经结束的请求不会重复返回。
        """
        raise NotImplementedError

    @abstractmethod
    def get_num_unfinished_requests(self) -> int:
        """Number of unfinished requests in the scheduler's internal queue.

        返回 waiting、running 等尚未完成的请求总数，不包括已完成但尚待
        Runner 清理缓存状态的请求。
        """
        raise NotImplementedError

    def has_unfinished_requests(self) -> bool:
        """Returns True if there are unfinished requests in the scheduler's
        internal queue.

        是否还有未完成请求；EngineCore 据此判断是否需要继续调度。
        """
        return self.get_num_unfinished_requests() > 0

    @abstractmethod
    def has_finished_requests(self) -> bool:
        """Returns True if there are finished requests that need to be cleared.
        NOTE: This is different from `not self.has_unfinished_requests()`.

        The scheduler maintains an internal list of the requests finished in the
        previous step. This list is returned from the next call to schedule(),
        to be sent to the model runner in the next step to clear cached states
        for these finished requests.

        This method checks if this internal list of finished requests is
        non-empty. This information is useful for DP attention.

        这些完成请求的信息会在下一次 schedule() 中传给模型 Runner，用于
        清理其批次中的缓存状态。因此它与“是否还有未完成请求”不同：
        即使所有请求都已结束，也可能仍有 finished 状态待下发和清理。
        """
        raise NotImplementedError

    def has_requests(self) -> bool:
        """Returns True if there are unfinished requests, or finished requests
        not yet returned in SchedulerOutputs.

        综合判断引擎是否还有调度或收尾工作；两者都没有时 EngineCore.step()
        可以直接返回空输出且不执行模型。
        """
        return self.has_unfinished_requests() or self.has_finished_requests()

    @property
    @abstractmethod
    def pause_state(self) -> PauseState:
        """Current pause state of the scheduler.

        返回正常、暂停接收新请求或全部暂停的状态。
        """
        raise NotImplementedError

    @abstractmethod
    def set_pause_state(self, pause_state: PauseState) -> None:
        """修改调度暂停状态，用于 pause/resume generation 和休眠等流程。"""
        raise NotImplementedError

    @abstractmethod
    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """Reset the prefix cache for KV cache.

        This is particularly required when the model weights are live-updated.

        Args:
            reset_running_requests: If True, all the running requests will be
                preempted and moved to the waiting queue. Otherwise, this method
                will only reset the KV prefix cache when there is no running request
                taking KV cache.

        reset_connector=True 时还会通知/清理 KV connector 侧缓存。
        返回是否成功重置；权重热更新后尤其需要避免复用旧 KV。
        """
        raise NotImplementedError

    @abstractmethod
    def reset_encoder_cache(self) -> None:
        """Reset the encoder cache to invalidate all cached encoder outputs.

        This should be called when model weights are updated to ensure
        stale vision embeddings are not reused.

        清空编码器输出缓存，避免权重更新后继续复用旧的视觉等编码特征。
        """
        raise NotImplementedError

    @abstractmethod
    def get_request_counts(self) -> tuple[int, int]:
        """Returns (num_running_reqs, num_waiting_reqs).

        返回正在运行和等待接纳的请求数，用于负载观测与调度指标。
        """
        raise NotImplementedError

    @abstractmethod
    def make_stats(self) -> "SchedulerStats | None":
        """Make a SchedulerStats object for logging.

        The SchedulerStats object is created for every scheduling step.

        生成等待/运行请求数、KV cache 使用率、前缀缓存命中和投机解码等
        统计信息；未启用统计时可返回 None。
        """
        raise NotImplementedError

    @abstractmethod
    def shutdown(self) -> None:
        """Shutdown the scheduler.

        关闭调度器并释放其持有的缓存管理或 connector 相关资源。
        """
        raise NotImplementedError

    def get_kv_connector(self) -> "KVConnectorBase_V1 | None":
        """返回调度器使用的 KV connector；默认未配置时返回 None。"""
        return None
