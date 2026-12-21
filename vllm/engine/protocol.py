# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.config import ModelConfig, VllmConfig
from vllm.distributed.weight_transfer.base import (
    WeightTransferInitRequest,
    WeightTransferUpdateRequest,
)
from vllm.inputs import EngineInput, PromptType
from vllm.lora.request import LoRARequest
from vllm.outputs import PoolingRequestOutput, RequestOutput
from vllm.pooling_params import PoolingParams
from vllm.renderers import BaseRenderer
from vllm.sampling_params import SamplingParams
from vllm.tasks import SupportedTask
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.input_processor import InputProcessor

if TYPE_CHECKING:
    from vllm.v1.engine import PauseMode


@dataclass
class StreamingInput:
    """Input data for a streaming generation request.

    This is used with generate() to support multi-turn streaming sessions
    where inputs are provided via an async generator.
    """

    prompt: EngineInput
    sampling_params: SamplingParams | None = None


class EngineClient(ABC):
    """API 前端与推理引擎之间的异步客户端抽象接口。

    向 OpenAIServing 等上层屏蔽请求提交、引擎输出收集、abort、缓存管理和
    生命周期控制等细节。主要实现是 v1 的 AsyncLLM；generate()/encode()
    返回异步输出流，其余方法用于健康检查、监控及运行时管理。
    """

    # 引擎完整配置；model_config 是模型相关配置的快捷入口。
    vllm_config: VllmConfig
    model_config: ModelConfig
    # renderer 负责 chat template、多模态等输入渲染；input_processor
    # 负责把原始 PromptType 转换为引擎可处理的 EngineInput。
    renderer: BaseRenderer
    input_processor: InputProcessor

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """引擎是否处于正常运行状态。"""
        ...

    @property
    @abstractmethod
    def is_stopped(self) -> bool:
        """引擎是否已经停止。"""
        ...

    @property
    @abstractmethod
    def errored(self) -> bool:
        """引擎是否发生了导致无法继续服务的错误。"""
        ...

    @property
    @abstractmethod
    def dead_error(self) -> BaseException:
        """引擎已死亡时应向上层抛出的异常对象。"""
        ...

    @abstractmethod
    def generate(
        self,
        prompt: EngineCoreRequest
        | PromptType
        | EngineInput
        | AsyncGenerator[StreamingInput, None],
        sampling_params: SamplingParams,
        request_id: str,
        *,
        prompt_text: str | None = None,
        lora_request: LoRARequest | None = None,
        tokenization_kwargs: dict[str, Any] | None = None,
        trace_headers: Mapping[str, str] | None = None,
        priority: int = 0,
        data_parallel_rank: int | None = None,
        reasoning_ended: bool | None = None,
        reasoning_parser_kwargs: dict[str, Any] | None = None,
    ) -> AsyncGenerator[RequestOutput, None]:
        """提交一个生成请求，并以异步生成器逐步返回 RequestOutput。

        prompt 可以是原始文本/token 输入、已预处理的 EngineInput、内部
        EngineCoreRequest，或用于多轮流式会话的 StreamingInput 异步流。
        sampling_params 控制采样与停止条件，request_id 用于输出关联、
        abort、日志和追踪；lora_request 指定本次请求使用的 LoRA。

        返回的是引擎输出流，而不是 OpenAI 响应；API 层还需将其转换为
        ChatCompletionResponse、CompletionResponse 或 SSE 数据块。
        """
        ...

    @abstractmethod
    def encode(
        self,
        prompt: PromptType | EngineInput,
        pooling_params: PoolingParams,
        request_id: str,
        lora_request: LoRARequest | None = None,
        trace_headers: Mapping[str, str] | None = None,
        priority: int = 0,
        tokenization_kwargs: dict[str, Any] | None = None,
        reasoning_ended: bool | None = None,
    ) -> AsyncGenerator[PoolingRequestOutput, None]:
        """向 Embedding、分类、Reward 等 pooling 模型提交请求。

        与 generate() 不同，这里使用 PoolingParams，并逐步返回
        PoolingRequestOutput（如 embedding、分类分数或隐藏状态）。
        """
        ...

    @abstractmethod
    async def abort(self, request_id: str | Iterable[str]) -> None:
        """Abort a request.

        Args:
            request_id: The unique id of the request,
                        or an iterable of such ids.

        取消一个或多个尚未完成的请求；客户端断连、超时或主动取消时，
        API 层可通过它释放请求占用的调度和 KV Cache 资源。
        """
        ...

    @abstractmethod
    async def notify_kv_transfer_request_rejected(
        self,
        request_id: str,
        kv_transfer_params: dict[str, Any],
        *,
        data_parallel_rank: int | None = None,
    ) -> None:
        """Notify the engine that a KV-transfer request was rejected before
        engine admission, so connector-side cleanup can run (e.g. free
        prefill blocks pinned on the P node).

        通知引擎该请求在正常准入前失败，借 connector 的请求结束钩子清理
        远端 Prefill 已固定的 KV 资源。data_parallel_rank 指定目标 DP rank。
        """
        ...

    @abstractmethod
    async def is_tracing_enabled(self) -> bool:
        """检查是否启用了分布式链路追踪。"""
        ...

    @abstractmethod
    async def do_log_stats(self) -> None:
        """主动收集并记录一次引擎运行统计信息。"""
        ...

    @abstractmethod
    async def check_health(self) -> None:
        """Raise if unhealthy

        检查引擎健康状态；不健康时抛出异常。
        """
        ...

    @abstractmethod
    async def start_profile(self) -> None:
        """Start profiling the engine

        启动引擎性能剖析。
        """
        ...

    @abstractmethod
    async def stop_profile(self) -> None:
        """Stop profiling the engine

        停止性能剖析并保存/输出相应结果。
        """
        ...

    @abstractmethod
    async def reset_mm_cache(self) -> None:
        """Reset the multi-modal cache

        清空多模态预处理/特征缓存。
        """
        ...

    @abstractmethod
    async def reset_encoder_cache(self) -> None:
        """Reset the encoder cache

        清空编码器缓存。
        """
        ...

    @abstractmethod
    async def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """Reset the prefix cache and optionally any configured connector cache

        重置前缀缓存；reset_running_requests 控制是否同时处理运行中请求，
        reset_connector 控制是否一并清理 KV connector 侧缓存。
        返回重置是否成功。
        """
        ...

    @abstractmethod
    async def sleep(self, level: int = 1, mode: "PauseMode" = "abort") -> None:
        """Sleep the engine

        让引擎进入休眠/低资源状态；level 和 mode 控制休眠级别及如何处理
        尚未完成的请求。
        """
        ...

    @abstractmethod
    async def wake_up(self, tags: list[str] | None = None) -> None:
        """Wake up the engine

        唤醒引擎；tags 可用于只恢复指定的权重或资源组。
        """
        ...

    @abstractmethod
    async def is_sleeping(self) -> bool:
        """Check whether the engine is sleeping

        查询引擎当前是否处于休眠状态。
        """
        ...

    @abstractmethod
    async def add_lora(self, lora_request: LoRARequest) -> bool:
        """Load a new LoRA adapter into the engine for future requests.

        动态加载 LoRA 适配器，供后续请求通过相同的 LoRA 标识使用；
        返回是否加载成功。
        """
        ...

    @abstractmethod
    async def pause_generation(
        self,
        *,
        mode: "PauseMode" = "abort",
        wait_for_inflight_requests: bool = False,
        clear_cache: bool = True,
    ) -> None:
        """Pause new generation/encoding requests.

        Args:
            mode: How to handle in-flight requests:
                - ``"abort"``: Abort all in-flight requests immediately
                  and return partial results with "abort" reason (default).
                - ``"wait"``: Wait for in-flight requests to complete.
                - ``"keep"``: Freeze requests in queue; they resume on
                  :meth:`resume_generation`.
            wait_for_inflight_requests: DEPRECATED. Use ``mode="wait"`` instead.
            clear_cache: DEPRECATED. Whether to clear KV and prefix caches
                after draining.

        暂停接收新的 generate/encode 请求；mode 决定立即中止、等待完成
        或冻结在队列中，恢复接收需调用 resume_generation()。
        """
        ...

    @abstractmethod
    async def resume_generation(self) -> None:
        """Resume accepting generation/encoding requests.

        恢复此前被 pause_generation() 暂停的请求接收与调度。
        """
        ...

    @abstractmethod
    async def is_paused(self) -> bool:
        """Return whether the engine is currently paused.

        查询引擎是否处于暂停接收/推进生成请求的状态。
        """
        ...

    @abstractmethod
    def shutdown(self, timeout: float | None = None) -> None:
        """Shutdown the engine with optional timeout.

        关闭引擎及相关执行资源；timeout 控制等待请求结束和资源清理的时间。
        """
        ...

    async def scale_elastic_ep(
        self, new_data_parallel_size: int, drain_timeout: int = 300
    ) -> None:
        """Scale the engine

        弹性调整 Expert Parallel/Data Parallel 规模；drain_timeout 控制
        扩缩容前等待在途请求排空的时间。默认实现表示不支持该能力。
        """
        raise NotImplementedError

    async def collective_rpc(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
    ):
        """Perform a collective RPC call to the given path.

        向引擎 worker 集合发起 RPC，主要用于调试、管理和自定义操作，
        不属于常规推理请求路径。
        """
        raise NotImplementedError

    async def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        """Get supported tasks

        返回当前模型/引擎支持的任务类型，如 generate、pooling、
        transcription 等；API Server 据此决定注册哪些路由和服务。
        """
        raise NotImplementedError

    async def init_weight_transfer_engine(
        self, init_request: WeightTransferInitRequest
    ) -> None:
        """Initialize weight transfer for RL training.

        初始化 RL 训练期间的权重传输通道。
        """
        raise NotImplementedError

    async def start_weight_update(self, is_checkpoint_format: bool = True) -> None:
        """Start a new weight update.

        开始一轮权重更新，通常与后续 update_weights() 和
        finish_weight_update() 配合使用。
        """
        raise NotImplementedError

    async def update_weights(self, request: WeightTransferUpdateRequest) -> None:
        """Batched weight update for RL training.

        接收并应用一批来自训练侧的新权重。
        """
        raise NotImplementedError

    async def finish_weight_update(self) -> None:
        """Finish the current weight update.

        结束本轮权重更新并执行必要的同步或收尾。
        """
        raise NotImplementedError
