# MIT License

# Copyright (c) 2024 The HuggingFace Team

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import os
import logging
import time
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional, List

import yaml
from tqdm import tqdm

from lighteval.data import GenerativeTaskDataset
from lighteval.models.abstract_model import LightevalModel
from lighteval.models.endpoints.endpoint_model import ModelInfo
from lighteval.models.model_input import GenerationParameters
from lighteval.models.model_output import (
    GenerativeResponse,
    LoglikelihoodResponse,
    LoglikelihoodSingleTokenResponse,
    GenerativeMultiturnResponse,
)
from lighteval.tasks.requests import (
    GreedyUntilMultiTurnRequest,
    GreedyUntilRequest,
    LoglikelihoodRequest,
    LoglikelihoodRollingRequest,
    LoglikelihoodSingleTokenRequest,
)
from lighteval.utils.imports import is_litellm_available
from lighteval.models.utils import replace_none_content_with_reasoning_content
# 注: run_reasoning_extraction は lighteval.models.vllm.utils 経由で vllm を import する。
# litellm エンドポイントは vllm 非搭載環境でも使うため、トップレベルではなく実使用箇所
# (reasoning_parser 指定時のみ) で遅延 import する。

logger = logging.getLogger(__name__)

if is_litellm_available():
    import litellm
    from litellm import encode
    from litellm.caching.caching import Cache
    from litellm.utils import ModelResponse
    from litellm import BadRequestError
    logger.info(f"LiteLLM default request timeout: {litellm.DEFAULT_REQUEST_TIMEOUT}")

    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    logging.getLogger("LiteLLM").handlers.clear()

    # litellm.cache = Cache(type="disk")  # キャッシュ機能を無効化


def merge_model_responses(responses: List[ModelResponse]) -> ModelResponse:
    """
    複数の ModelResponse を統合し、choices を連結した新しい ModelResponse を返す。
    あわせて usage の completion_tokens, estimated_cost, total_tokens も合算する。
    """
    if not responses:
        return None
    
    merged_response = deepcopy(responses[0])
        
    for resp in responses[1:]:
        merged_response.choices.extend(resp.choices)
        if hasattr(merged_response, "usage") and hasattr(resp, "usage"):
            for key, value in resp.usage:
                if key == "completion_tokens":
                    merged_response.usage["completion_tokens"] += value
                    merged_response.usage["total_tokens"] += value
                elif key in ("estimated_cost", ):
                    merged_response.usage[key] += value
    
    return merged_response

@dataclass
class LiteLLMModelConfig:
    model: str
    provider: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    generation_parameters: GenerationParameters = None
    reasoning_parser: Optional[str] = None

    def __post_init__(self):
        if self.generation_parameters is None:
            self.generation_parameters = GenerationParameters()

    @classmethod
    def from_path(cls, path):
        with open(path, "r") as f:
            config = yaml.safe_load(f)["model"]

        model = config["base_params"]["model_name"]
        provider = config["base_params"].get("provider", None)
        base_url = config["base_params"].get("base_url", None)
        api_key = config["base_params"].get("api_key", None)
        reasoning_parser = config["base_params"].get("reasoning_parser", None)
        generation_parameters = GenerationParameters.from_dict(config)
        return cls(
            model=model,
            provider=provider,
            base_url=base_url,
            generation_parameters=generation_parameters,
            api_key=api_key,
            reasoning_parser=reasoning_parser,
        )


class LiteLLMClient(LightevalModel):
    _DEFAULT_MAX_LENGTH: int = 4096

    def __init__(self, config: LiteLLMModelConfig, env_config) -> None:
        """
        IMPORTANT: Your API keys should be set in the environment variables.
        If a base_url is not set, it will default to the public API.
        """
        self.model_info = ModelInfo(
            model_name=config.model,
            model_sha="",
            model_dtype=None,
            model_size="",
        )
        self.model = config.model
        self.provider = config.provider or config.model.split("/")[0]
        self.base_url = config.base_url
        self.api_key = config.api_key
        self.reasoning_parser = config.reasoning_parser
        self.generation_parameters = config.generation_parameters

        self.API_MAX_RETRY = 5
        self.API_RETRY_SLEEP = 3
        self.API_RETRY_MULTIPLIER = 2
        self.CONCURENT_CALLS = int(os.getenv("LITELLM_CONCURRENT_CALLS", 20))  # 100 leads to hitting Anthropic rate limits

        self._tokenizer = encode
        self.pairwise_tokenization = False
        litellm.drop_params = True
        litellm.set_verbose = False

        # 同時 in-flight が ~100 で頭打ちになるのは、litellm が hosted_vllm/openai 系で使う
        # OpenAI SDK クライアントの httpx 接続上限が低いため (vLLM 側は 400+ 同時でも waiting=0 で
        # 余裕なことを直接負荷で実測済み)。高 limit の httpx を持つ OpenAI クライアントを作って
        # litellm.completion に client= で渡し、CONCURRENT_CALLS 本まで実際に同時接続させる。
        # client= が効かない provider 向けに litellm.client_session も併せて引き上げておく。
        # 同時 in-flight が ~100 で頭打ちになるのは、litellm/openai が limits 未指定で httpx.Client を
        # 作るため httpx 既定 max_connections=100 が効いてしまうから (vLLM 側は 420 同時・27k tok/s でも
        # waiting=0 で余裕なことを直接負荷で実測済み。100 は GPU 性能の ~7割を捨てていた)。
        # httpx の既定 limits は関数定義時束縛で後から差し替え不可なので、httpx.Client/AsyncClient の
        # __init__ を高 limit 強制版にパッチして、litellm がどの経路で作っても上限が上がるようにする。
        self._litellm_client = None
        try:
            import httpx as _httpx
            _pool = int(os.getenv("LITELLM_HTTP_MAX_CONNECTIONS", str(max(self.CONCURENT_CALLS * 2, 256))))
            _limits = _httpx.Limits(max_connections=_pool, max_keepalive_connections=_pool)
            if not getattr(_httpx.Client, "_lighteval_pool_patched", False):
                for _cls in (_httpx.Client, _httpx.AsyncClient):
                    _orig_init = _cls.__init__
                    def _make(orig):
                        def _patched(self, *a, **kw):
                            kw["limits"] = _limits
                            return orig(self, *a, **kw)
                        return _patched
                    _cls.__init__ = _make(_orig_init)
                    _cls._lighteval_pool_patched = True
            logger.info(f"Patched httpx.Client limits: max_connections={_pool}")
        except Exception as _e:
            logger.warning(f"failed to patch httpx connection pool limit: {_e}")

        if self.reasoning_parser is not None:
            logger.warning(f"In-house reasoning_parser={self.reasoning_parser} is set. Please make sure vLLM reasoning_parser is not set. Use a custom parser only for models not supported by the vLLM built-in parser.")

    def _prepare_stop_sequence(self, stop_sequence):
        """Prepare and validate stop sequence."""
        if self.provider == "anthropic":
            # Filter out whitespace-only stop sequences
            if stop_sequence:
                stop_sequence = [s for s in stop_sequence if s and s.strip()]
        return stop_sequence

    def _prepare_max_new_tokens(self, max_new_tokens):
        """Calculate completion tokens based on max_new_tokens."""
        if not max_new_tokens or max_new_tokens <= 0:
            return None

        if "o1" in self.model or "o3" in self.model:
            # We need to allow more tokens to include reasoning tokens
            max_new_tokens = min(max_new_tokens * 10, 32000)
        return max_new_tokens

    def _call_litellm_completion(self, prompt, return_logits, max_new_tokens, stop_sequence, n, override_temperature=None):
        """
        litellm.completion 呼び出し・リトライ処理．

        override_temperature を渡すと、その呼び出しに限り temperature を上書きする
        (self.generation_parameters を破壊的に書き換えないので、異なる temperature の
        リクエストを並列に流せる。MT-Bench のように問ごとに temperature が変わるケース用)。
        """
        for attempt in range(self.API_MAX_RETRY):
            try:
                stop_sequence = self._prepare_stop_sequence(stop_sequence)
                max_new_tokens = self._prepare_max_new_tokens(max_new_tokens)

                if return_logits and not self.provider == "openai":
                    logger.warning("Returning logits is not supported for this provider, ignoring.")

                # Prepare kwargs for completion call
                kwargs = {
                    "model": self.model,
                    "messages": prompt,
                    "logprobs": return_logits if self.provider == "openai" else None,
                    "base_url": self.base_url,
                    "n": n,
                    "caching": False,
                    "api_key": self.api_key,
                }
                if self.provider == "openai" and ("o1" in self.model or "o3" in self.model or "o4" in self.model or "gpt-5" in self.model):
                    logger.warning("O* models and gpt-5 do not support temperature, top_p, stop sequence. Disabling.")
                else:
                    kwargs.update(self.generation_parameters.to_litellm_dict())
                    # 呼び出し単位の temperature 上書き (gpt-5/o* は temperature 非対応なので
                    # この else 枝 = temperature を honor する経路でのみ適用する)。
                    if override_temperature is not None:
                        kwargs["temperature"] = override_temperature

                # 推論型・非推論型を問わず reasoning_effort の設定を許容する
                if getattr(self.generation_parameters, "reasoning_effort", None) is not None:
                    kwargs["reasoning_effort"] = self.generation_parameters.reasoning_effort
                    logger.info(f"Set reasoning_effort: {self.generation_parameters.reasoning_effort}")
                    # if not litellm.supports_reasoning(self.model):
                    #     logger.warning(f"Model {self.model} does not support reasoning. Setting reasoning_effort may raise an error.")
                    
                # chat template kwargs に対応
                if getattr(self.generation_parameters, "chat_template_kwargs", None) is not None:
                    if "extra_body" not in kwargs:
                        kwargs["extra_body"] = {}
                    kwargs["extra_body"]["chat_template_kwargs"] = self.generation_parameters.chat_template_kwargs
                    logger.info(f"Set chat_template_kwargs: {self.generation_parameters.chat_template_kwargs}")

                if kwargs.get("max_completion_tokens", None) is None:
                    kwargs["max_completion_tokens"] = max_new_tokens

                # 高 limit の OpenAI クライアントを使わせる (in-flight ~100 頭打ちの解消)。
                if getattr(self, "_litellm_client", None) is not None:
                    kwargs["client"] = self._litellm_client

                response = litellm.completion(**kwargs, timeout=litellm.DEFAULT_REQUEST_TIMEOUT)

                # If response content is null, replace with empty string
                if response is not None:
                    for choice in response.choices:
                        # reasoning_parser が指定されていれば reasoning_content, content に分離
                        if self.reasoning_parser is not None:
                            # 遅延 import: vllm 非搭載の評価イメージでも litellm 経路を動かすため。
                            from lighteval.models.vllm.utils import run_reasoning_extraction
                            # vLLM サーバーが --reasoning-parser 等で既に分離済みの場合は
                            # message.reasoning_content にネイティブ値が入っている。
                            # run_reasoning_extraction は stripped 後の content に対して実行されるため
                            # <think> タグを見つけられず reasoning="" を返してネイティブ値を上書きする。
                            # そのため run_reasoning_extraction より前にネイティブ値を退避しておく。
                            native_reasoning = getattr(choice.message, "reasoning_content", None) or ""
                            reasoning_content, parsed_content = run_reasoning_extraction(
                                model_output=choice.message.content,
                                reasoning_parser=self.reasoning_parser,
                                replace_none_content_with_reasoning_content=True
                            )
                            choice.message.reasoning_content = native_reasoning if native_reasoning else reasoning_content
                            choice.message.content = parsed_content

                        # content が None の場合は reasoning_content で置換
                        if choice.message.content is None:
                            logger.info("Response is empty, replacing with reasoning content.")
                            choice.message.content = replace_none_content_with_reasoning_content(choice.message, prepend_think_dummy_token=True)
                            
                return response
            except litellm.BadRequestError as e:
                logger.error(f"BadRequestError in API call: {e}")
                if "message" in e.__dict__:
                    error_string = (
                        "The response was filtered due to the prompt triggering Microsoft's content management policy"
                    )
                    if error_string in e.__dict__["message"]:
                        logger.warning(f"{error_string}. Returning empty response.")
                        return ModelResponse()
            except Exception as e:
                wait_time = min(64, self.API_RETRY_SLEEP * (2**attempt))  # Exponential backoff with max 64s
                logger.warning(
                    f"Error in API call: {e}, waiting {wait_time} seconds before retry {attempt + 1}/{self.API_MAX_RETRY}"
                )
                time.sleep(wait_time)

        logger.error(f"API call failed after {self.API_MAX_RETRY} attempts, returning empty response.")
        return ModelResponse()

    def __call_api_parallel(
        self,
        prompts,
        return_logits: bool | list[bool],
        max_new_tokens: int | list[int],
        num_samples: int | list[int],
        stop_sequence: list[str] | None = None,
    ):
        
        return_logitss = [return_logits for _ in prompts] if not isinstance(return_logits, list) else return_logits
        max_new_tokenss = [max_new_tokens for _ in prompts] if not isinstance(max_new_tokens, list) else max_new_tokens
        num_sampless = [num_samples for _ in prompts] if not isinstance(num_samples, list) else num_samples
        stop_sequencess = [stop_sequence for _ in prompts]
        assert (
            len(prompts) == len(return_logitss) == len(max_new_tokenss) == len(num_sampless) == len(stop_sequencess)
        ), f"Length of prompts, return_logitss, max_new_tokenss, num_sampless, stop_sequences, system_prompts should be the same but are {len(prompts)}, {len(return_logitss)}, {len(max_new_tokenss)}, {len(num_sampless)}, {len(stop_sequencess)}"

        # 全プロンプト×全サンプルを n=1 リクエストへ平坦化し、単一の ThreadPoolExecutor で
        # 一括処理する。これにより同時 in-flight = CONCURRENT_CALLS で一定になり、num_samples が
        # 大きいタスク (lcb=10, gpqa=4 等) でも並列度が ceil(cc/num_samples) に潰れない。
        # max_n:1 のタスクは num_samples 個の n=1 ジョブへ分解、それ以外は n=num_samples の 1 ジョブ。
        max_n = getattr(self.generation_parameters, "max_n", None)
        jobs = []  # 各要素: (prompt_idx, _call_litellm_completion への kwargs)
        for i in range(len(prompts)):
            common = dict(
                prompt=prompts[i],
                return_logits=return_logitss[i],
                max_new_tokens=max_new_tokenss[i],
                stop_sequence=stop_sequencess[i],
            )
            if max_n is not None and max_n < num_sampless[i]:
                for _ in range(num_sampless[i]):
                    jobs.append((i, dict(common, n=1)))
            else:
                jobs.append((i, dict(common, n=num_sampless[i])))

        def _run(job):
            idx, kwargs = job
            return idx, self._call_litellm_completion(**kwargs)

        # 平坦化した全ジョブを CONCURRENT_CALLS 本のスレッドで処理 (in-flight = CONCURRENT_CALLS 一定)。
        per_prompt = [[] for _ in prompts]
        with ThreadPoolExecutor(self.CONCURENT_CALLS) as executor:
            for idx, resp in tqdm(executor.map(_run, jobs), total=len(jobs)):
                per_prompt[idx].append(resp)

        # プロンプト単位に再集約 (分割したものは merge、単発はそのまま)。プロンプト順・サンプル順を保持。
        results = [
            per_prompt[i][0] if len(per_prompt[i]) == 1 else merge_model_responses(per_prompt[i])
            for i in range(len(prompts))
        ]

        if None in results:
            raise ValueError("Some entries are not annotated due to errors in annotate_p, please inspect and retry.")

        return results

    def greedy_until(
        self,
        requests: list[GreedyUntilRequest],
        override_bs: Optional[int] = None,
    ) -> list[GenerativeResponse]:
        """
        Generates responses using a greedy decoding strategy until certain ending conditions are met.

        Args:
            requests (list[Request]): list of requests containing the context and ending conditions.
            override_bs (int, optional): Override the batch size for generation. Defaults to None.

        Returns:
            list[GenerativeResponse]: list of generated responses.
        """
        for request in requests:
            request.tokenized_context = self.tok_encode(request.context)

        dataset = GenerativeTaskDataset(requests=requests, num_dataset_splits=self.DATASET_SPLITS)
        results = []

        for _ in tqdm(
            dataset.splits_start_end_iterator(),
            total=dataset.num_dataset_splits,
            desc="Splits",
            position=0,
            disable=False,  # self.disable_tqdm,
        ):
            contexts = [c.context for c in dataset]
            max_new_tokens = dataset[0].generation_size  # could be none
            return_logits = dataset[0].use_logits
            num_samples = dataset[0].num_samples
            stop_sequence = requests[0].stop_sequence

            responses = self.__call_api_parallel(contexts, return_logits, max_new_tokens, num_samples, stop_sequence)

            for response in responses:
                result: list[str] = [choice.message.content for choice in response.choices]
                # In empty responses, the model should return an empty string instead of None
                result = ["" if text is None else text for text in result]

                if self.reasoning_parser is not None:
                    tmp_reasonings = [
                        getattr(choice.message, "reasoning_content", None) or None
                        for choice in response.choices
                    ]
                    reasoning_content = tmp_reasonings if any(tmp_reasonings) else None
                else:
                    reasoning_content = None

                cur_response = GenerativeResponse(
                    result=result,
                    logits=None,
                    generated_tokens=[],
                    input_tokens=[],
                    reasoning_content=reasoning_content,
                )
                results.append(cur_response)

        return dataset.get_original_order(results)

    def greedy_until_multi_turn(
        self,
        requests: list[GreedyUntilMultiTurnRequest],
        override_bs: Optional[int] = None,
    ) -> list[GenerativeMultiturnResponse]:
        """
        マルチターンの会話に対して、greedy decodingを使用して応答を生成します。

        Args:
            requests (list[GreedyUntilMultiTurnRequest]): コンテキストと終了条件を含むリクエストのリスト
            override_bs (int, optional): 生成のバッチサイズを上書きする値。デフォルトはNone。

        Returns:
            list[GenerativeMultiturnResponse]: 生成された応答のリスト
        """
        for request in requests:
            request.tokenized_context = self.tok_encode(request.context)

        results = []

        dataset = GenerativeTaskDataset(requests=requests, num_dataset_splits=self.DATASET_SPLITS)

        for _ in tqdm(
            dataset.splits_start_end_iterator(),
            total=dataset.num_dataset_splits,
            desc="Greedy Multi Turn Generation",
            position=1,
            leave=False,
            disable=False,
        ):
            # ターン単位の波状並列化:
            #   turn t の context は turn t-1 の出力 ({model_response}) に依存するため、
            #   「turn t を全問まとめて並列生成 → その結果で turn t+1 を全問並列生成」と波で進める。
            #   ターン間依存は波の境界で保持しつつ、各波内は単一 ThreadPoolExecutor で全問同時に投げ、
            #   vLLM in-flight=1 の直列ボトルネックを解消する。
            #   問ごとに temperature が異なる (MT-Bench はカテゴリ依存) 問題は、
            #   self.generation_parameters を破壊的に書き換える代わりに _call_litellm_completion へ
            #   override_temperature を渡すことでスレッド安全に解決する。
            contexts = [c.context for c in dataset]
            max_new_tokens = dataset[0].generation_size  # could be none
            return_logits = dataset[0].use_logits
            num_samples = dataset[0].num_samples
            stop_sequence = requests[0].stop_sequence
            max_n = getattr(self.generation_parameters, "max_n", None)

            n_q = len(contexts)

            # 各問の有効 temperature を事前計算 (旧コードの破壊的書き換えと同じ決定規則)。
            effective_temps = []
            for idx in range(n_q):
                preset_temperature = requests[idx].temperature
                original_temperature = self.generation_parameters.temperature
                if original_temperature is None and preset_temperature is not None:
                    effective_temps.append(preset_temperature)
                else:
                    effective_temps.append(original_temperature)

            turn_results_per_q = [[] for _ in range(n_q)]  # turn_results_per_q[idx] = [turn0_results, turn1_results, ...]
            turn_reasoning_per_q = [[] for _ in range(n_q)]  # turn_reasoning_per_q[idx] = [[t0_s0,...], [t1_s0,...], ...]
            num_turns = max((len(c) for c in contexts), default=0)

            for turn in range(num_turns):
                # この波のジョブを構築 (context の {model_response} 埋め込みは main thread で順次実施)。
                jobs = []  # (idx, kwargs for _call_litellm_completion)
                for idx in range(n_q):
                    multi_turn_context_all = contexts[idx]
                    if turn >= len(multi_turn_context_all):
                        continue
                    tmp_turn = 0
                    multi_turn_context = multi_turn_context_all[turn]
                    for i in range(len(multi_turn_context)):
                        if "model_response" in multi_turn_context[i]["content"]:
                            multi_turn_context[i]["content"] = multi_turn_context[i]["content"].format(
                                model_response=turn_results_per_q[idx][tmp_turn][0]
                            )
                            tmp_turn += 1

                    eff_temp = effective_temps[idx]
                    # temperature=0 のときは N 回生成するのは無駄なので n=1 で生成し後で num_samples 個複製
                    target_samples = 1 if (eff_temp is not None and eff_temp == 0) else num_samples
                    common = dict(
                        prompt=multi_turn_context,
                        return_logits=return_logits,
                        max_new_tokens=max_new_tokens,
                        stop_sequence=stop_sequence,
                        override_temperature=eff_temp,
                    )
                    # max_n < target_samples のタスクは n=1 ジョブ × target_samples に分割 (旧 __call_api と同一)。
                    if max_n is not None and max_n < target_samples:
                        for _ in range(target_samples):
                            jobs.append((idx, dict(common, n=1)))
                    else:
                        jobs.append((idx, dict(common, n=target_samples)))

                if not jobs:
                    continue

                def _run(job):
                    job_idx, kwargs = job
                    return job_idx, self._call_litellm_completion(**kwargs)

                # 波内の全ジョブを CONCURRENT_CALLS 本で並列実行 (in-flight = CONCURRENT_CALLS 一定)。
                per_idx_responses = {idx: [] for idx, _ in jobs}
                with ThreadPoolExecutor(self.CONCURENT_CALLS) as executor:
                    for job_idx, resp in tqdm(
                        executor.map(_run, jobs),
                        total=len(jobs),
                        desc=f"MT turn {turn + 1}/{num_turns}",
                        leave=False,
                    ):
                        per_idx_responses[job_idx].append(resp)

                # 問単位に再集約してターン結果を確定 (分割したものは merge、単発はそのまま)。
                for idx, resps in per_idx_responses.items():
                    response = resps[0] if len(resps) == 1 else merge_model_responses(resps)
                    eff_temp = effective_temps[idx]
                    if eff_temp is not None and eff_temp == 0:
                        gen_text = response.choices[0].message.content
                        tmp_results = [gen_text] * num_samples
                        if self.reasoning_parser is not None:
                            gen_reasoning = getattr(response.choices[0].message, "reasoning_content", None) or None
                            tmp_reasonings: list[str | None] = [gen_reasoning] * num_samples
                    else:
                        tmp_results = [choice.message.content for choice in response.choices]
                        if self.reasoning_parser is not None:
                            tmp_reasonings = [
                                getattr(choice.message, "reasoning_content", None) or None
                                for choice in response.choices
                            ]

                    # max_gen_text_lengthで文字列をleft truncate（vllm_model.pyと同様の処理）
                    max_gen_text_length = requests[idx].max_gen_text_length
                    if max_gen_text_length is not None:
                        for i, text in enumerate(tmp_results):
                            if text is not None and len(text) > max_gen_text_length:
                                logger.warning(f"Truncating generated text to {max_gen_text_length} characters.")
                                tmp_results[i] = text[:max_gen_text_length]
                    turn_results_per_q[idx].append(tmp_results)
                    if self.reasoning_parser is not None:
                        turn_reasoning_per_q[idx].append(tmp_reasonings)

            # 問順 (idx 順) に結果を構築 (dataset.get_original_order が元の順序へ戻す)。
            for idx in range(n_q):
                results.append(
                    GenerativeMultiturnResponse(
                        result=turn_results_per_q[idx],
                        reasoning_content=turn_reasoning_per_q[idx] if self.reasoning_parser is not None else None,
                        input_tokens=[],
                        generated_tokens=[],
                        truncated_tokens_count=0,
                        padded_tokens_count=0,
                    )
                )

        return dataset.get_original_order(results)

    @property
    def tokenizer(self):
        return self._tokenizer

    def _encode(self, text: str):
        enc = encode(model=self.model, text=text)
        if hasattr(enc, "ids"):
            return enc.ids
        return enc

    def tok_encode(self, text: str | list[str]):
        if isinstance(text, list):
            if isinstance(text[0], list):
                toks = [[self._encode(t["content"]) for t in sublist] for sublist in text]
                toks = [tok for sublist in toks for tok in sublist]
            else:
                toks = [self._encode(t["content"]) for t in text]
                toks = [tok for tok in toks if tok]
            return toks
        return self._encode(text)

    @property
    def add_special_tokens(self) -> bool:
        return False

    @property
    def max_length(self) -> int:
        """Return the maximum sequence length of the model."""
        return 4096

    def loglikelihood(
        self, requests: list[LoglikelihoodRequest], override_bs: Optional[int] = None
    ) -> list[LoglikelihoodResponse]:
        """Tokenize the context and continuation and compute the log likelihood of those
        tokenized sequences.
        """
        raise NotImplementedError

    def loglikelihood_rolling(
        self, requests: list[LoglikelihoodRollingRequest], override_bs: Optional[int] = None
    ) -> list[LoglikelihoodResponse]:
        """This function is used to compute the log likelihood of the context for perplexity metrics."""
        raise NotImplementedError

    def loglikelihood_single_token(
        self, requests: list[LoglikelihoodSingleTokenRequest], override_bs: Optional[int] = None
    ) -> list[LoglikelihoodSingleTokenResponse]:
        """Tokenize the context and continuation and compute the log likelihood of those
        tokenized sequences.
        """
        raise NotImplementedError
