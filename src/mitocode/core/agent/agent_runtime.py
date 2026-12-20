"""Core streaming loop that drives a single agent session."""

import asyncio
import inspect
from typing import AsyncGenerator, Dict, Any

from .agent_session import AgentSession, _ToolResultMessageBlock

from mitocode.core.tool.builtin.context import current_agent_id


class AgentRuntime:
    """Stateless executor that streams LLM responses and runs tool calls.

    All methods are static; mutable state lives entirely in the
    :class:`AgentSession` passed to :meth:`run`.
    """

    @staticmethod
    async def _invoke_tool(tool_func, func_args):
        if inspect.iscoroutinefunction(tool_func):
            return await tool_func(**func_args)

        result = await asyncio.to_thread(tool_func, **func_args)
        if asyncio.iscoroutine(result):
            return await result
        return result

    @staticmethod
    async def run(session: AgentSession) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Main interaction loop for *session*: streams responses, handles tool
        calls, and yields events.

        Yields:
            Dict[str, Any]: A dictionary containing the event type and associated data.

            Events:
            --------------------
            - system.cancelled:
                Sent if the run is manually cancelled.
                Format: {"event": "system.cancelled"}

            - agent.text:
                Streaming text delta from the assistant.
                Format: {"event": "agent.text", "delta": str}

            - agent.reasoning:
                Streaming reasoning delta from a thinking model. The delta is
                also persisted onto the session's pending buffer for replay in
                the next request; this event drives the UI preview only.
                Format: {"event": "agent.reasoning", "delta": str}

            - agent.tool_call.header:
                Initializes a tool call with its ID and name.
                Format: {"event": "agent.tool_call.header", "id": str, "name": str}

            - agent.tool_call.delta:
                Streaming argument chunks for a specific tool call.
                Format: {"event": "agent.tool_call.delta", "id": str, "delta": str}

            - system.finished.tool_calls:
                Signal that the LLM has finished proposing tool calls and
                execution begins.
                Format: {"event": "system.finished.tool_calls"}

            - agent.tool_call.execution:
                Indicates a tool is currently being invoked.
                Format: {"event": "agent.tool_call.execution", "id": str, "name": str, "args": dict}

            - agent.tool_call.result:
                The output/return value from an executed tool.
                Format: {"event": "agent.tool_call.result", "id": str, "success": bool, "result": str}

            - system.finished.standard:
                Signal that the agent has finished the current conversation
                turn (stop/length).
                Format: {"event": "system.finished.standard", "reason": str}
        """
        while True:
            if session.is_cancelled():
                yield {"event": "system.cancelled"}
                break

            # Safe injection point: before a model request starts.  Nothing is
            # streaming yet and no tool is executing, so draining events here
            # cannot interleave with either forbidden phase.
            session.inject_pending_system_events()
            if session.is_cancelled():
                # A delivery callback may have cancelled the session while it
                # ran; do not issue a model request after that cancellation.
                yield {"event": "system.cancelled"}
                break
            standard_messages = session.build_standard_context()
            stream = await session.provider.chat(
                tools=session.tool_schemas if session.tool_schemas else None,
                messages=standard_messages,
            )

            tool_calls_dict = {}
            active_tool_blocks = {}
            stream_finished_reason = None
            stream_cancelled = False

            async for chunk in stream:
                # Check for cancellation during the stream loop
                if session.is_cancelled():
                    yield {"event": "system.cancelled"}
                    stream_cancelled = True
                    break

                if not getattr(chunk, "choices", None):
                    continue

                delta = chunk.choices[0].delta
                finish_reason = chunk.choices[0].finish_reason

                # 0. Handle Reasoning (display event + persisted for replay)
                reasoning_delta = getattr(delta, "reasoning_content", None) or getattr(
                    delta, "reasoning", None
                )
                if isinstance(reasoning_delta, str) and reasoning_delta:
                    session.append_reasoning_delta(reasoning_delta)
                    yield {"event": "agent.reasoning", "delta": reasoning_delta}

                # 1. Handle Text
                if getattr(delta, "content", None):
                    session.append_assistant_delta(delta.content)
                    yield {"event": "agent.text", "delta": delta.content}

                # 2. Handle Tools
                if getattr(delta, "tool_calls", None):
                    for tool_call_chunk in delta.tool_calls:
                        index = tool_call_chunk.index

                        if index not in tool_calls_dict:
                            tool_calls_dict[index] = {"id": "", "name": ""}

                        if getattr(tool_call_chunk, "id", None):
                            tool_calls_dict[index]["id"] += tool_call_chunk.id
                            # Keep the block in sync if it was already created with a
                            # partial ID (ID can be spread across multiple chunks).
                            if index in active_tool_blocks:
                                active_tool_blocks[index].id = tool_calls_dict[index][
                                    "id"
                                ]

                        if getattr(tool_call_chunk, "function", None) and getattr(
                            tool_call_chunk.function, "name", None
                        ):
                            tool_calls_dict[index][
                                "name"
                            ] += tool_call_chunk.function.name

                            if index not in active_tool_blocks:
                                call_id = tool_calls_dict[index]["id"]
                                call_name = tool_calls_dict[index]["name"]
                                block = session.append_tool_call_block(
                                    call_name, call_id
                                )
                                active_tool_blocks[index] = block
                                yield {
                                    "event": "agent.tool_call.header",
                                    "id": call_id,
                                    "name": call_name,
                                }
                            else:
                                # Name can also be spread across multiple chunks.
                                active_tool_blocks[index].name = tool_calls_dict[index][
                                    "name"
                                ]

                        if getattr(tool_call_chunk, "function", None) and getattr(
                            tool_call_chunk.function, "arguments", None
                        ):
                            arg_delta = tool_call_chunk.function.arguments
                            if index in active_tool_blocks:
                                active_tool_blocks[index].append_argument_chunk(
                                    arg_delta
                                )
                            yield {
                                "event": "agent.tool_call.delta",
                                "id": tool_calls_dict[index].get("id"),
                                "delta": arg_delta,
                            }

                if finish_reason:
                    stream_finished_reason = finish_reason

            # Break out entirely if we hit a cancel event while streaming
            if session.is_cancelled():
                # The in-stream branch has already yielded its event; emitting
                # again here would duplicate it. Only cover the case where the
                # cancel landed after the final chunk, which otherwise ended the
                # run silently with neither a cancelled nor a finished event.
                if not stream_cancelled:
                    yield {"event": "system.cancelled"}
                break

            # 3. Handle End of Stream
            if stream_finished_reason == "tool_calls":
                yield {"event": "system.finished.tool_calls"}

                # Execute and gather results
                for block in active_tool_blocks.values():
                    block.finish()

                completed: set[str] = set()
                try:
                    for block in active_tool_blocks.values():
                        func_name = block.name
                        func_args = block.parameter
                        success = False

                        yield {
                            "event": "agent.tool_call.execution",
                            "id": block.id,
                            "name": func_name,
                            "args": func_args,
                        }

                        if block.parse_error:
                            result_str = f"Invalid JSON Format. {block.parse_error}"
                        elif func_name in session.tools_map:
                            tool_func = session.tools_map[func_name]
                            try:
                                current_agent_id.set(session.agent_id)
                                result = await AgentRuntime._invoke_tool(
                                    tool_func, func_args
                                )
                                result_str = str(result)
                                success = True
                            except TypeError as e:
                                result_str = f"Invalid argument. {str(e)}"
                            except Exception as e:
                                result_str = f"Error executing tool: {str(e)}"
                        else:
                            result_str = f"Error: Tool '{func_name}' is not registered."

                        session.messages.append(
                            _ToolResultMessageBlock(
                                tool_call_id=block.id,
                                result=result_str,
                                success=success,
                            )
                        )
                        completed.add(block.id)
                        yield {
                            "event": "agent.tool_call.result",
                            "id": block.id,
                            "success": success,
                            "result": result_str,
                        }
                except BaseException:
                    for block in active_tool_blocks.values():
                        if block.id not in completed:
                            session.messages.append(
                                _ToolResultMessageBlock(
                                    tool_call_id=block.id,
                                    result="Error: interrupted by user.",
                                    success=False,
                                )
                            )
                    raise

                # Seal unclaimed reasoning only AFTER the tool results are in
                # the history: a `tool` message must directly follow its
                # `tool_calls` assistant message, so a sealed message sandwiched
                # between them would be rejected by strict OpenAI-compatible
                # endpoints. Sealed here it becomes a valid trailing assistant
                # message before the next round.
                session.seal_round_reasoning()

                # Safe injection point: every tool call of this round has
                # returned and its result is in the history.  Draining here
                # keeps the OpenAI role order valid — all `tool` messages
                # directly follow their assistant `tool_calls`, and the
                # System Event user prompt comes after the whole batch.  A
                # cancellation requested while a tool was running suppresses
                # injection so the loop's next iteration can stop cleanly.
                if not session.is_cancelled():
                    session.inject_pending_system_events()

                # Loop continues back to `while True` to submit the tool
                # execution results back to the LLM.
                continue

            # Standard Stops
            if stream_finished_reason in ["stop", "length", "content_filter"]:

                yield {
                    "event": "system.finished.standard",
                    "reason": stream_finished_reason,
                }
                session.seal_round_reasoning()

                # A consumer may cancel while handling finished.standard;
                # that cancellation must win over injecting anything new.
                if session.is_cancelled():
                    yield {"event": "system.cancelled"}
                    break

                # The turn just went idle.  Any System Event that arrived
                # while the model was streaming is injected now; the loop
                # continues so the agent can act on it inside the same run.
                # With nothing pending the run ends as before.
                if session.inject_pending_system_events():
                    continue
                break
