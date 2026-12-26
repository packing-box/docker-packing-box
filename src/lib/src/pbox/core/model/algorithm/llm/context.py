# -*- coding: UTF-8 -*-
from tinyscript import logging


__all__ = ["get_context"]


def get_context(context_manager, **kwargs):
    """ Context factory, instantiating the strategy matching a 'context_manager' classifier parameter value.

    Parameters
    ----------
    context_manager : str
        One of 'none', 'messages', 'kv_cache', 'llama_state' (see :class:`~.LLMBinaryClassifier`'s 'context_manager'
         parameter) ; 'messages' gives a :class:`ConversationContext`, growing with every prediction.

    Keyword arguments: 'backend' (the :class:`~.backend.LLM`), 'prefix' (the fixed start of the full prompt, i.e. before
     the sample), 'head' (the template's part before the sample) and 'logger'.
    """
    c = {'none': NullContext, 'messages': ConversationContext, 'kv_cache': KVCacheContext,
         'llama_state': LlamaStateContext}
    try:
        cls = c[cm := context_manager]
    except KeyError:
        raise ValueError(f"unknown context manager '{cm}' (should be one of: {', '.join(c.keys())})")
    return cls(**kwargs)


class BaseContext:
    """ Base class for context management strategies, controlling how state shared across successive per-sample LLM
         calls (system prompt, schema description, few-shot examples, conversation history) is primed, kept and,
         where relevant, grown between predictions.
    
    Parameters
    ----------
    logger : Logger, default=None
        Logger to report context lifecycle events (cache setup, ...).
    """
    def __init__(self, logger=None, prefix=None, **kwargs):
        self.logger = logger or logging.getLogger("llm")
        self._messages = []
    
    def restore(self, *args, **kwargs):
        pass
    
    def render(self):
        """ Render the current messages as a plain text block to be prepended to the per-sample prompt. """
        if len(self.messages) == 0:
            return ""
        if len(self.messages) > 0:
            if isinstance(m := self.messages[0], str):
                return "\n".join(self.messages)
            elif isinstance(m, tuple) and len(m) == 2:
                return "".join(f"{role.capitalize()}: {content}\n" for role, content in self.messages)
        raise ValueError("unknown messages format (should be either list of strings or list of tuples (role, content)")
    
    def trim(self, count, budget):
        """ Called before every per-sample inference to keep the full prompt within the context window ; no-op unless
             the context grows a history.
        
        :param count:  function returning the number of tokens of the full prompt
        :param budget: maximum number of tokens of the full prompt
        """
        pass
    
    def turn(self, body):
        """ The user's message for a sample's prompt body ; the whole body unless the context grows a history. """
        return body
    
    def update(self, *args, **kwargs):
        pass
    
    @property
    def messages(self):
        return self._messages


class NullContext(BaseContext):
    """ No state kept from one sample to another ; every prompt is self-contained, i.e. built from the template alone,
         which may still provide the same few-shot examples at each classification, and evaluated from scratch. """
    def restore(self, llm):
        """ Called before every per-sample inference to discard what the previous one evaluated. """
        llm.model.reset()


class MessageContext(BaseContext):
    """ Keep a fixed list of turns (i.e. few-shot examples) and render them ahead of every prompt. """
    def __init__(self, messages=None, **kwargs):
        super().__init__(**kwargs)
        self._messages.extend(messages or [])


class ConversationContext(MessageContext):
    """ Grow the message history with every prediction, turning the per-sample calls into a single, ever-growing
         conversation (context_manager='messages' ; see :func:`get_context`). Its first turn holds the whole prompt
         (instructions, schema, examples and sample) and the next ones only the part about their sample, i.e. from
         the last paragraph of the template before the sample (e.g. "Sample:"). When the conversation no longer fits in
         the context window, its oldest turns but the first one are dropped.
    
    :param head: the template's part before the sample
    """
    def __init__(self, head="", **kwargs):
        super().__init__(**kwargs)
        self.__head = head or ""
        i = self.__head.rfind("\n\n")
        self.__cut = i + 2 if i >= 0 else len(self.__head)
    
    def trim(self, count, budget):
        """ Once the full prompt exceeds the budget, drop the oldest turns but the first one (holding the instructions)
             until it takes at most half of it, so that the history (whose evaluation gets invalidated by each trimming)
             is trimmed once in a while rather than at every sample. """
        if len(self._messages) <= 2 or count() <= budget:
            return
        n = len(self._messages)
        while len(self._messages) > 2 and count() > budget // 2:
            del self._messages[2:4]  # one (user, assistant) turn
        self.logger.debug(f"Conversation exceeding {budget} tokens ; dropped its {(n - len(self._messages)) // 2} "
                          f"oldest turns after the first one, {len(self._messages) // 2} left")
    
    def turn(self, body):
        """ The user's message for a sample's prompt body: the whole body for the first turn, then only the part about
             the sample. """
        if len(self._messages) == 0 or not self.__head or not body.startswith(self.__head):
            return body
        return body[self.__cut:]
    
    def update(self, user, assistant):
        """ Record a completed (user, assistant) turn, 'user' being the sample's prompt body. """
        self._messages.extend([("user", self.turn(user)), ("assistant", assistant)])


class KVCacheContext(MessageContext):
    """ Rely on the KV cache that llama.cpp keeps from the previous call: the longest prefix shared by the previous
         and the new prompt (i.e. the system prompt, schema and few-shot examples, all but the sample) is not evaluated
         again, both for completions and for next-token logits (see :meth:`~.backend.LLM.next_token_logits`). That
         prefix is still part of every per-sample prompt, as rendered from the template ; only its evaluation is
         reused, which is where the speedup comes from, the same prefix recurring across samples.
    
    NB: llama-cpp-python's ``LlamaRAMCache`` is not used, as it would only add a copy of the state after every call,
         the previous prompt being already the best prefix to reuse.
    """
    pass


class LlamaStateContext(MessageContext):
    """ Explicitly prime and restore the llama.cpp KV cache state for the shared prompt prefix (system prompt, schema,
         few-shot examples), instead of relying on llama.cpp's own hash-based longest-prefix lookup
         (:class:`KVCacheContext`). The prefix is tokenized and evaluated once, on instantiation, and the resulting
         state (``llama_cpp.llama.LlamaState``) is saved ; that same single state is then force-loaded via
         ``Llama.load_state()`` before every per-sample call ('restore'), deterministically resetting the backend to
         just after the shared prefix regardless of what the previous call left it in, instead of trusting the
         longest-prefix match against whatever happens to still be resident. The prefix is still part of every
         per-sample prompt, as rendered from the template, but since its tokens already sit in the backend's restored
         KV cache, only the per-sample suffix actually gets (re-)evaluated.

    Unlike :class:`KVCacheContext`, no new state gets appended to a growing cache on every call ; a single state is
     primed once and reused, so there is no eviction/capacity to configure.
    """
    def __init__(self, backend=None, prefix="", **kwargs):
        super().__init__(**kwargs)
        self.__state = None
        if prefix := (prefix or self.render()):
            model = backend.model
            model.reset()
            # tokenized as the per-sample prompts are, otherwise special tokens (i.e. chat template markers) would not
            #  match and the primed state would never be reused
            model.eval(backend.tokenize(prefix))
            self.__state = model.save_state()
            self.logger.debug(f"Primed llama.cpp KV cache state for a {model.n_tokens}-token prefix")
    
    def restore(self, llm):
        """ Called before every per-sample inference to put the backend into the right state. """
        if self.__state is not None:
            llm.model.load_state(self.__state)

