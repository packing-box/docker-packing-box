# -*- coding: UTF-8 -*-
from functools import lru_cache

import numpy as np
from tinyscript.helpers import positive_int


__all__ = ["LLM"]


# when the configured token is empty, None lets huggingface_hub fall back to HF_TOKEN or the locally saved token
_HF_TOKEN = lambda: config['huggingface_token'] or None


@lru_cache
def _chat_formatter(template, bos_token, eos_token):
    from llama_cpp.llama_chat_format import Jinja2ChatFormatter
    return Jinja2ChatFormatter(template=template, bos_token=bos_token, eos_token=eos_token, add_generation_prompt=True)


class LLM:
    """ Abstraction for LLM providing a text generation method.
    
    Attributes
    ----------
    model : Llama object, default=None
        The LLM backend model's object ; when calling this read-only property, the model is lazily loaded.

    n_context_train : int or None
        The model's own trained context window, as read from its metadata.

    tokenizer : Llama object
        The object for tokenizing and reading the model's metadata ; it is the model itself once loaded and, before,
         its vocabulary only (i.e. without loading its weights nor allocating its context window) as long as the
         context window is not sized (i.e. n_context="auto", for sizing it from the prompts).
    
    Parameters
    ----------
    n_context : int or "auto", default="auto"
        The maximum number of tokens to be considered in the context ; when "auto", the underlying llama.cpp context
         is created with ``n_ctx=0``, which makes it size itself to the loaded model's own trained context window
         (``n_ctx_train``) ; the resolved value is then read back so that :attr:`n_context` reflects the actual
         number of tokens once the model is loaded.

    n_threads : int, default=config['nbr_threads']
        The number of threads to allocate to LLM text generation.

    logits_all : bool, default=False
        Whether llama.cpp shall keep the logits of every token, which is required for getting log-probabilities
         from :meth:`complete`.

    seed : int, default=None
        The seed of llama.cpp's sampling ; when None, llama.cpp picks a random one.

    path : str
        The reference to the LLM, relative to the configured 'llm_cache' ; it is either:
        - a GGUF file, existing in the cache or to be downloaded from the Hugging Face Hub (formatted as
           '[owner]/[repository]/[filename].gguf'), into '[llm_cache]/[owner]/[repository]/[filename].gguf'
        - a model in the original Hugging Face format (i.e. with .safetensors files), either a folder of the cache or a
           repository of the Hugging Face Hub (formatted as '[owner]/[repository]', or as the path to one of its
           .safetensors files), downloaded into '[llm_cache]/[owner]/[repository]' ; it is then converted to GGUF with
           llama.cpp's conversion script (see the 'llama_cpp' setting) and quantized according to the
           'llm_quantization' setting, into '[llm_cache]/[owner]/[repository]/[repository].[quantization].gguf'
        Once resolved, it points to the GGUF file to be loaded.
    """
    def __init__(self, repo_id_or_path, n_context=None, n_threads=None, logits_all=False, seed=None, logger=None):
        self.__llm = self.__vocab = None
        self.logits_all, self.seed = logits_all, seed
        self.n_context = n_context or "auto"
        self.n_threads = n_threads or config['nbr_threads']
        self.path = repo_id_or_path
        self.logger = logger
    
    def answer_token_ids(self, classify):
        """ Scan the vocabulary for the tokens standing for answers, whatever their form (i.e. with or without a leading
             space marker, depending on the tokenizer).
        
        :param classify: function mapping a token's text to the index of the answer it stands for, None otherwise
        :return:         dictionary mapping answer indices to lists of token ids
        """
        m, ids = self.tokenizer, {}
        for i in range(m.n_vocab()):
            try:
                t = m.detokenize([i]).decode("utf-8")
            except UnicodeDecodeError:  # partial UTF-8 byte tokens
                continue
            if (a := classify(t)) is not None:
                ids.setdefault(a, []).append(i)
        return ids
    
    def complete(self, prompt, max_tokens=None, temperature=None, grammar=None, logprobs=None):
        """ Run inference and return the first choice, holding the generated 'text' and, if 'logprobs' is set (requires
             logits_all=True), the 'logprobs' with the 'logprobs' most likely tokens at each generated position.

        :param grammar: GBNF grammar constraining the generated text
        """
        kw = {} if grammar is None else {'grammar': self.grammar(grammar)}
        if logprobs:
            kw['logprobs'] = logprobs
        return self.model(prompt, max_tokens=max_tokens or config['max_output_tokens'],
                          temperature=config['temperature'] if temperature is None else temperature, echo=False,
                          **kw)['choices'][0]
    
    def next_token_logits(self, prompt):
        """ Evaluate the prompt without generating anything and return the logits of the next token. """
        m, tokens = self.model, self.tokenize(prompt)
        # reuse the longest prefix already evaluated (i.e. from a restored state or the previous call), leaving at
        #  least the last token to be evaluated so that its logits get computed
        n = 0
        for a, b in zip(m.input_ids[:m.n_tokens], tokens[:-1]):
            if a != b:
                break
            n += 1
        m.n_tokens = n
        m.eval(tokens[n:])
        # NB: unless logits_all=True, Llama.eval no longer saves the logits into Llama.scores (since llama-cpp-python
        #      0.3, sampling is done in llama.cpp's sampler), hence they are read directly from the context
        from llama_cpp import llama_get_logits_ith
        return np.ctypeslib.as_array(llama_get_logits_ith(m.ctx, -1), shape=(m.n_vocab(),)).astype(float)
    
    def tokenize(self, text):
        """ Tokenize a prompt as llama.cpp does for completions (i.e. with the BOS token and the special tokens, such as
             the chat template's markers), so that its tokens match the KV cache's ones. """
        return self.tokenizer.tokenize(text.encode("utf-8"), add_bos=True, special=True)
    
    def token_text(self, token):
        """ Text of a single token (special tokens included, partial UTF-8 bytes replaced). """
        return self.tokenizer.detokenize([token], special=True).decode("utf-8", errors="replace")
    
    @property
    def chat_template(self):
        """ Chat template embedded in the GGUF file, if any. """
        return self.tokenizer.metadata.get("tokenizer.chat_template")
    
    def chat_prompt(self, messages):
        """ Render messages ({'role': ..., 'content': ...}) with the model's chat template, ending with what precedes
             the assistant's answer. """
        m = self.tokenizer
        bos, eos = [m.detokenize([t], special=True).decode("utf-8", errors="ignore") if t != -1 else "" \
                    for t in (m.token_bos(), m.token_eos())]
        prompt = _chat_formatter(self.chat_template, bos, eos)(messages=messages).prompt
        # the BOS token is added when tokenizing the prompt, hence it shall not be part of its text
        return prompt[len(bos):] if bos and prompt.startswith(bos) else prompt
    
    def __fetch(self):
        """ Make the GGUF file available, i.e. converted or downloaded if relevant. """
        if self.path.exists():
            return
        if self.source is not None:
            self.__convert()
            return
        try:
            from huggingface_hub import hf_hub_download as dl
            from tinyscript.helpers import Path
            if self.logger:
                self.logger.info(f"Model '{self.file}' not found in cache, downloading from '{self.repo}'...")
            self.__path = Path(dl(repo_id=self.repo, filename=self.file, token=_HF_TOKEN(),
                                  local_dir=config['llm_cache'].joinpath(self.repo)))
        except Exception as exc:
            raise RuntimeError(f"Failed to download model '{self.file}' from '{self.repo}':"
                               f" {exc}\nYou can also place the GGUF file manually at: {self.path}") from exc
    
    def __getstate__(self):
        """ The loaded model is not pickled ; it gets lazily reloaded on first use (see :attr:`model`). """
        state = self.__dict__.copy()
        state['_LLM__llm'] = state['_LLM__vocab'] = None
        return state
    
    @property
    def model(self):
        """ Model object, (lazily down)loaded on first use. """
        if self.__llm is None:
            from llama_cpp import Llama
            self.__fetch()
            if self.logger:
                self.logger.debug(f"Loading model '{self.file}' ({self.n_context} context tokens ; {self.n_threads} "
                                  "threads)")
            auto = self.__n_ctx == "auto"
            kw = {} if self.seed is None else {'seed': self.seed}
            self.__llm = Llama(model_path=str(self.path), n_ctx=0 if auto else self.__n_ctx, n_threads=self.__n_threads,
                               logits_all=self.logits_all, verbose=config['llama_verbose'], **kw)
            self.__vocab = None  # the model now serves as the tokenizer
            if auto:
                self.__n_ctx = self.__llm.n_ctx()  # llama.cpp resolved n_ctx=0 to the model's n_ctx_train
                if self.logger:
                    self.logger.debug(f"Auto-selected context window: {self.__n_ctx} tokens "
                                      f"(model's native n_ctx_train)")
        return self.__llm
    
    @property
    def n_context_train(self):
        md = self.tokenizer.metadata
        try:
            return int(md[f"{md.get('general.architecture')}.context_length"])
        except (KeyError, ValueError):
            return None
    
    @property
    def n_context(self):
        return self.__n_ctx

    @n_context.setter
    def n_context(self, tokens):
        if tokens != "auto":
            positive_int(tokens, zero=False)
        self.__n_ctx = tokens
        self.__llm = None  # force resetting Llama instance with the new 'n_context' at next invocation of self.model

    @property
    def n_threads(self):
        return self.__n_threads

    @n_threads.setter
    def n_threads(self, threads):
        positive_int(threads, zero=False)
        self.__n_threads = threads
        self.__llm = None  # force resetting Llama instance with the new 'n_threads' at next invocation of self.model
    
    @property
    def path(self):
        return self.__path
    
    @path.setter
    def path(self, repo_id_or_path):
        if repo_id_or_path is None:
            raise ValueError("No model specified")
        ref, root = str(repo_id_or_path).strip("/"), config['llm_cache']
        p = root.joinpath(ref)
        self.__llm, self.__vocab, self.repo, self.source = None, None, None, None
        # case 1: GGUF file
        if p.suffix == ".gguf" or p.is_file() and p.suffix != ".safetensors":
            self.__path, self.file = p, p.basename
            if not p.exists():
                # Hugging Face Hub reference: [owner]/[repository]/[filename]
                if len(l := ref.split("/")) == 3 and all(len(s) > 0 for s in l):
                    from huggingface_hub import file_exists
                    repo, file = "/".join(l[:2]), l[2]
                    if file_exists(repo, file, token=_HF_TOKEN()):
                        self.repo, self.file = repo, file
                    else:
                        raise ValueError(f"Model '{repo_id_or_path}' does not exist on Hugging Face Hub")
                else:
                    raise OSError(f"Model '{self.path}' does not exist locally")
            return
        # case 2: model in the original Hugging Face format, to be converted to GGUF (a .safetensors file stands for its
        #          whole folder or repository)
        if p.suffix == ".safetensors":
            p, ref = p.parent, ref.rsplit("/", 1)[0]
        self.__path = p.joinpath(f"{p.basename}.{config['llm_quantization']}.gguf")
        self.file = self.__path.basename
        if self.__path.exists():  # already converted
            return
        self.source = p
        if p.is_dir() and any(p.glob("*.safetensors")):
            if not p.joinpath("config.json").exists():
                raise ValueError(f"Model folder '{p}' has no config.json")
        elif len(l := ref.split("/")) == 2 and all(len(s) > 0 for s in l):
            from huggingface_hub import repo_exists
            if not repo_exists(ref, token=_HF_TOKEN()):
                raise ValueError(f"Model folder '{p}' holds no .safetensors file" if p.is_dir() else
                                 f"Repository '{ref}' does not exist on Hugging Face Hub")
            self.repo = ref
        else:
            raise OSError(f"Model folder '{p}' does not exist locally or holds no .safetensors file")
    
    def __convert(self):
        """ Convert a model in the original Hugging Face format to GGUF (downloading it first if relevant) with
             llama.cpp's conversion script, then quantize it according to the 'llm_quantization' setting. """
        import ctypes, subprocess, sys
        l, src, q = self.logger, self.source, config['llm_quantization']
        if self.repo is not None and not any(src.glob("*.safetensors")):
            from huggingface_hub import snapshot_download
            if l:
                l.info(f"Model '{self.repo}' not found in cache, downloading from the Hugging Face Hub...")
            # only the configuration, the tokenizer and the .safetensors weights are needed
            snapshot_download(repo_id=self.repo, local_dir=str(src), token=_HF_TOKEN(),
                              allow_patterns=["*.json", "*.safetensors", "*.model", "*.tiktoken", "*.txt"])
            if not any(src.glob("*.safetensors")):
                raise ValueError(f"Repository '{self.repo}' has no .safetensors file")
        if not (script := config['llama_cpp'].joinpath("convert_hf_to_gguf.py")).exists():
            raise OSError(f"llama.cpp's conversion script not found at '{script}' (see the 'llama_cpp' setting)")
        # types supported by the conversion script are directly output, others require quantizing an intermediate file
        direct = q in ["F32", "F16", "BF16", "Q8_0"]
        out = self.path if direct else self.path.parent.joinpath(f"{src.basename}.intermediate.gguf")
        if l:
            l.info(f"Converting '{src}' to GGUF{['', f' ({q})'][direct]}...")
        # the conversion script's requirements pin versions that may conflict with pbox's ones, hence they can be
        #  installed in a dedicated virtual environment (as in the Docker image)
        python = str(py) if (py := config['llama_cpp'].joinpath(".venv", "bin", "python")).exists() else sys.executable
        r = subprocess.run([python, str(script), str(src), "--outfile", str(out),
                            "--outtype", q.lower() if direct else "auto"],
                           capture_output=not config['llama_verbose'], text=True)
        if r.returncode != 0:
            out.remove(error=False)
            raise RuntimeError(f"Conversion of '{src}' to GGUF failed" + [f":\n{(r.stderr or '')[-2000:]}", ""][
                               config['llama_verbose']])
        if not direct:
            import llama_cpp as lc
            if l:
                l.info(f"Quantizing to {q}...")
            params = lc.llama_model_quantize_default_params()
            params.ftype, params.nthread = getattr(lc, f"LLAMA_FTYPE_MOSTLY_{q}"), self.n_threads
            try:
                if lc.llama_model_quantize(str(out).encode(), str(self.path).encode(), ctypes.byref(params)) != 0:
                    self.path.remove(error=False)
                    raise RuntimeError(f"Quantization of '{out}' to {q} failed")
            finally:
                out.remove(error=False)
        if l:
            l.info(f"Model converted to '{self.path}'")
        self.source = None
    
    @property
    def tokenizer(self):
        # once the context window is sized, the model gets loaded anyway
        if self.__llm is not None or self.__n_ctx != "auto":
            return self.model
        if self.__vocab is None:
            from llama_cpp import Llama
            self.__fetch()
            self.__vocab = Llama(model_path=str(self.path), vocab_only=True, verbose=config['llama_verbose'])
        return self.__vocab
    
    @staticmethod
    @lru_cache
    def grammar(gbnf):
        """ Compile (once) a GBNF grammar. """
        from llama_cpp import LlamaGrammar
        return LlamaGrammar.from_string(gbnf, verbose=config['llama_verbose'])
    
    @staticmethod
    def list():
        """ List cached models as references relative to the configured 'llm_cache'. """
        if not (root := config['llm_cache']).is_dir():
            return []
        return sorted(str(p.relative_to(root)) for p in root.rglob("*.gguf") if p.is_file())

