# -*- coding: UTF-8 -*-
from tinyscript import logging, re
import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Integral, Interval, Real, StrOptions
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from .backend import LLM
from .context import get_context
from .prompt import Prompt, SAMPLE_MARKER
from ....executable import Features
from .....helpers.rendering import progress_bar


__all__ = ["LLMBinaryClassifier"]

# answers, in the order of the columns of the probabilities array: not packed (0), packed (1), unknown
_ANSWERS = "NY?"
_ANSWER_WORDS = ({"n", "no", "not", "unpacked", "false"}, {"y", "yes", "packed", "true"}, {"?"})
_ANSWER_TOKENS = ({"n", "no"}, {"y", "yes"}, {"?"})
# n_context="auto": margin added to the longest prompt (e.g. for samples with longer values than the training ones),
#  minimum size for a conversation (context_manager='messages') and granularity of the resolved size
_CTX_HISTORY, _CTX_ROUND, _CTX_SAFETY = 8192, 512, 256
# NB: the optional leading space matters, as most tokenizers have the answer tokens in both forms and models mostly
#      start their answer with the space-prefixed one ; without it, the grammar would force the model into the bare
#      form, i.e. an answer chosen by the form rather than by the sample
_GRAMMARS = {
    'label':      "root ::= \" \"? [YN?]",
    'verbalized': "root ::= \" \"? [YN?] \" \" prob\n"
                  "prob ::= \"0\" (\".\" [0-9] [0-9]?)? | \"1\" (\".0\" \"0\"?)?",
}
# the probability right after the answer (e.g. "Y 0.85", "N, p=0.1"), not any number of the text (e.g. a feature value
#  repeated by an unconstrained answer)
_PROBA = re.compile(r"\W*(?:[a-z]+(?:.packed)?|\?)[\s,:;(=-]*(?:(?:probability|p)\s*[:=]?\s*)?"
                    r"(0(?:\.\d+)?|1(?:\.0+)?|\.\d+)(?![\d.])", re.I)
_TOP_LOGPROBS = 20
_VERBALIZED = "\nInstead of a single character, answer with this character followed by the probability (between 0 and " \
              "1) that the sample is packed, e.g. \"Y 0.85\" or \"N 0.10\"."


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p)).reshape(-1, 1)


class LLMBinaryClassifier(ClassifierMixin, BaseEstimator):
    """LLM-based packing binary classifier.

    No gradient-based training occurs. ``fit`` loads the model into memory and, if relevant, selects the few-shot
     examples and calibrates the probabilities on the labelled training samples. These samples shall then not be used
     for evaluating the classifier, as their labels were seen (pbox holds out a test subset in this case).

    Attributes
    ----------
    answer_ids_ : tuple of lists
        Token ids standing for each answer (not packed, packed, unknown) ; only for proba_method='logits'.

    backend_ : LLM
        The LLM backend model's object.

    calibrator_ : LogisticRegression or IsotonicRegression or None
        The fitted calibrator of the probabilities, if 'calibration' is set.

    classes_ : np.array([0, 1])
        0 is not packed, 1 is packed

    chat_ : bool
        Whether prompts are wrapped with the model's chat template.

    context_ : BaseContext
        The context management strategy instance, primed on 'fit' (see :mod:`.context`).

    n_context_ : int
        The actual number of tokens of the context window.

    prompt_ : Prompt
        The loaded prompt template.

    Parameters
    ----------
    model : str, default=None
        The reference to the model, relative to the configured 'llm_cache' : a GGUF file (cached or to be downloaded
         from the Hugging Face Hub as '[owner]/[repository]/[filename].gguf') or a model in the original Hugging Face
         format (a cached folder or '[owner]/[repository]' with .safetensors files), converted to GGUF on first use
         (see :class:`~.backend.LLM`).

    prompt_template : str, default="zero-shot-with-schema"
        The Jinja2 template of the prompt (see :class:`~.prompt.Prompt`) ; it determines the inference strategy
         through the variables it uses: '{{ schema }}' for describing the features and '{{ examples }}' for
         few-shot examples.

    context_manager : str, default="kv_cache"
        How successive predictions share their evaluation (see :func:`.context.get_context`):
        - 'none':        every prompt is evaluated from scratch (slowest, for reference)
        - 'kv_cache':    llama.cpp reuses the evaluation of the start shared with the previous prompt (i.e. all but the
                          sample), so that only the sample gets evaluated
        - 'llama_state': same, from a state saved once after the shared start and restored before every prediction
        - 'messages':    the predictions form a single conversation, whose first turn holds the whole prompt and the
                          next ones only the sample ; once it exceeds the context window, its oldest turns but the
                          first one are dropped. NB: the model sees its own previous answers, which may bias it.

    few_shots : int, default=0
        Number of training examples, balanced across classes and drawn at random (see 'random_state'), given in the
         prompt (only if the template uses '{{ examples }}').

    n_context : int or "auto", default="auto"
        Number of tokens of the context window ; "auto" sizes it to the prompts (the longest training prompt, the
         generated tokens and a margin, at least 8192 tokens for context_manager='messages'), within the model's own
         trained context window, as a larger window only costs memory.

    max_tokens : int, default=None
        Maximum number of generated tokens ; when None, configured 'max_output_tokens' is used.

    temperature : float, default=None
        Generation temperature ; when None, configured 'temperature' is used.

    feature_format : str, default="plain"
        One of 'plain', 'json', 'yaml', 'markdown'.

    feature_names : list, default=None
        Names of the features, in the order of the columns of X ; when set, these features are imposed to the model.

    float_precision : int, default=None
        Number of decimals for float feature values ; when None, configured 'float_precision' is used.

    proba_method : str, default="logits"
        How probabilities are obtained (each one gives P(not packed), P(packed) and P(unknown), the answers being Y, N
         or ?):
        - 'label':      parse the generated answer, i.e. probabilities are 0 or 1
        - 'logits':     evaluate the prompt and take the softmax of the next-token logits of the tokens standing for
                         Y, N and ?, without generating anything (cheapest and deterministic)
        - 'logprobs':   evaluate the prompt like 'logits', but sum the probabilities of the 20 most likely next tokens
                         standing for an answer, as letters or words (e.g. "Yes", "packed", "Not"), without generating
                         anything
        - 'sampling':   generate 'n_samples' answers and take the frequency of each answer ('n_samples' times the
                         cost ; temperature=1. is used if the temperature is 0)
        - 'verbalized': ask the model for the probability that the sample is packed along with its answer (poorly
                         calibrated) ; the answer decides the class, a probability contradicting it is ignored

    constrained : bool, default=True
        Whether the generated answer is constrained with a grammar to Y, N or ?, optionally preceded by a space
         (followed by a probability for proba_method='verbalized') ; not applicable to proba_method='logits' and
         'logprobs', which generate nothing.

    n_samples : int, default=10
        Number of generated answers per sample for proba_method='sampling'.

    calibration : str, default=None
        One of None, 'sigmoid' (Platt scaling) or 'isotonic' ; when set, the probabilities are calibrated on the
         labelled training samples during 'fit' (which then runs inference on the whole training set).

    random_state : int, RandomState instance or None, default=None
        Seed for drawing the few-shot examples and for llama.cpp's sampling (proba_method='sampling' or a temperature
         above 0), for reproducible results.

    unknown_threshold : float, default=.5
        A sample is predicted as unknown (-1) when P(unknown) is greater than or equal to this threshold.

    use_chat_template : bool, default=True
        Whether the prompt is wrapped with the model's chat template (embedded in the GGUF file), if any ; instruction
         models expect it to answer instead of continuing the text.

    unknown_margin : float, default=.0
        A sample is predicted as unknown (-1) when P(packed) is within this margin around .5 ; with .0, only a
         probability of exactly .5 means unknown. Unknown samples get a probability of .5 from 'predict_proba'.

    Examples
    --------
    >>> from pbox.core.model.algorithm.llm import LLMBinaryClassifier
    >>> from pbox.helpers import make_test_dataset
    >>> X_train, y_train, X_test, y_test = make_test_dataset(2)  # synthetic values, for showing the API only
    >>> clf = LLMBinaryClassifier(
    ...     model="TheBloke/Mistral-7B-Instruct-v0.2-GGUF/mistral-7b-instruct-v0.2.Q4_K_M.gguf",
    ...     feature_names=["entropy", "entropy_code_section"],  # one name per column of X
    ... )
    >>> clf.fit(X_train, y_train)  # doctest: +SKIP
    >>> clf.predict(X_test[:5])  # 0 (not packed), 1 (packed) or -1 (unknown)  # doctest: +SKIP
    >>> clf.predict_proba(X_test[:5])  # (P(not packed), P(packed))  # doctest: +SKIP
    """
    classes_ = np.array([0, 1])
    _parameter_constraints = {
        'model':              [str, None],
        'prompt_template':    [str],
        'context_manager':    [StrOptions({"none", "messages", "kv_cache", "llama_state"})],
        'few_shots':          [Interval(Integral, 0, None, closed="left")],
        'n_context':          [StrOptions({"auto"}), Interval(Integral, 512, None, closed="left")],
        'max_tokens':         [Interval(Integral, 1, None, closed="left"), None],
        'temperature':        [Interval(Real, 0.0, 2.0, closed="both"), None],
        'feature_format':     [StrOptions({"plain", "json", "yaml", "markdown"})],
        'feature_names':      ["array-like", None],
        'float_precision':    [Interval(Integral, 0, None, closed="left"), None],
        'proba_method':       [StrOptions({"label", "logits", "logprobs", "sampling", "verbalized"})],
        'constrained':        ["boolean"],
        'n_samples':          [Interval(Integral, 1, None, closed="left")],
        'calibration':        [StrOptions({"sigmoid", "isotonic"}), None],
        'random_state':       ["random_state"],
        'unknown_threshold':  [Interval(Real, 0., 1., closed="right")],
        'unknown_margin':     [Interval(Real, 0., .5, closed="left")],
        'use_chat_template':  ["boolean"],
    }

    def __init__(self, model=None, prompt_template="zero-shot-with-schema", context_manager="kv_cache", few_shots=0,
                 n_context="auto", max_tokens=None, temperature=None, feature_format="plain", feature_names=None,
                 float_precision=None, proba_method="logits", constrained=True, n_samples=10, calibration=None,
                 random_state=None, unknown_threshold=.5, unknown_margin=.0, use_chat_template=True):
        # sklearn convention: __init__ only stores the given parameters as-is (get_params/clone rely on this) ;
        #  anything derived from them is computed in 'fit'
        self.model = model
        self.prompt_template = prompt_template
        self.context_manager = context_manager
        self.few_shots = few_shots
        self.n_context = n_context
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.feature_format = feature_format
        self.feature_names = feature_names
        self.float_precision = float_precision
        self.proba_method = proba_method
        self.constrained = constrained
        self.n_samples = n_samples
        self.calibration = calibration
        self.random_state = random_state
        self.unknown_threshold = unknown_threshold
        self.unknown_margin = unknown_margin
        self.use_chat_template = use_chat_template
        self.logger = logging.getLogger("llm")
        logging.setLogger("llm")

    def __body(self, x):
        """ Build the prompt's body (i.e. the rendered template) for a feature vector. """
        body = self.prompt_.build(self.__format_features(x))
        if self.proba_method != "verbalized":
            return body
        # the instruction goes before a final answer cue (e.g. "Label:"), if any, for the answer to follow the cue
        head, cue = re.match(r"(?s)(.*?)(\n[^\n]*:\s*)?$", body).groups()
        return head + _VERBALIZED + ("\n" + cue if cue else "")

    def __decide(self, P):
        """ From the (n_samples, 3) array of probabilities (not packed, packed, unknown), compute P(packed), calibrated
             if relevant, and whether each sample is unknown. """
        s = P[:, 0] + P[:, 1]
        p = np.divide(P[:, 1], s, out=np.full(len(P), .5), where=s > 0)
        if (c := getattr(self, "calibrator_", None)) is not None:
            p = c.predict_proba(_logit(p))[:, 1] if hasattr(c, "predict_proba") else c.predict(p)
        return p, (P[:, 2] >= self.unknown_threshold) | (np.abs(p - .5) <= self.unknown_margin)

    def __format_features(self, feature_values):
        """ Format a feature vector as a text block given the selected format. """
        f, lines = self.feature_format, []
        for name, value in zip(self.feature_names_, feature_values):
            if isinstance(value, (float, np.floating)):
                value = f"{value:.{self.float_precision_}f}"
            elif isinstance(value, np.generic):
                value = value.item()
            lines.append({'plain': "{}={}", 'json': "  \"{}\": {}", 'markdown': "{} | {}", 'yaml': "{}: {}"}[f] \
                         .format(name, value))
        if f == "json":
            return "{\n" + ",\n".join(lines) + "\n}"
        return ("Name | Value\n--- | ---\n" if f == "markdown" else "") + "\n".join(lines)

    def __infer(self, body):
        """ Run inference for a single sample, returning its probabilities (not packed, packed, unknown) and the answer
             to be recorded in the context. """
        prompt, method, P, b = self.__prompt(body), self.proba_method, np.zeros(3), self.backend_
        if method in ["logits", "logprobs"]:
            logits = b.next_token_logits(prompt)
            z = logsumexp(logits)
            if method == "logits":
                s = np.array([logsumexp(logits[ids]) if len(ids) else -np.inf for ids in self.answer_ids_])
                cover, P = np.exp(logsumexp(s) - z), np.exp(s - s.max())
            else:
                for i in np.argsort(-logits)[:_TOP_LOGPROBS]:
                    t = b.token_text(i).strip().lower()
                    for j, words in enumerate(_ANSWER_WORDS):
                        if t in words:
                            P[j] += np.exp(logits[i] - z)
                            break
                if (cover := P.sum()) == 0.:
                    P[2] = 1.
            # the probabilities are renormalized over the answers ; show how much of the whole next-token
            #  distribution they actually cover and what the model would rather output
            if self.logger.isEnabledFor(logging.DEBUG):
                top = ", ".join(f"{b.token_text(i)!r}:{np.exp(logits[i] - z):.3f}" for i in np.argsort(-logits)[:5])
                self.logger.debug(f"answers cover {cover:.3%} of the next token's probability ; top tokens: {top}")
            P /= P.sum()
            return P, _ANSWERS[P.argmax()]
        grammar = _GRAMMARS['verbalized' if method == "verbalized" else 'label'] if self.constrained else None
        ask = lambda: b.complete(prompt, max_tokens=self.max_tokens, temperature=self.temperature_, grammar=grammar)
        if method == "sampling":
            for _ in range(self.n_samples):
                P[self.prompt_.parse(ask()['text']) % 3] += 1  # -1 (unknown) -> 2
            return P / P.sum(), _ANSWERS[P.argmax()]
        answer = ask()['text'].strip()
        P[label := self.prompt_.parse(answer) % 3] = 1.
        if method == "verbalized" and label != 2 and (m := _PROBA.match(answer)):
            # the answer decides the class, the probability only refines it
            p = float(m.group(1))
            if p >= .5 if label == 1 else p <= .5:
                P[:] = 1. - p, p, 0.
            else:
                self.logger.debug(f"probability {p} contradicting answer {_ANSWERS[label]} ; ignored")
        return P, answer

    def __n_context(self, X):
        """ Resolve n_context="auto" to the size of the context window the prompts need. """
        if self.n_context != "auto":
            return self.n_context
        b, l = self.backend_, self.logger
        # the longest prompt is taken as the one of the sample whose features take the longest text
        body = max((self.__body(x) for x in X), key=len)
        need = len(b.tokenize(self.__prompt(body, []))) + self.__output_tokens() + _CTX_SAFETY
        n = -(-max(need, _CTX_HISTORY if self.context_manager == "messages" else 0) // _CTX_ROUND) * _CTX_ROUND
        if t := b.n_context_train:
            if need > t:
                l.warning(f"The prompts need about {need} tokens, more than the model's trained context window ({t})")
            n = min(n, t)
        l.debug(f"Auto-selected context window: {n} tokens (longest training prompt and output: {need - _CTX_SAFETY} "
                f"tokens ; model's trained context window: {t or 'unknown'})")
        return n

    def __output_tokens(self):
        """ Number of tokens to be generated per prediction (none for proba_method='logits' or 'logprobs'). """
        return 0 if self.proba_method in ["logits", "logprobs"] else self.max_tokens or config['max_output_tokens']

    def __proba(self, body):
        """ Compute the probabilities (not packed, packed, unknown) of a single sample, using the cache. """
        # NB: each distinct sample is inferred once, also within a conversation (context_manager='messages'), for
        #      'predict' and 'predict_proba' to agree
        if (r := self.probas_cache_.get(body)) is None:
            self.context_.restore(self.backend_)
            # the generated tokens must fit in the context window too
            self.context_.trim(lambda: len(self.backend_.tokenize(self.__prompt(body))),
                               self.n_context_ - self.__output_tokens())
            if len(self.probas_cache_) == 0:  # show the full prompt once
                self.logger.debug(f"First prompt:\n{self.__prompt(body)}")
            r, answer = self.__infer(body)
            self.context_.update(body, answer)
            self.probas_cache_[body] = r
            self.logger.debug(f"P(N)={r[0]:.3f} P(Y)={r[1]:.3f} P(?)={r[2]:.3f} ; answer: {answer!r}")
        return r

    def __probas(self, X, task="prediction"):
        """ Compute the (n_samples, 3) array of probabilities (not packed, packed, unknown), each sample being inferred
             only once (i.e. 'predict' and 'predict_proba' are consistent and do not run inference twice).

        :param task: label of the progress bar
        """
        check_is_fitted(self, attributes=["backend_", "context_", "prompt_"])
        bodies = [self.__body(X.iloc[i] if hasattr(X, "iloc") else X[i]) for i in range(len(X))]
        if len(X) <= 1 or all(b in self.probas_cache_ for b in bodies):
            return np.array([self.__proba(b) for b in bodies], dtype=float).reshape(-1, 3)
        P = np.zeros((len(X), 3))
        with progress_bar(target=task) as p:
            for i in p.track(range(len(X)), total=len(X)):
                P[i] = self.__proba(bodies[i])
        return P

    def __prompt(self, body, history=None):
        """ Assemble the full prompt from the context's history (if any) and the body, wrapped with the model's chat
             template if relevant. """
        if history is None:
            history, body = self.context_.messages, self.context_.turn(body)
        if not self.chat_:
            return "".join(f"{r.capitalize()}: {c}\n" for r, c in history) + body
        # trailing whitespaces (i.e. the final newline of the template file) are stripped as the chat template adds its
        #  own delimiters
        return self.backend_.chat_prompt([{'role': r, 'content': c.rstrip()} for r, c in history] + \
                                         [{'role': "user", 'content': body.rstrip()}])

    def fit(self, X, y=None):
        l = self.logger
        self._validate_params()
        if y is None:
            X = check_array(X, accept_sparse=False, ensure_2d=True, dtype=None)
        else:
            X, y = check_X_y(X, y, accept_sparse=False, ensure_2d=True, dtype=None)
        Features()  # lazily initialize the features registry
        self.feature_names_ = list(Features.names if self.feature_names is None else self.feature_names)
        if len(self.feature_names_) != X.shape[1]:
            raise ValueError(f"{X.shape[1]} features in the input data while {len(self.feature_names_)} feature names "
                              "were provided")
        self.n_features_in_ = X.shape[1]
        self.float_precision_ = config['float_precision'] if self.float_precision is None else self.float_precision
        rng = check_random_state(self.random_state)
        # the inference strategy (with or without schema, zero- or few-shot) is inferred from the template's variables
        self.prompt_ = p = Prompt(self.prompt_template)
        if "schema" in p.variables:
            d = Features.descriptions
            p.schema = "Features:\n" + "\n".join(f"- {n}: {d.get(n, n)}" for n in self.feature_names_)
        if "examples" in p.variables:
            if self.few_shots == 0 or y is None:
                p.examples = []
            else:
                # drawn at random, alternating between classes
                pools, p.examples, n = [list(rng.permutation(np.flatnonzero(y == c))) for c in self.classes_], [], 0
                while n < self.few_shots and any(pools):
                    for pool in pools:
                        if n >= self.few_shots:
                            break
                        if not pool:
                            continue
                        idx = pool.pop(0)
                        p.examples.append({'sample': self.__format_features(X[idx]), 'label': "NY"[int(y[idx])]})
                        n += 1
            if len(p.examples) == 0:
                l.warning(f"Prompt template '{self.prompt_template}' expects few-shot examples while none could be "
                           "selected (few_shots=0 or no label)")
        elif self.few_shots > 0:
            l.debug(f"'few_shots={self.few_shots}' ignored as prompt template '{self.prompt_template}' does not use "
                     "'{{ examples }}'")
        self.temperature_ = config['temperature'] if self.temperature is None else self.temperature
        if self.proba_method == "sampling" and self.temperature_ == 0.:
            l.debug("temperature=0 makes sampling deterministic ; using temperature=1. instead")
            self.temperature_ = 1.
        # llama.cpp's sampling seed (None lets it pick a random one)
        rs = self.random_state
        seed = None if rs is None else rs if isinstance(rs, Integral) else int(rng.randint(2 ** 31))
        # the model's vocabulary and metadata are enough until the context window is sized
        self.backend_ = b = LLM(self.model, logger=l, seed=seed)
        self.chat_ = self.use_chat_template and b.chat_template is not None
        if self.use_chat_template and not self.chat_:
            l.debug("The model has no chat template ; using the raw prompt")
        elif self.chat_:
            l.debug("Using the model's chat template")
        b.n_context = self.n_context_ = self.__n_context(X)
        b.model  # lazily loads the model
        # the fixed start of the full prompt (i.e. before the sample), to be cached by the context
        prefix = self.__prompt(p.build(SAMPLE_MARKER), []).split(SAMPLE_MARKER, 1)[0]
        self.context_ = get_context(self.context_manager, backend=b, prefix=prefix, head=p.prefix, logger=l)
        if self.proba_method == "logits":
            ids = b.answer_token_ids(lambda t: next((i for i, w in enumerate(_ANSWER_TOKENS) \
                                                     if t.strip().lower() in w), None))
            self.answer_ids_ = tuple(ids.get(i, []) for i in range(3))
            l.debug("Answer tokens: " + " ; ".join(f"{a}: {len(i)}" for a, i in zip(_ANSWERS, self.answer_ids_)))
            if not all(self.answer_ids_[:2]):
                raise ValueError("Could not find distinct tokens for the answers Y and N in the model's vocabulary")
        self.probas_cache_, self.calibrator_ = {}, None
        if self.calibration is not None:
            if y is None or len(np.unique(y[mask := np.isin(y, self.classes_)])) < 2:
                l.warning("Calibration requires labelled samples of both classes ; skipping")
            else:
                l.info(f"Calibrating probabilities ({self.calibration}) on {mask.sum()} training samples...")
                p, unknown = self.__decide(self.__probas(X[mask], "calibration"))
                p, t = p[~unknown], y[mask][~unknown]
                if len(np.unique(t)) < 2:
                    l.warning("Calibration requires samples of both classes not predicted as unknown ; skipping")
                else:
                    if self.calibration == "sigmoid":
                        from sklearn.linear_model import LogisticRegression
                        self.calibrator_ = LogisticRegression().fit(_logit(p), t)
                    else:
                        from sklearn.isotonic import IsotonicRegression
                        self.calibrator_ = IsotonicRegression(y_min=0., y_max=1., out_of_bounds="clip").fit(p, t)
        return self

    def predict(self, X):
        """ Predict 0 (not packed), 1 (packed) or -1 (unknown, see 'unknown_threshold' and 'unknown_margin'). """
        p, unknown = self.__decide(self.__probas(X))
        return np.where(unknown, -1, (p > .5).astype(int))

    def predict_proba(self, X):
        """ Predict the probabilities of (not packed, packed) ; unknown samples get .5. """
        p, unknown = self.__decide(self.__probas(X))
        p[unknown] = .5
        return np.vstack([1 - p, p]).T

    @property
    def _feature_names(self):
        """ Features imposed to the model (see :meth:`pbox.core.model.BaseModel._prepare`) ; only defined when
             'feature_names' is set. """
        if self.feature_names is None:
            raise AttributeError("_feature_names")
        return list(self.feature_names)
